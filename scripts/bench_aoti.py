#!/usr/bin/env python3
"""AOTInductor vs torch.compile latency for the 1-NFE path (synthetic inputs, one process).

Exports `sample_actions_1step` with torch.export, compiles it with
`aoti_compile_and_package` (same Inductor passes and mode options as torch.compile),
then times both paths interleaved. AOTI runs the same kernels; it only removes Dynamo
guards and the Python wrapper that launches them.

Env: same as bench_latency.py (POLICY_ID, PI05_BENCH_ITERS, PI05_BENCH_WARMUP,
PI05_BENCH_CAMS, PI05_BENCH_LANG_LEN, PI05_* knobs), plus
  PI05_AOTI_PACKAGE  .pt2 path (default: ~/.cache/pi05-pytorch-fast/aoti/<config>.pt2)
  PI05_AOTI_REBUILD  1 = re-export even if the package exists
The package has static shapes (camera count, language tokens) and bakes in the weights and
the PI05_* knobs active at export time. The W4A4 ops are Python custom ops, so the package
must be loaded in a Python process that imported pi05_fast.
"""

from __future__ import annotations

import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:512")
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "1")
os.environ["PI05_COMPILE"] = "1"  # the torch.compile path sets up antialias + Inductor config

PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT))

import torch

from pi05_fast.checkpoint_compat import sanitize_snapflow_checkpoint
from pi05_fast.rocm_pi05_optim import install_rocm_pi05_eval_hooks
from pi05_fast.snapflow_pi05 import checkpoint_has_snapflow_mlp, install_pi05_snapflow_eval_hooks


def _default_package(n_cams: int, n_tok: int) -> Path:
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "pi05-pytorch-fast/aoti"
    w4 = "w4a4" if os.environ.get("PI05_W4A4_PACK") else "bf16"
    kern = os.environ.get("PI05_W4A4_KERNEL", "v1")
    glu = "glu" if os.environ.get("PI05_W4A4_GLU", "0") != "0" else "noglu"
    cache_cam = "cachecam" if os.environ.get("PI05_CACHE_EMPTY_CAM", "0") != "0" else "nocache"
    cond = "_staticcond" if os.environ.get("PI05_STATIC_COND") == "1" else ""
    vision = "_siglipattn" if os.environ.get("PI05_SIGLIP_ATTN") == "1" else ""
    tiles = "_glutiles" if os.environ.get("PI05_W4A4_GLU_TILES") == "1" else ""
    expert = "_expertmm" if os.environ.get("PI05_EXPERT_MM") == "1" else ""
    return cache / f"pi05_{n_cams}cam_{n_tok}tok_{w4}_{kern}_{glu}_{cache_cam}{cond}{vision}{tiles}{expert}.pt2"


def main() -> None:
    ckpt = Path(os.environ.get("POLICY_ID", Path.home() / "model_data/pi05_snapflow_1nfe")).expanduser()
    load = Path(os.environ.get("POLICY_LOAD", ckpt)).expanduser()
    n = int(os.environ.get("PI05_BENCH_ITERS", "100"))
    w = int(os.environ.get("PI05_BENCH_WARMUP", "10"))
    n_cams = int(os.environ.get("PI05_BENCH_CAMS", "3"))
    teacher = Path(os.environ.get("SNAPFLOW_TEACHER_POLICY", Path.home() / "model_data/pi05_libero_v044"))
    for note in sanitize_snapflow_checkpoint(load, teacher):
        print(f"policy checkpoint: {note}", flush=True)

    if checkpoint_has_snapflow_mlp(ckpt) or checkpoint_has_snapflow_mlp(load):
        install_pi05_snapflow_eval_hooks()
    install_rocm_pi05_eval_hooks()

    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    print("loading", load, flush=True)
    model = PI05Policy.from_pretrained(str(load)).model
    compiled_fn = getattr(model, "sample_actions_1step", None)
    eager_fn = getattr(compiled_fn, "_torchdynamo_orig_callable", None)
    if eager_fn is None:
        raise SystemExit("needs a SnapFlow 1-NFE checkpoint with torch.compile enabled")
    device = next(model.parameters()).device

    # Static shapes: feed the trimmed language bucket directly (no runtime trim / fallback).
    n_tok = int(os.environ.get("PI05_LANG_TOKENS", "0") or 0) or 200
    lang_len = max(1, min(int(os.environ.get("PI05_BENCH_LANG_LEN", "52")), n_tok))
    torch.manual_seed(0)
    images = [torch.rand(1, 3, 224, 224, device=device) * 2 - 1 for _ in range(n_cams)]
    img_masks = [torch.ones(1, device=device, dtype=torch.bool) for _ in range(n_cams)]
    tokens = torch.randint(1, 1000, (1, n_tok), device=device)
    masks = torch.zeros(1, n_tok, device=device, dtype=torch.bool)
    masks[:, :lang_len] = True
    noise = torch.randn(1, model.config.chunk_size, model.config.max_action_dim, device=device)
    args = (*images, *img_masks, tokens, masks, noise)

    class _Export(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.model = m

        def forward(self, *flat):
            imgs, msks = list(flat[:n_cams]), list(flat[n_cams : 2 * n_cams])
            tok, tm, nz = flat[2 * n_cams :]
            return eager_fn(imgs, msks, tok, tm, noise=nz)

    pkg = Path(os.environ.get("PI05_AOTI_PACKAGE") or _default_package(n_cams, n_tok)).expanduser()
    # torch.compile is lazy: compile it now, before AOTI touches Inductor's in-process state.
    print("warmup / compile...", flush=True)
    with torch.no_grad():
        compiled_fn(images, img_masks, tokens, masks, noise=noise)
    torch.cuda.synchronize()
    if os.environ.get("PI05_AOTI_REBUILD", "0") != "0" or not pkg.is_file():
        import torch._inductor as inductor

        pkg.parent.mkdir(parents=True, exist_ok=True)
        mode = os.environ.get("PI05_COMPILE_MODE", "max-autotune-no-cudagraphs")
        configs = {k: v for k, v in inductor.list_mode_options(mode).items() if k != "triton.cudagraphs"}
        # Throwaway cache: AOTI autotuning would otherwise overwrite the Triton configs that
        # later torch.compile runs reuse, and each AOTI build leaves a weight copy (GBs) behind.
        shared_cache = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
        build_dir = tempfile.TemporaryDirectory(prefix="aoti-build-", dir=pkg.parent)
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = build_dir.name
        try:
            with torch.no_grad():
                t0 = time.perf_counter()
                ep = torch.export.export(_Export(model), args, strict=False)
                print(f"aoti: export {time.perf_counter() - t0:.0f} s", flush=True)
                t0 = time.perf_counter()
                inductor.aoti_compile_and_package(ep, package_path=str(pkg), inductor_configs=configs)
                print(f"aoti: compile {time.perf_counter() - t0:.0f} s -> {pkg}", flush=True)
        finally:
            build_dir.cleanup()
            if shared_cache is None:
                os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
            else:
                os.environ["TORCHINDUCTOR_CACHE_DIR"] = shared_cache
    else:
        print(f"aoti: reusing {pkg}", flush=True)
    aoti = torch._inductor.aoti_load_package(str(pkg))

    variants = {
        "torch.compile": lambda: compiled_fn(images, img_masks, tokens, masks, noise=noise),
        "aoti": lambda: aoti(*args),
    }
    with torch.no_grad():
        ref = eager_fn(images, img_masks, tokens, masks, noise=noise).float()[..., :7].flatten()
        for name, fn in variants.items():
            out = fn().float()[..., :7].flatten()
            cos = torch.nn.functional.cosine_similarity(out, ref, dim=0).item()
            print(f"{name:14s} cos vs eager {cos:.5f}", flush=True)
        for fn in variants.values():
            for _ in range(w):
                fn()
        torch.cuda.synchronize()
        print("timed loop start", flush=True)
        e2e = {k: [] for k in variants}
        enqueue = {k: [] for k in variants}
        for _ in range(n):
            for name, fn in variants.items():
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                fn()
                t1 = time.perf_counter()
                torch.cuda.synchronize()
                e2e[name].append((time.perf_counter() - t0) * 1e3)
                enqueue[name].append((t1 - t0) * 1e3)
    for name in variants:
        t = sorted(e2e[name])
        print(
            f"{name:14s} n={n}  median={statistics.median(t):.2f} ms  p10={t[n // 10]:.2f}  "
            f"p90={t[min(n - 1, 9 * n // 10)]:.2f}  cpu_enqueue={statistics.median(enqueue[name]):.2f} ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
