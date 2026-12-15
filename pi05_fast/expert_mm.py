"""BF16 GEMMs for the 50-token action expert on gfx1151."""

import torch
import triton
import triton.language as tl

from pi05_fast.rocm_antialias import _offperiod_stride


# (K, N) -> (columns per block, K step, waves) for frozen Inductor weights.
_TILES = {
    (1024, 2560): (64, 64, 8),  # QKV
    (2048, 1024): (32, 64, 4),  # attention output
    (1024, 8192): (32, 32, 2),  # gate/up
    (4096, 1024): (32, 256, 8),  # down
}


@triton.jit
def _expert_mm_kernel(
    X, W, Y,
    K: tl.constexpr, SX: tl.constexpr, SK: tl.constexpr, WK: tl.constexpr, WN: tl.constexpr, SY: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    # One block covers all 50 rows, so each weight tile is read only once.
    rows = tl.arange(0, 64)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    acc = tl.zeros((64, BN), tl.float32)
    for start in range(0, K, BK):
        inner = start + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * SX + inner[None, :] * SK, rows[:, None] < 50, 0.0)
        w = tl.load(W + inner[:, None] * WK + cols[None, :] * WN)
        acc = tl.dot(x, w, acc)
    tl.store(Y + rows[:, None] * SY + cols[None, :], acc, rows[:, None] < 50)


def _output(x, w):
    shape = (x.shape[0], w.shape[1])
    stride = _offperiod_stride(shape, x.dtype) or (w.shape[1], 1)
    return x.new_empty_strided(shape, stride)


@torch.library.custom_op("pi05::expert_mm", mutates_args=(), tags=torch.Tag.flexible_layout)
def _expert_mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    if (
        not x.is_cuda or w.device != x.device or x.dtype != torch.bfloat16 or w.dtype != x.dtype
        or x.ndim != 2 or w.ndim != 2 or x.shape != (50, w.shape[0]) or tuple(w.shape) not in _TILES
    ):
        raise ValueError("expert_mm requires a supported 50-row BF16 projection on the same GPU")
    k, n = w.shape
    bn, bk, waves = _TILES[k, n]
    y = _output(x, w)
    with torch.cuda.device(x.device):
        _expert_mm_kernel[(n // bn,)](
            x, w, y, k, x.stride(0), x.stride(1), w.stride(0), w.stride(1), y.stride(0),
            bn, bk, num_warps=waves, num_stages=2,
        )
    return y


_expert_mm.register_fake(_output)


def is_expert_mm(node: torch.fx.Node) -> bool:
    if len(node.args) != 2 or node.kwargs:
        return False
    x, w = node.args
    if not isinstance(x, torch.fx.Node) or not isinstance(w, torch.fx.Node) or w.op != "get_attr":
        return False
    # Inductor drops the module stack on fused QKV and gate/up GEMMs, but
    # their input view retains the originating projection's stack.
    stack = x.meta.get("nn_module_stack", {})
    if not any(".gemma_expert.model.layers." in path for path, _ in stack.values()):
        return False
    a, b = x.meta.get("val"), w.meta.get("val")
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        return False
    return (
        a.is_cuda and a.device == b.device and a.dtype == b.dtype == torch.bfloat16
        and all(isinstance(dim, int) for dim in (*a.shape, *b.shape))
        and tuple(b.shape) in _TILES and a.shape == (50, b.shape[0])
    )
