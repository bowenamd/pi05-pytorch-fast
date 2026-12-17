# π0.5 SnapFlow inference on AMD Radeon 8060S

Run a LeRobot π0.5 policy with **one SnapFlow denoising step (1-NFE)** using
PyTorch, ROCm, and custom HIP and Triton kernels. Only the PaliGemma prefix
language model uses W4A4 INT4 GEMMs. SigLIP and the action expert stay in BF16.
No ONNX export or MIGraphX runtime is required.

**Latest two-camera results (2026-12-15, `a07cd0d`): 58.75–59.27 ms median per
50-step action chunk** across three standalone runs. A separate LIBERO-10
smoke test passed **10/10** tasks. These are results for the **opt-in** configuration,
not the defaults.

[Results](#latest-results) · [Setup](#one-time-setup) · [Run the benchmark](#two-camera-benchmark) ·
[LIBERO](#libero-10-evaluation) · [Optimizations](#optimization-results) ·
[Settings](#environment-knobs) · [Profiling](#profiling-and-memory) ·
[Distillation](#snapflow-distillation)

## Latest results

**Reference checkpoint:** [Rylinjames/pi05-snapflow-distill-1nfe](https://huggingface.co/Rylinjames/pi05-snapflow-distill-1nfe)
with the v044 processors. The [separately published student](#published-10000-step-student)
was **not** used for these measurements.

| Standalone run | Timed calls | P10 | Median | P90 |
|---|---:|---:|---:|---:|
| 1 | 100 | 58.30 ms | **58.75 ms** | 62.51 ms |
| 2 | 100 | 58.82 ms | **59.20 ms** | 62.82 ms |
| 3 | 100 | 58.81 ms | **59.27 ms** | 62.42 ms |

All three medians were below 60 ms, **not** all calls. With the GPU performance
level set to `auto`, the same configuration measured **62.89 ms** median in a
longer [interleaved comparison](#optimization-results). Use paired measurements
to estimate the gain from a change, not the difference between standalone runs.

**What the timer covers.** [bench_latency.py](scripts/bench_latency.py) measures
wall-clock time around `model.sample_actions` with GPU synchronization before
and after each call. It includes language trimming, fresh noise, vision encoding,
prefix processing, one expert step and HIP Graph replay. It excludes model loading,
compilation, warmup, tokenization, host-to-device input transfer, action
postprocessing and simulation. This is **not** camera-to-actuator latency.

- Batch 1, two synthetic 224×224 RGB tensors already on the GPU.
- 52 valid language tokens in a 200-token input, trimmed to a 64-token bucket.
  Prefix length: `2 × 256 + 64 = 576`.
- Output: one `[1, 50, 32]` action tensor per call. The LIBERO evaluation
  executes 10 actions before requesting another chunk.

## One-time setup

Run the commands from the repository root in Bash. You need a working AMD GPU
driver, Python 3.12, `uv` and Git. Some dependencies (`evdev`, `egl-probe`) and
the W4A4 HIP extension build from source, and ROCm needs access to `/dev/kfd`:

```bash
sudo apt install -y build-essential python3.12-dev cmake
sudo usermod -aG render,video "$USER"   # then log out and back in
```

The following versions describe the measured machine, not a lockfile:

| Component | Measured environment |
|---|---|
| Hardware | AMD Ryzen AI Max+ / Radeon 8060S (`gfx1151`) |
| PyTorch in the inference venv (ROCm 10.1 nightly) | `2.15.0a0+rocm10.1.0a20260822` |
| HIP reported by PyTorch | `7.16.26332` |
| Architecture override | `HSA_OVERRIDE_GFX_VERSION=11.5.1` |

```bash
ROCM_ARCH=gfx1151 bash scripts/setup.sh -y
source env.sh
bash scripts/download_checkpoints.sh all
python scripts/pack_w4a4_prefix.py \
    --model "$HOME/model_data/pi05_snapflow_1nfe" \
    --out models/w4a4_prefix
```

1. [setup.sh](scripts/setup.sh) creates or reuses `~/.local/venvs/pi05-pytorch-fast`,
   installs the ROCm development tools, PyTorch, LeRobot and LIBERO, and generates
   `env.sh`. **Run `source env.sh` in each new shell.** The inference
   [constraints](constraints-rocm.txt) use AMD nightly packages, so installed
   versions can change. Use `bash scripts/setup.sh --status` to inspect the venv.
2. [download_checkpoints.sh](scripts/download_checkpoints.sh) downloads the
   v044 teacher, reference student and PaliGemma tokenizer under `~/model_data`.
   Hugging Face access approval and `hf auth login` may be needed for the tokenizer.
   The script reuses `~/openpi/third_party/libero` if present. The
   [compatibility helper](pi05_fast/checkpoint_compat.py) removes `_reflex_*`
   keys, disables LeRobot's own compile flag in `config.json` and links missing
   processor files from the teacher. It modifies the local reference checkpoint.
3. [pack_w4a4_prefix.py](scripts/pack_w4a4_prefix.py) packs the prefix weights.
   **Repack when changing checkpoints.** The first inference builds the
   [HIP extension](pi05_fast/w4a4/csrc/int4_gemm.cu) and compiles the model;
   a cold start can take minutes.

### Stable and Nightly ROCm environments

Use `--channel` to install [AMD Stable](https://stable.repo.amd.com/rocm/whl-next/)
or [AMD Nightly](https://nightly.repo.amd.com/rocm/whl-next/) alongside the
original environment. Omit `--skip-libero` if you also need simulation.

```bash
bash scripts/setup.sh --channel stable --skip-libero -y
bash scripts/setup.sh --channel nightly --skip-libero -y
bash scripts/setup.sh --channel stable --status
```

| Channel | Default venv under `~/.local/venvs/` | Activation for Python commands |
|---|---|---|
| Omitted (original index) | `pi05-pytorch-fast` | `source env.sh` |
| `stable` | `pi05-pytorch-fast-stable` | `source env.stable.sh` |
| `nightly` | `pi05-pytorch-fast-nightly` | `source env.nightly.sh` |

Rerunning setup with a named channel requests newer compatible ROCm and PyTorch
packages for that channel. `--venv` and `--rocm-index` override its defaults.
Use a fresh shell per environment. The channels share checkpoints and packed
weights but have separate Inductor, Triton, extension and TunableOp caches keyed
by channel and PyTorch build. The shipped TunableOp CSVs target the original
stack. For an untuned latency comparison, run the following sequentially from
a fresh shell; the wrapper activates the selected venv itself:

```bash
export PYTORCH_TUNABLEOP_ENABLED=0 PI05_BENCH_WARMUP=200 PI05_BENCH_ITERS=100
bash scripts/bench_2cam_fast.sh
bash scripts/bench_2cam_fast.sh --channel stable
bash scripts/bench_2cam_fast.sh --channel nightly
```

Keep the power settings fixed. This compares complete stacks, including the
PyTorch and Triton versions, not just the ROCm runtime.

## Two-camera benchmark

The quickest way is [bench_2cam_fast.sh](scripts/bench_2cam_fast.sh). It applies
every setting below, runs 100 timed calls and checks both log markers. Override
any setting from the environment, e.g.
`PI05_BENCH_ITERS=300 bash scripts/bench_2cam_fast.sh`.

```bash
bash scripts/bench_2cam_fast.sh
```

To run it by hand, copy this block after setup. The Bash array keeps the optimized settings local
to each `env` command and can also be reused for the LIBERO test below.

```bash
source env.sh
two_cam=(
    PYTORCH_TUNABLEOP_FILENAME="$PWD/configs/tunableop/gfx1151_2cam%d.csv"
    PI05_LANG_TOKENS=64 PI05_CACHE_EMPTY_CAM=1 PI05_HIP_GRAPH=1
    PI05_W4A4_KERNEL=v2 PI05_W4A4_GLU=1 PI05_W4A4_M576=1
    PI05_W4A4_FAST_QUANT=1 PI05_STATIC_COND=1 PI05_W4A4_FIXED_K=1
    PI05_SIGLIP_ATTN=1 PI05_W4A4_GLU_TILES=1 PI05_EXPERT_MM=1
)
env "${two_cam[@]}" PI05_BENCH_CAMS=2 PI05_BENCH_ITERS=100 \
    python scripts/bench_latency.py
```

Check for `kernel=v2 gelu-fused MLPs=18` and
`HIP graph captured (2 cameras, 64 language tokens)` before `timed loop start`.
If a real instruction needs more than 64 tokens, the wrapper warns and keeps
all 200 positions. It does not discard valid tokens or replay the 576-row graph.

### Camera slots and prefix length

The checkpoint declares two real cameras and an `empty_camera_0` slot.
The default `embedl` layout pools the placeholder from 256 to 64 tokens.
Caching it saves its vision forward, **not** its prefix tokens. Passing only
two images removes the slot; neither real image is pooled or replaced.

| Input to the model | Image tokens | Full language (200) | Trimmed language (64) |
|---|---:|---:|---:|
| Three slots: two images + placeholder | 256 + 256 + 64 | 776 | 640 |
| Two images only | 256 + 256 | 712 | **576** |

For baseline measurements with the defaults from `env.sh`:

```bash
source env.sh
python scripts/bench_latency.py
PI05_BENCH_CAMS=2 PI05_BENCH_ITERS=100 python scripts/bench_latency.py
```

`PI05_BENCH_CAMS` controls the latency and AOTI benchmarks, **not** LeRobot
evaluation. The synthetic benchmark sets every supplied image mask to true.
LeRobot instead marks its missing camera false; the three-slot benchmark tests
the layout, not the exact simulator inputs.

## LIBERO-10 evaluation

The latest configuration passed **10/10** (seed 0, one episode per task, 1-NFE,
10 actions per chunk, 242 s). All 252 policy calls used two camera inputs.
The loaded graph contained 72 specialized expert GEMMs and the two SigLIP MLP
selections were `Gemm_Hipblaslt_1100` and `Gemm_Hipblaslt_899`.

This is a **smoke test**, not a 500-episode success rate or proof of unchanged
accuracy. It does not cover the second episode of task 6 that failed in an
earlier 20-episode run.

### Reproduce the two-camera smoke test

In the same shell, define `two_cam` as in the [benchmark](#two-camera-benchmark).
The measured run used a process-local wrapper because LeRobot normally adds the
masked placeholder. This example checks the masks before dropping the last slot;
it does not modify the installed library.

```bash
env "${two_cam[@]}" MUJOCO_GL=egl python - \
    --tasks libero_10 --episodes 1 --seed 0 \
    --n-inference-steps 1 --n-action-steps 10 \
    --output-dir eval_out/libero10_2cam_ep1 <<'PY'
from scripts import libero_eval
from lerobot.policies.pi05.modeling_pi05 import PI05Policy

preprocess = PI05Policy._preprocess_images

def two_images(self, batch):
    images, masks = preprocess(self, batch)
    if len(images) != 3 or [m.tolist() for m in masks] != [[True], [True], [False]]:
        raise RuntimeError(f"Unexpected camera masks: {masks}")
    return images[:2], masks[:2]

PI05Policy._preprocess_images = two_images
libero_eval.main()
PY
```

### Standard LeRobot evaluation

Use the unmodified entry point to **keep the third slot**. This is a different
input layout from the two-camera result above.

```bash
source env.sh
MUJOCO_GL=egl python scripts/libero_eval.py \
    --policy-id "$HOME/model_data/pi05_snapflow_1nfe" \
    --tasks libero_10 --episodes 2 --seed 0 \
    --n-inference-steps 1 --n-action-steps 10 \
    --output-dir eval_out/libero10_ep2
```

[libero_eval.py](scripts/libero_eval.py) writes `summary.json`, `eval_info.json`
and videos under `videos/libero_10_<task_id>/` in the chosen output directory.
Use `--task-ids 0,6` to select tasks or `--resume` for per-task checkpoints.

## Optimization results

Each round builds on the previous one. The standalone medians below are
**separate runs**, not a controlled speedup comparison. The last column lists
only the closed-loop tests run for that configuration.

| Round | Commit | Changes added | Standalone median | LIBERO-10, seed 0 |
|---|---|---|---:|---:|
| 1 | `1271c99` | 192-row GLU tiles + HIP Graph | 65.73 ms | 20/20 |
| 2 | `1ecdcc4` | Faster activation quantization + static conditioning | 63.06 ms | 19/20 |
| 3 | `5b7e1c7` | Fixed K + XOR shared-memory layout | 62.20 ms | Not tested separately |
| 4 | `b17fd3d` | SigLIP attention + tiled GLU weights | 60.69 ms | 10/10 |
| 5 | `a07cd0d` | SigLIP MLP tuning + action expert GEMMs | **58.75–59.27 ms** | **10/10** |

### Controlled comparisons

Each row is a **different interleaved experiment** on the 8060S (`auto`,
2026-12-15). Compare medians **within a row**. The first value uses the
previous configuration and the last uses both additions where applicable.
Round 2 used recorded LIBERO inputs; the others used synthetic inputs.
All included fresh noise and language trimming.

| Round | Calls per variant | Baseline | First change | Final configuration |
|---|---:|---:|---:|---:|
| 1 | 60 | 72.22 ms | 70.05 ms (192-row GLU) | 69.22 ms (+ HIP Graph) |
| 2 | 80 | 69.41 ms | 68.81 ms (fast quantization) | 67.44 ms (+ static conditioning) |
| 3 | 100 | 67.31 ms | — | 65.97 ms (fixed K + XOR) |
| 4 | 96 | 65.68 ms | 64.72 ms (SigLIP attention) | 64.12 ms (+ tiled GLU) |
| 5 | 96 | 64.05 ms | 63.62 ms (SigLIP MLP) | **62.89 ms** (+ expert GEMMs) |

Round 5 rotated through all six execution orders with separate HIP Graphs.
The full change was faster in 95 of 96 pairs. The median of the paired savings
was **1.19 ms** (not the difference of the two medians). The final P10/P90
were 58.93/63.13 ms.

### What the optimizations change

- **Prefix LM.** The [INT4 kernels](pi05_fast/w4a4/csrc/int4_gemm.cu) share
  activation quantization for QKV and gate/up. Fused GLU computes
  `gelu_tanh(gate) * up` in the epilogue. Three 192-row blocks cover 576 rows
  exactly. Fixed K and an XOR layout reduce down-projection shared memory
  from 40 to 32 KiB per block. Fast quantization uses padded transposes for
  the 2048- and 16384-wide Hadamard transforms.
- **Prepacked GLU.** [Weight tiling](pi05_fast/w4a4/pack.py) groups 64×64 INT4
  tiles with their scales at load time. Keeping the original buffers for
  other input sizes costs about **578 MiB extra** across 18 layers. No change
  to the on-disk checkpoint is required.
- **Vision.** [SigLIP attention](pi05_fast/siglip_attention.py) splits each
  72-wide head into 64 + 8, uses online softmax and reads fused QKV views.
  It targets unmasked, noncausal BF16 inference with two images, 16 heads
  and 256 tokens per image. Other inputs use SDPA. The [two-camera profile](configs/tunableop/gfx1151_2cam0.csv)
  changes only the two 512-row SigLIP MLP GEMMs, keeping GELU separate.
- **Action expert.** [Static conditioning](pi05_fast/snapflow_pi05.py) caches
  both time embeddings at `t=target_time=1` so Inductor can fold AdaRMS
  projections. [Expert GEMMs](pi05_fast/expert_mm.py) specialize QKV, output,
  gate/up and down projections after Inductor fusion. Each Triton block
  covers all 50 rows and a slice of the output columns. Other shapes and
  unmatched graphs keep their original GEMMs.
- **Replay.** [HIP Graph](pi05_fast/rocm_pi05_optim.py) captures the compiled
  step after language trimming. It refreshes inputs and noise and returns an
  independent action tensor. Use one caller and fixed weights. Other input
  signatures use the ordinary compiled path.

<details>
<summary>Historical measurements: three slots, power settings and earlier experiments</summary>

These numbers are not for the current two-camera configuration.

| Date | Conditions | Median latency |
|---|---|---|
| 2026-09-02 | Three slots; full language → 64 tokens → also cache empty camera | 104 → 89 → 81 ms |
| 2026-11-26 | Three slots, 64 language tokens, cached camera; original → v2 → fused GLU → transpose FWHT → TunableOp | 79.5 → 75.5 → 68.5 → 67.7 → **64.8 ms** |
| 2026-12-09 | Default settings, three slots vs two images | 113.1 vs 94.5 ms |
| 2026-12-09 | Trim + cache + v2 + GLU + TunableOp, three slots vs two images | 69.1–72.0 vs 67.7–68.4 ms |

The November run used GPU `high`, CPU `performance` and raised power limits.
The December 9 two-camera range included a separately tuned copy of the
profile for attention shapes, not the December 15 SigLIP MLP profile.
[RESULTS.md](RESULTS.md) records the original September **closed-loop**
baseline, not the latest synthetic benchmark.

SigLIP FP16, FlashAttention-2 and LM SDPA did not improve latency in the
earlier tests. INT4 on the 50-row expert was slower than BF16. Quantizing
SigLIP saved little and introduced accuracy concerns, so it was not retained.

</details>

## Environment knobs

Defaults below assume a fresh shell after `source env.sh`. Set overrides
**before starting Python**. Enabling one option does not enable the rest of
the two-camera configuration.

| Benchmark and inputs | Default | Effect |
|---|---|---|
| `PI05_BENCH_CAMS` | `3` | Use `2` to omit the placeholder in the latency and AOTI benchmarks. |
| `PI05_BENCH_ITERS` / `PI05_BENCH_WARMUP` | `30` / `8` | Timed and warmup calls in `bench_latency.py`. AOTI defaults to `100` / `10`. |
| `PI05_BENCH_LANG_LEN` | `52` | Valid synthetic language tokens. |
| `PI05_LANG_TOKENS` | unset | Trim trailing padding to a static bucket, e.g. `64`. |
| `PI05_CACHE_EMPTY_CAM` | `0` | Cache the constant placeholder embedding; does not remove the slot. |
| `POLICY_ID` | `~/model_data/pi05_snapflow_1nfe` | Benchmark checkpoint. Use `--policy-id` for LIBERO. |
| `SNAPFLOW_TEACHER_POLICY` | `~/model_data/pi05_libero_v044` | Source of missing processor files. |
| `PALIGEMMA_TOKENIZER_PATH` | `~/model_data/paligemma2-3b-pt-224` | Local tokenizer for LIBERO. |

| Model and kernels | Default | Effect |
|---|---|---|
| `PI05_W4A4_PACK` | `$PI05_FAST_ROOT/models/w4a4_prefix` | Packed prefix LM. Set empty **after** sourcing `env.sh` to disable. |
| `PI05_PREFIX_LM_FP16` | `1` | Use FP16 in the prefix LM around W4A4 GEMMs. |
| `PI05_W4A4_FUSE_QUANT` | `1` | Share quantization for QKV and gate/up. |
| `PI05_W4A4_KERNEL` | `v1` | `v2` pads packed rows to `K/8+4` words for 128-bit loads. |
| `PI05_W4A4_GLU` | `0` | Fuse compatible tanh-GELU gate/up projections; requires v2 and shared quantization. |
| `PI05_W4A4_M576` | `0` | Use 192-row tiles for the 576-row fused GLU. |
| `PI05_W4A4_FAST_QUANT` | `0` | Faster aligned 576-row activation quantization. |
| `PI05_W4A4_FIXED_K` | `0` | Specialize v2 down and Q/O projections and the 192-row GLU. |
| `PI05_W4A4_GLU_TILES` | `0` | Prepack v2 fused GLU weights for 576 rows. |
| `PI05_SIGLIP_ATTN` | `0` | Use the two-image Triton attention kernel with SigLIP SDPA. |
| `PI05_STATIC_COND` | `0` | Cache compiled batch-one SnapFlow conditioning. Reload after changing weights. |
| `PI05_EXPERT_MM` | `0` | Select Triton GEMMs for frozen 50-row expert projections. |
| `PI05_FAST_LOAD` / `PI05_DROP_LM_HEAD` | `1` / `1` | Stream weights into a meta-initialized model and skip unused LM heads. |

| Compilation and tuning | Default | Effect |
|---|---|---|
| `PI05_COMPILE` / `PI05_COMPILE_FULLGRAPH` | `1` / `1` | Compile the model as a full graph. |
| `PI05_COMPILE_MODE` | `max-autotune-no-cudagraphs` | Inductor mode; manual HIP Graph replay is separate. |
| `PI05_HIP_GRAPH` | `0` | Requires the default full-graph mode, SnapFlow 1-NFE, batch 1, two images and 64 language positions. |
| `PI05_INDUCTOR_GEMM_BACKENDS` | `ATEN` | Route standard GEMMs through PyTorch libraries. Empty leaves the Inductor default. |
| `PYTORCH_TUNABLEOP_ENABLED` / `PYTORCH_TUNABLEOP_TUNING` | `1` / `0` | Reuse recorded algorithms without searching for new ones. |
| `PYTORCH_TUNABLEOP_FILENAME` | `$PI05_FAST_ROOT/configs/tunableop/gfx1151_fast%d.csv` | `%d` is the GPU index. The latest command selects `gfx1151_2cam%d.csv` instead. |
| `TORCHINDUCTOR_CACHE_DIR` | `~/.cache/pi05-pytorch-fast/inductor` | Persistent compiler cache under `XDG_CACHE_HOME` if set. |
| `TORCHINDUCTOR_DETERMINISTIC` | unset | `1` avoids timing-based choices; an earlier run cost ~3.5 ms more. |

The TunableOp CSVs include library and GPU validators. After changing the
ROCm/PyTorch stack, use a **new writable filename** and
`PYTORCH_TUNABLEOP_TUNING=1` to tune missing shapes. Keep the shipped profiles
intact. Disable tuning again before measuring.

## Validation and alternative benchmarks

### GPU regression tests

```bash
source env.sh
python -m pytest -q tests/test_two_cam.py
```

The [test suite](tests/test_two_cam.py) passed 14 cases on the reference
machine. It uses synthetic inputs and does not require a checkpoint download.
Kernel tests are not a substitute for closed-loop evaluation.

### Output fidelity vs. baseline (cosine similarity)

[compare_cosine.py](scripts/compare_cosine.py) records real LIBERO inputs
and replays the same noise across configurations. It compares normalized
actions over 50 steps and the first seven dimensions. By default it replays
**all recorded camera slots**. The following is a reference comparison,
not a two-camera benchmark.

```bash
source env.sh
D=eval_out/cosine
python scripts/compare_cosine.py capture --out "$D/inputs.pt"
python scripts/compare_cosine.py dump --upstream --dtype float32 --out "$D/ref_fp32.pt"
python scripts/compare_cosine.py dump --out "$D/w4a4.pt"
python scripts/compare_cosine.py compare --ref "$D/ref_fp32.pt" \
    --json "$D/vs_ref_fp32.json" "$D/w4a4.pt"
```

In two-camera checks on 83 fixed-noise samples, round 1 matched its compiled
baseline exactly, as did fast quantization alone against round 1. Static
conditioning matched in eager mode but **not** after compilation. Against
the FP32 reference, mean/min cosine went from 0.98774/0.91418 to
0.98680/0.80997 with both round 2 changes. No equivalent cosine result is
reported here for round 5.

Inductor can choose different reduction orders when tuning a cold cache.
W4A4 can amplify small differences. Use a shared warm cache to compare builds
and report which settings and inputs were used. High cosine similarity does
not imply equal rollout success.

<details>
<summary>Historical three-slot fidelity results (83 samples, October–November 2026)</summary>

| Configuration vs. LeRobot FP32 | Mean cosine | Min | P5 | Relative L2 |
|---|---:|---:|---:|---:|
| LeRobot BF16 | 0.99996 | 0.99975 | 0.99991 | 0.8% |
| ROCm BF16 eager | 0.99995 | 0.99982 | 0.99988 | 1.0% |
| W4A4 + compile | 0.98751 | 0.87691 | 0.97079 | 14.8% |
| + trim to 64 and cache placeholder | 0.98791 | 0.86084 | 0.96810 | 14.4% |
| + v2 and GLU | 0.98872 | 0.89258 | 0.97133 | 14.2% |
| + TunableOp | 0.98851 | 0.91143 | 0.97210 | 14.3% |

</details>

### AOTInductor vs. torch.compile

[bench_aoti.py](scripts/bench_aoti.py) is an independent experiment. It
compares direct `sample_actions_1step` calls with pretrimmed inputs and fixed
noise. It bypasses the manual HIP Graph wrapper and does **not** measure the
same work as `bench_latency.py`.

```bash
source env.sh
PI05_BENCH_CAMS=2 PI05_LANG_TOKENS=64 PI05_CACHE_EMPTY_CAM=1 \
    PI05_W4A4_KERNEL=v2 PI05_W4A4_GLU=1 python scripts/bench_aoti.py
```

| Historical two-camera experiment (2026-12-09) | Median latency across runs | CPU enqueue |
|---|---:|---:|
| `torch.compile` | 63.6–64.6 ms | ~7.0 ms |
| AOTInductor | 63.0–63.8 ms | ~5.7 ms |

The `.pt2` package includes weights (~3.6 GB in this experiment) and is cached
under `~/.cache/pi05-pytorch-fast/aoti/` by default. Building uses a temporary
Inductor cache. Use `PI05_AOTI_REBUILD=1` after changing weights or code, or
set `PI05_AOTI_PACKAGE` to a separate path. Static shapes need separate
packages; there is no automatic long-prompt fallback. The W4A4 custom ops
still require Python registration.

## Profiling and memory

Use the `two_cam` array from the [benchmark](#two-camera-benchmark) to monitor
the same path over a longer window:

```bash
env "${two_cam[@]}" PI05_BENCH_CAMS=2 PI05_BENCH_ITERS=400 \
    python scripts/monitor_util.py --csv eval_out/util/bench_2cam.csv -- \
    python scripts/bench_latency.py
python scripts/plot_util.py eval_out/util/bench_2cam.csv --phase steady
```

[monitor_util.py](scripts/monitor_util.py) samples `/proc` and amdgpu sysfs at
100 ms intervals. The `steady` phase starts at `timed loop start`; the
summary skips the first two seconds by default. SMU metrics are filtered over
roughly one second, and DRAM bandwidth includes CPU and GPU traffic. Use
system memory above idle rather than summed process RSS: Inductor workers
can count the same shared libraries multiple times.
On `gpu_metrics` v3.0 the summary also prints `gfx_temp_c`, `gfx_limit_mhz`
and power (`spl`, `fppt`, `sppt`) and thermal (`thm_*`) throttle counters.
The counters are raw firmware deltas over the steady window, not percentages.

### Memory footprint

The **7.6 GB** peak and steady memory figures are from **2026-11-26**, before
the tiled GLU copies and manual HIP Graph. They are **not** measurements of
the latest configuration. In that three-slot test, the [streaming loader](pi05_fast/fast_load.py)
reduced load time from about 80 to 21 seconds.

| Historical loader change | Peak above idle | Steady above idle |
|---|---:|---:|
| Original LeRobot load | ~17 GB | ~12 GB |
| Pin glibc mmap threshold | 16.9 GB | 9.1 GB |
| Also drop unused LM heads | 16.9 GB | 7.7 GB |
| Also stream weights with meta initialization | 7.6 GB | 7.6 GB |

<details>
<summary>Per-kernel profiling and historical hardware counters</summary>

[profile_mem_compute.py](scripts/profile_mem_compute.py) uses `rocprofv3`
to profile separately compiled vision, language and denoising phases. Like
[bench_breakdown.py](scripts/bench_breakdown.py), it constructs three image
slots. Do not use its phase totals as the two-camera HIP Graph latency.

```bash
source env.sh
PI05_LANG_TOKENS=64 PI05_CACHE_EMPTY_CAM=1 \
    python scripts/profile_mem_compute.py collect --out eval_out/memcompute
python scripts/profile_mem_compute.py report --out eval_out/memcompute
```

The default collection uses one timing and four counter passes. Add
`--att-lib` with the trace decoder directory for instruction-level analysis.
The report includes `summary.md`, `phases.csv`, `kernel_summary.csv`,
`kernels.csv` and `timeline.png`. Counter collection serializes kernels; use
the counter-free pass for timing.

Historical results (2026-11-04, 79.8 ms GPU time per iteration):

| Phase | GPU ms | L2-miss read / write MB | GB/s | Memory unit busy | VALU issue |
|---|---:|---:|---:|---:|---:|
| Vision | 18.2 | 2111 / 378 | 137 | 66% | 8% |
| Prefix LM | 54.5 | 11781 / 1655 | 246 | 87% | 16% |
| Denoiser | 7.0 | 1088 / 1 | 155 | 71% | 2% |

L2 misses can be served from MALL or DRAM. `fabric_GBs` is therefore not
DRAM bandwidth. `mem_unit_busy_pct` includes stalls; `valu_issue_pct` counts
instructions, not the cycles occupied by WMMA. A separate historical 81 ms
run measured 98.8% GPU busy, about two CPU cores and 74.6 GB/s SoC DRAM
bandwidth during steady state.

</details>

## SnapFlow distillation

Training is separate from the inference setup above. The
[distillation guide](distill/snapflow/DISTILLATION.md) covers a fresh Ubuntu
24.04 AMD GPU machine, driver installation, a pinned conda environment,
teacher/tokenizer/LIBERO data, training and loss reports. No Tether checkout
or personal fork is required.

- [Validation results](distill/snapflow/VERIFICATION.md): fresh conda setup
  and a 100-step training run.
- [Container images](distill/snapflow/IMAGES.md): alternative container
  workflow, documented but not validated locally.

### Published 10,000-step student

[haojie233/pi05-snapflow-10k](https://huggingface.co/haojie233/pi05-snapflow-10k)
is a separate BF16 student trained from the converted LIBERO-90 mix teacher
with **QUANTILES** normalization. Keep its packaged processors and tokenizer
with its weights. Follow the [standalone loading instructions](distill/snapflow/DISTILLATION.md#7-download-the-published-10000-step-student)
for target-time-aware 1-NFE loading.

```bash
HF_ENDPOINT=https://huggingface.co hf download haojie233/pi05-snapflow-10k \
    --revision d002e044a4c2b87f2ff669eb2f37d91bfdedcc2e \
    --local-dir "$HOME/model_data/pi05-snapflow-10k"
```

## License and provenance

This project's original inference optimization code in [pi05_fast/](pi05_fast/),
including its HIP and Triton kernels, is licensed under the
[Apache License, Version 2.0](LICENSE) (`Apache-2.0`). This grant does not
relicense third-party code or the standalone distillation component.

- The standalone distillation component retains its [BUSL-1.1 license](distill/snapflow/LICENSE)
  and [notices](distill/snapflow/NOTICE.md).
- The [SnapFlow evaluation class](pi05_fast/snapflow_pi05.py) is adapted from
  Reflex VLA (Apache-2.0).
- The [antialias pass](pi05_fast/rocm_antialias.py) and parts of the
  [ROCm inference hooks](pi05_fast/rocm_pi05_optim.py) come from AMD
  `rocm-scripts` gfx1151 tests.
- Dependencies, model weights, tokenizers and datasets retain their respective
  terms. See [download_checkpoints.sh](scripts/download_checkpoints.sh) for
  the inference checkpoint, teacher, tokenizer and LIBERO sources.
