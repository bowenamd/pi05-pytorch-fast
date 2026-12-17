#!/usr/bin/env bash
# Fastest two-camera latency benchmark with all optimized settings preset.
#
#   bash scripts/bench_2cam_fast.sh
#   PI05_BENCH_ITERS=300 PI05_HIP_GRAPH=0 bash scripts/bench_2cam_fast.sh
#
# Any PI05_* setting below can be overridden from the environment.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TUNABLEOP_2CAM="${PKG_ROOT}/configs/tunableop/gfx1151_2cam%d.csv"
TUNABLEOP_DEFAULT="${PKG_ROOT}/configs/tunableop/gfx1151_fast%d.csv"

die() { echo "ERROR: $*" >&2; exit 1; }

(( $# == 0 )) || die "usage: $0 (configure with PI05_* environment variables)"

[[ -f "${PKG_ROOT}/env.sh" ]] || die "missing env.sh — run: ROCM_ARCH=gfx1151 bash scripts/setup.sh -y"

# env.sh sets the generic profile; keep an explicit user choice, replace the default.
if [[ -z "${PYTORCH_TUNABLEOP_FILENAME:-}" || "${PYTORCH_TUNABLEOP_FILENAME}" == "${TUNABLEOP_DEFAULT}" ]]; then
  export PYTORCH_TUNABLEOP_FILENAME="${TUNABLEOP_2CAM}"
fi
export PI05_LANG_TOKENS="${PI05_LANG_TOKENS:-64}"
export PI05_CACHE_EMPTY_CAM="${PI05_CACHE_EMPTY_CAM:-1}"
export PI05_HIP_GRAPH="${PI05_HIP_GRAPH:-1}"
export PI05_W4A4_KERNEL="${PI05_W4A4_KERNEL:-v2}"
export PI05_W4A4_GLU="${PI05_W4A4_GLU:-1}"
export PI05_W4A4_M576="${PI05_W4A4_M576:-1}"
export PI05_W4A4_FAST_QUANT="${PI05_W4A4_FAST_QUANT:-1}"
export PI05_STATIC_COND="${PI05_STATIC_COND:-1}"
export PI05_W4A4_FIXED_K="${PI05_W4A4_FIXED_K:-1}"
export PI05_SIGLIP_ATTN="${PI05_SIGLIP_ATTN:-1}"
export PI05_W4A4_GLU_TILES="${PI05_W4A4_GLU_TILES:-1}"
export PI05_EXPERT_MM="${PI05_EXPERT_MM:-1}"
export PI05_BENCH_CAMS=2
export PI05_BENCH_ITERS="${PI05_BENCH_ITERS:-100}"

# shellcheck disable=SC1091
source "${PKG_ROOT}/env.sh"

ckpt="${POLICY_ID:-${HOME}/model_data/pi05_snapflow_1nfe}"
[[ -d "${ckpt}" ]] || die "checkpoint ${ckpt} not found — run: bash scripts/download_checkpoints.sh all"
[[ -d "${PI05_W4A4_PACK}" ]] || die "W4A4 pack ${PI05_W4A4_PACK} not found — run: python scripts/pack_w4a4_prefix.py --model ${ckpt} --out models/w4a4_prefix"

echo "==> two-camera benchmark: iters=${PI05_BENCH_ITERS} tunableop=${PYTORCH_TUNABLEOP_FILENAME}"
log="$(mktemp -t pi05_bench_2cam.XXXXXX.log)"
trap 'rm -f "${log}"' EXIT
python "${SCRIPT_DIR}/bench_latency.py" 2>&1 | tee "${log}"

missing=0
for marker in "kernel=v2 gelu-fused MLPs=18" "HIP graph captured (2 cameras, 64 language tokens)"; do
  if grep -qF "${marker}" "${log}"; then
    echo "==> OK: ${marker}"
  else
    echo "==> WARN: missing '${marker}' — optimized path not fully active" >&2
    missing=1
  fi
done
exit "${missing}"
