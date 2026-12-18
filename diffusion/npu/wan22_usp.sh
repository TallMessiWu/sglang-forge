#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo '用法: bash ./npu/wan22_usp.sh t2v|i2v|ti2v legacy|baseline|B|A|control NPU_ID ...'
    echo '指定 2/4/8 张卡。可设 MODEL_PATH、WEIGHTS、PRECISION、COMM_DTYPE、ALIGNED，详见 diffusion/README.md。'
}
case "${1:-}" in
    --help|-h) usage; exit 0 ;;
    t2v) model=T2V-A14B ;;
    ti2v) model=TI2V-5B ;;
    i2v) model=I2V-A14B ;;
    *) usage >&2; exit 2 ;;
esac
task=$1
variant=${2:-}
precision=${PRECISION:-mxfp8}
aligned=${ALIGNED:-0}
case "$variant" in
    legacy|baseline) comm=none ;;
    B|A) comm=mxfp8 ;;
    control) comm=${COMM_DTYPE:-none} ;;
    *) usage >&2; exit 2 ;;
esac
if [[ "$variant" != control && ( "$precision" != mxfp8 || "${COMM_DTYPE:-$comm}" != "$comm" ) ]]; then
    echo "精度或通信格式与 $variant 不符，请用 control 单独测量。" >&2
    exit 2
fi
case "$precision" in bf16|fp8|mxfp8) ;; *) usage >&2; exit 2 ;; esac
case "$comm" in none|fp8_e4m3|mxfp8) ;; *) usage >&2; exit 2 ;; esac
case "$aligned" in 0|1) ;; *) usage >&2; exit 2 ;; esac
shift 2
case $# in 2|4|8) ;; *) usage >&2; exit 2 ;; esac
for id in "$@"; do [[ "$id" =~ ^[0-9]+$ ]] || { usage >&2; exit 2; }; done

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/../../llm/npu/common/npu-launch.sh" || exit $?
weights=${WEIGHTS:-online}
if [[ "$task" == i2v ]]; then weights=${WEIGHTS:-offline}; fi
base="/mnt/share/weight/Wan2.2-$model-Diffusers"
case "$weights" in
    online|bf16)
        MODEL_PATH=${MODEL_PATH:-$base}
        npu_check_online_model_path || exit $?
        ;;
    offline)
        case "$task" in
            i2v) base="$base-MXFP8-G2" ;;
            ti2v) base="$base-mxfp8" ;;
            t2v) base="$base-MXFP8" ;;
        esac
        MODEL_PATH=${MODEL_PATH:-$base}
        npu_check_offline_model_path || exit $?
        ;;
    *) usage >&2; exit 2 ;;
esac
if [[ -n "${WAN22_TRIAL_DIR:-}" ]]; then
    # The acceptance matrix owns a fixed set of reserved cards. Never clean or reassign.
    npu_resolve_devices 1 "$@" || exit $?
    out="$WAN22_TRIAL_DIR"
else
    npu_prepare_launch 1 "$@" || exit $?
    root="$PWD/outputs_wan22_usp/$task/$variant"
    mkdir -p "$root"
    out=$(mktemp -d "$root/${NPU_TP_SIZE}p-XXXXXX")
fi
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$PWD/outputs_wan22_usp/cache"
export TMP="$TMPDIR" TEMP="$TMPDIR" ASCEND_WORK_PATH="$out/ascend"
export HF_HOME="$XDG_CACHE_HOME/huggingface" TORCH_HOME="$XDG_CACHE_HOME/torch"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" ASCEND_CACHE_PATH="$XDG_CACHE_HOME/ascend"
export SGLANG_DIFFUSION_CACHE_ROOT="$XDG_CACHE_HOME/sgl_diffusion"
export SGLANG_CACHE_DIT_ENABLED=0 SGLANG_DIFFUSION_STAGE_LOGGING=1
export SGLANG_DIFFUSION_ENABLE_MXFP8_ATTENTION=0
if [[ "$precision" == mxfp8 ]]; then export SGLANG_DIFFUSION_ENABLE_MXFP8_ATTENTION=1; fi
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$ASCEND_WORK_PATH" "$ASCEND_CACHE_PATH"
echo "输出目录 $out"
python3 -u "$script_dir/wan22_usp.py" run "$out" "$MODEL_PATH" "$task" "$variant" \
    "$weights" "$precision" "$comm" "$aligned" 2>&1 | tee "$out/run.log"
