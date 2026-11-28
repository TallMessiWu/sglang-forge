#!/usr/bin/env bash
set -euo pipefail

# 用法: [MODEL_PATH=...] [EXTRA_ARGS="..."] $0 [-f|--force] [NPU_ID ... | all]
MODEL_PATH="${MODEL_PATH:-/mnt/share/weight/Wan2.2-I2V-A14B-Diffusers-MXFP8-G2}"
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/../../llm/npu/common/npu-launch.sh" || exit $?
npu_check_offline_model_path || exit $?

# MXFP8 Attention 生成结果单独保存，避免覆盖原来的非量化 Attention 视频。
output_dir="$PWD/outputs_i2v_mxfp8_fa_check"

# Keep generated video, logs, temporary files and caches in the current directory.
export TMPDIR="$output_dir/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export XDG_CACHE_HOME="$output_dir/cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub" HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TORCH_EXTENSIONS_DIR="$TORCH_HOME/extensions"
export TORCHINDUCTOR_CACHE_DIR="$TORCH_HOME/inductor"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export SGLANG_DIFFUSION_CACHE_ROOT="$XDG_CACHE_HOME/sgl_diffusion"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
exec > >(tee -a "$output_dir/run.log") 2>&1

npu_prepare_launch 1 "$@" || exit $?
npu_parse_extra_args

export SGLANG_DIFFUSION_ENABLE_MXFP8_ATTENTION="${SGLANG_DIFFUSION_ENABLE_MXFP8_ATTENTION:-1}"
# 不指定 backend：验证自动选择。当前 gyro.jpg 按 1024x720 的目标面积调整为
# 704x1024，81 帧对应 59136 tokens，可被 64 整除；换图片后需重新核对。
# 请求尺寸不在模型推荐列表，会有警告；保留对齐尺寸，以 40 步生成观察视频效果。
echo "[MXFP8 FA check] SGLANG_DIFFUSION_ENABLE_MXFP8_ATTENTION=$SGLANG_DIFFUSION_ENABLE_MXFP8_ATTENTION; steps=40"
echo "[MXFP8 FA check] 检查运行时 MXFP8 专用日志；仅选到 fa 后端不算生效。"

sglang generate \
  --model-path "$MODEL_PATH" \
  --image-path "$(cd -- "$script_dir/.." && pwd)/assets/gyro.jpg" \
  --prompt "A man slowly blinks, his hair and clothes move gently in the wind, raindrops fall, subtle natural motion, stable camera." \
  --height 720 --width 1024 --num-gpus "$NPU_TP_SIZE" \
  --num-frames 81 --num-inference-steps 40 \
  --guidance-scale 5.0 --fps 24 --seed 42 \
  --output-path "$output_dir" --output-file-name wan22_i2v_mxfp8.mp4 \
  ${EXTRA_ARGS_ARR[@]+"${EXTRA_ARGS_ARR[@]}"}
