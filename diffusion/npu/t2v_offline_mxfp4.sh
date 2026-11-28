#!/usr/bin/env bash
set -euo pipefail

# 用法: [MODEL_PATH=...] [EXTRA_ARGS="..."] $0 [-f|--force] [NPU_ID ... | all]
# 离线量化 mxfp4：由 quant_model_description.json 自动检测 scheme。
MODEL_PATH="${MODEL_PATH:-/mnt/share/weight/Wan2.2-T2V-A14B-Diffusers-MXFP4}"

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/../../llm/npu/common/npu-launch.sh" || exit $?
npu_check_offline_model_path || exit $?
npu_prepare_launch 1 "$@" || exit $?
npu_parse_extra_args

echo "离线量化mxfp4"
exec sglang generate \
    --model-path "$MODEL_PATH" \
    --prompt "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage." \
    --height 704 --width 1280 --num-gpus "$NPU_TP_SIZE" --num-frames 81 --num-inference-steps 40 \
    ${EXTRA_ARGS_ARR[@]+"${EXTRA_ARGS_ARR[@]}"}
