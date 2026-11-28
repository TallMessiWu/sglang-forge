#!/usr/bin/env bash
set -euo pipefail

# 用法: [MODEL_PATH=...] [EXTRA_ARGS="..."] $0 [-f|--force] [NPU_ID ... | all]
MODEL_PATH="${MODEL_PATH:-/mnt/share/weight/Wan2.2-T2V-A14B-Diffusers}"

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/../../llm/npu/common/npu-launch.sh" || exit $?
npu_prepare_launch 1 "$@" || exit $?
npu_parse_extra_args

echo "基线BF16"
exec sglang generate \
    --model-path "$MODEL_PATH" \
    --prompt "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage." \
    --height 704 --width 1280 --num-gpus "$NPU_TP_SIZE" --num-frames 81 --num-inference-steps 40 \
    ${EXTRA_ARGS_ARR[@]+"${EXTRA_ARGS_ARR[@]}"}
