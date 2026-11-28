#!/usr/bin/env bash
set -euo pipefail

# 用法: [MODEL_PATH=...] [EXTRA_ARGS="..."] $0 [-f|--force] [NPU_ID ... | all]
MODEL_PATH="${MODEL_PATH:-/mnt/share/weight/Wan2.2-TI2V-5B-Diffusers}"

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/../../llm/npu/common/npu-launch.sh" || exit $?
npu_prepare_launch 1 "$@" || exit $?
npu_parse_extra_args

exec sglang generate \
    --model-path "$MODEL_PATH" \
    --image-path "$(cd -- "$script_dir/.." && pwd)/assets/gyro.jpg" \
    --prompt "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage." \
    --height 704 --width 1280 \
    --num-gpus "$NPU_TP_SIZE" \
    --num-frames 81 \
    --num-inference-steps 40 \
    --guidance-scale 5.0 --fps 24 --seed 42 \
    --output-path ./outputs_bf16 \
    ${EXTRA_ARGS_ARR[@]+"${EXTRA_ARGS_ARR[@]}"}
