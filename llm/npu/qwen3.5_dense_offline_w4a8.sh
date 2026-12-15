#!/usr/bin/env bash
set -euo pipefail

# 用法: [MODEL_PATH=...] [VLLM_PORT=6969] [CONTEXT_LENGTH=131072] [MTP=1] [EXTRA_ARGS="..."] $0 [-f|--force] [NPU_ID ... | all]
# 离线 ModelSlim：由 quant_model_description.json 自动选择 scheme，不传 --quantization。
MODEL_PATH="${MODEL_PATH:-/mnt/share/weight/Qwen3.6-27B_mxfp-w4a8-0821}"

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/common/npu-launch.sh" || exit $?
npu_serve_qwen qwen3.5 offline none "$@" || exit $?
