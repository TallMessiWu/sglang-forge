#!/usr/bin/env bash
set -euo pipefail

# 用法: [MODEL_PATH=...] [VLLM_PORT=6969] [CONTEXT_LENGTH=131072] [MTP=1] [EXTRA_ARGS="..."] $0 [-f|--force] [NPU_ID ... | all]
# 在线量化（mxfp_w4a8）：默认复用 qwen3.5_dense_bf16.sh 的原始 BF16/FP16 权重路径。
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/common/npu-launch.sh" || exit $?
MODEL_PATH="${MODEL_PATH:-$(npu_default_bf16_model_path "$script_dir/qwen3.5_dense_bf16.sh")}"
npu_serve_qwen qwen3.5 online mxfp_w4a8 "$@" || exit $?
