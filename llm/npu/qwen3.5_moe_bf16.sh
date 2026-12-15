#!/usr/bin/env bash
set -euo pipefail

# 用法: [MODEL_PATH=...] [VLLM_PORT=6969] [CONTEXT_LENGTH=131072] [MTP=1] [EXTRA_ARGS="..."] $0 [-f|--force] [NPU_ID ... | all]
MODEL_PATH="${MODEL_PATH:-/mnt/share/weight/Qwen3.6-35B-A3B}"

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/common/npu-launch.sh" || exit $?
npu_serve_qwen qwen3.5 bf16 none "$@" || exit $?
