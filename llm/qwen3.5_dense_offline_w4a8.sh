#!/usr/bin/env bash
set -euo pipefail

# 用法: [MODEL_PATH=...] [VLLM_PORT=6969] [CONTEXT_LENGTH=131072] [MTP=1] [EXTRA_ARGS="..."] $0 [-f|--force] [NPU_ID ... | all]
# 离线 ModelSlim：由 quant_model_description.json 自动选择 scheme，不传 --quantization。
MODEL_PATH="${MODEL_PATH:-/mnt/share/weight/Qwen3.6-27B_mxfp-w4a8-0821}"

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/common/npu-launch.sh" || exit $?
npu_check_offline_model_path || exit $?
npu_prepare_launch 1 "$@" || exit $?

export ASCEND_USE_FIA=1
export SGLANG_MAMBA_SSM_DTYPE="${SGLANG_MAMBA_SSM_DTYPE:-bfloat16}"

npu_parse_mtp_args
npu_parse_extra_args

exec sglang serve \
    --model-path "$MODEL_PATH" \
    --host "${SERVER_HOST:-127.0.0.1}" \
    --port "${VLLM_PORT:-6969}" \
    --device npu \
    --tp "$NPU_TP_SIZE" \
    --reasoning-parser qwen3 \
    --context-length "${CONTEXT_LENGTH:-131072}" \
    --trust-remote-code \
    ${MTP_ARGS[@]+"${MTP_ARGS[@]}"} ${EXTRA_ARGS_ARR[@]+"${EXTRA_ARGS_ARR[@]}"}
