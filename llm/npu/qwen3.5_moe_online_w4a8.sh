#!/usr/bin/env bash
set -euo pipefail

# 用法: [MODEL_PATH=...] [VLLM_PORT=6969] [CONTEXT_LENGTH=131072] [MTP=1] [EXTRA_ARGS="..."] $0 [-f|--force] [NPU_ID ... | all]
# 在线 W4A8：必须使用原始 BF16/FP16 checkpoint，不可使用离线 packed 权重。
MODEL_PATH="${MODEL_PATH:-/mnt/share/weight/Qwen3.6-35B-A3B}"

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/common/npu-launch.sh" || exit $?
npu_check_online_model_path || exit $?
npu_prepare_launch 1 "$@" || exit $?

export ASCEND_USE_FIA=1
export SGLANG_MAMBA_SSM_DTYPE="${SGLANG_MAMBA_SSM_DTYPE:-bfloat16}"

npu_parse_mtp_args
npu_parse_extra_args

exec sglang serve \
    --model-path "$MODEL_PATH" \
    --host "${SERVER_HOST:-127.0.0.1}" \
    --port "${VLLM_PORT:-6969}" \
    --quantization mxfp_w4a8 \
    --device npu \
    --tp "$NPU_TP_SIZE" \
    --reasoning-parser qwen3 \
    --context-length "${CONTEXT_LENGTH:-131072}" \
    --trust-remote-code \
    ${MTP_ARGS[@]+"${MTP_ARGS[@]}"} ${EXTRA_ARGS_ARR[@]+"${EXTRA_ARGS_ARR[@]}"}
