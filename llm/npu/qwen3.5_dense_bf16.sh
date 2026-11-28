#!/usr/bin/env bash
set -euo pipefail

# 用法: [MODEL_PATH=...] [VLLM_PORT=6969] [CONTEXT_LENGTH=131072] [MTP=1] [EXTRA_ARGS="..."] $0 [-f|--force] [NPU_ID ... | all]
MODEL_PATH="${MODEL_PATH:-/mnt/share/weight/Qwen3.5-27B}"

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/common/npu-launch.sh" || exit $?
npu_prepare_launch 1 "$@" || exit $?

# A5(Ascend 950) 走 FIA 融合注意力算子 npu_fused_infer_attention_score，避开默认 ATB 路径。
export ASCEND_USE_FIA=1
# NPU GDN/SSM state 默认 BF16，与权重量化格式无关；允许显式覆盖。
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
