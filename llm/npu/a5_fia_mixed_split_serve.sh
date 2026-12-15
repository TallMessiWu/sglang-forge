#!/usr/bin/env bash
#
# A5 混合 chunked-prefill FIA 拆分：起服务
#
# 用 benchmarks/a5_fia_mixed_split_bench.sh 打流量。off/on 两组必须分别重启本脚本，
# 因为开关是启动期读取的环境变量。
#
# 拆分只在调度器真的形成 mixed batch 时才生效，所以这里必须带
# --enable-mixed-chunk，且 --chunked-prefill-size 要小于请求的输入长度，
# 否则 prefill 一步做完，永远不会和 decode 混在同一个 batch 里。
#
# --chunked-prefill-size 同时是 mixed batch 里 prefill 段的长度上限：调大
# 输入长度没用，那一段永远不会超过这个值。vllm-ascend#11948 测出收益的
# 那个 batch，prefill 段有 11274 token，收益的大头（566us / 全部 811us）
# 就来自 prefill 段本身变规整；chunk 开在 1024 基本榨不出这部分。

set -euo pipefail

usage() {
    cat <<'EOF'
用法:
  a5_fia_mixed_split_serve.sh <off|on> [-f|--force] [NPU 卡号... | all]
  目标卡上有任何 PID 时 Enter 确认清理、P 保留进程并继续、R 换空闲卡、W 自动等待空闲卡、Esc 取消；-f 跳过确认并清理。
  卡号数量决定 TP；all 使用全部卡；不传卡号则全部可见、默认 TP=1、不清理。

示例:
  ./llm/npu/a5_fia_mixed_split_serve.sh off 0
  ./llm/npu/a5_fia_mixed_split_serve.sh on 0
  ./llm/npu/a5_fia_mixed_split_serve.sh on all

环境变量覆盖:
  MODEL_PATH            模型权重      (默认 /mnt/share/weight/Qwen3.5-27B)
  SERVER_HOST           监听地址      (默认 127.0.0.1)
  SERVER_PORT           监听端口      (默认 $VLLM_PORT，再默认 6969)
  CONTEXT_LENGTH        最大上下文    (默认 10240)
  CHUNKED_PREFILL_SIZE  prefill 分块  (默认 4096，同时是 mixed batch 里
                                       prefill 段的长度上限)
  BENCH_ROOT            结果/trace 根 (默认 <repo>/llm/fia_bench)
EOF
}

if [[ $# -lt 1 ]]; then
    usage
    exit 2
fi

mode=$1
shift

case "$mode" in
    off) split_enabled=0 ;;
    on)  split_enabled=1 ;;
    *)
        echo "❌ 无效模式: $mode (应为 off 或 on)" >&2
        usage
        exit 2
        ;;
esac

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/../.." && pwd)

model_path=${MODEL_PATH:-/mnt/share/weight/Qwen3.5-27B}
host=${SERVER_HOST:-127.0.0.1}
port=${SERVER_PORT:-${VLLM_PORT:-6969}}
context_length=${CONTEXT_LENGTH:-10240}
chunked_prefill_size=${CHUNKED_PREFILL_SIZE:-4096}
bench_root=${BENCH_ROOT:-${repo_root}/llm/fia_bench}
profile_dir="${bench_root}/${mode}"

# ================= 1. 前置清理 NPU =================
source "$script_dir/common/npu-launch.sh" || exit $?
npu_prepare_launch 1 "$@" || exit $?

# ================= 2. 环境变量 =================
# A5(Ascend 950) 走 FIA 融合注意力算子 npu_fused_infer_attention_score；
# 否则默认走 ATB SelfAttentionOperation，在 A5 上 warmup 会崩。
export ASCEND_USE_FIA=1
# 默认 Qwen3.5 模型的 NPU GDN/SSM state 使用 BF16；允许显式覆盖。
export SGLANG_MAMBA_SSM_DTYPE="${SGLANG_MAMBA_SSM_DTYPE:-bfloat16}"

# 混合 batch 的 FIA 拆分开关。代码里默认就是开的，这里显式写死是为了让
# off 组也能明确关掉，两组之间只差这一个变量。
export SGLANG_NPU_FIA_MIXED_SPLIT=$split_enabled

# /start_profile 需要这个目录已经存在。
export SGLANG_TORCH_PROFILER_DIR=$profile_dir
mkdir -p "$profile_dir"

echo "🚀 [启动任务] FIA mixed split = ${mode} (SGLANG_NPU_FIA_MIXED_SPLIT=${split_enabled})"
echo "    设备可见性: ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-<unset>}"
echo "    profiler 目录: $profile_dir"
echo "    分块大小: $chunked_prefill_size (输入长度必须大于它才会产生 mixed batch)"

# ================= 3. 起服务 =================
npu_parse_extra_args
exec sglang serve \
    --model-path "$model_path" \
    --host "$host" \
    --port "$port" \
    --device npu \
    --tp "$NPU_TP_SIZE" \
    --context-length "$context_length" \
    --enable-mixed-chunk \
    --chunked-prefill-size "$chunked_prefill_size" \
    --reasoning-parser qwen3 \
    --trust-remote-code \
    ${EXTRA_ARGS_ARR[@]+"${EXTRA_ARGS_ARR[@]}"}
