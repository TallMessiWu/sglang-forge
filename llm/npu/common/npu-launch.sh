#!/usr/bin/env bash

# 仅解析设备和并行设备数，不清理进程；首参为调用脚本自己的默认值。
# NPU_TP_SIZE 在 LLM 中用于 --tp，在 Diffusion 中用于 --num-gpus。
npu_resolve_devices() {
    local default_tp=$1 count id seen=" "
    shift
    local -a devices=("$@")

    if [[ $# -eq 0 || ( $# -eq 1 && $1 == all ) ]]; then
        if ! count=$(env -u ASCEND_RT_VISIBLE_DEVICES python3 -c 'import torch_npu; print(torch_npu.npu.device_count())') \
            || [[ ! "$count" =~ ^[1-9][0-9]*$ ]]; then
            echo "错误：无法获取可用 NPU 数量或没有可用 NPU。" >&2
            return 1
        fi
        devices=()
        for ((id=0; id<count; id++)); do devices+=("$id"); done
    else
        for id in "${devices[@]}"; do
            if [[ ! "$id" =~ ^(0|[1-9][0-9]*)$ || "$seen" == *" $id "* ]]; then
                echo "错误：无效或重复卡号 $id；请传 NPU_ID ... 或单独传 all。" >&2
                return 2
            fi
            seen+="$id "
        done
    fi

    NPU_TP_SIZE=$default_tp
    if [[ $# -gt 0 ]]; then NPU_TP_SIZE=${#devices[@]}; fi
    export ASCEND_RT_VISIBLE_DEVICES
    ASCEND_RT_VISIBLE_DEVICES=$(IFS=,; echo "${devices[*]}")
    echo "🚀 [启动任务] 并行设备数=$NPU_TP_SIZE，ASCEND_RT_VISIBLE_DEVICES=$ASCEND_RT_VISIBLE_DEVICES"
}

# 由模型启动脚本 source；参数为 DEFAULT_TP [-f|--force] [NPU_ID ... | all]。
# 所有清理失败（含 Esc 取消）必须由调用方用 `|| exit $?` 中止启动。
npu_prepare_launch() {
    local default_tp=$1 arg cleaner_path status selected_devices
    shift
    local -a devices=() cleaner_args=()
    for arg in "$@"; do
        case "$arg" in
            -f|--force) cleaner_args+=("$arg") ;;
            *) devices+=("$arg") ;;
        esac
    done

    npu_resolve_devices "$default_tp" "${devices[@]}" || return $?
    if [[ ${#devices[@]} -eq 0 ]]; then
        # 不指定卡号（包括仅传 -f）时，保留不清理进程的行为。
        echo "⚠️ 未传入 NPU 卡号，保留脚本默认并行设备数，跳过清理。"
        return 0
    fi

    cleaner_path="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/../npu-cleaner.sh"
    if [[ -x "$cleaner_path" ]]; then
        # 传入已展开的卡号，stdout 专用于返回最终选择；清理器提示走 stderr/TTY。
        IFS=, read -r -a devices <<< "$ASCEND_RT_VISIBLE_DEVICES"
        echo "🧹 [前置任务] 检查 NPU (${devices[*]}) 的资源..."
        if selected_devices=$("$cleaner_path" --select-devices "${cleaner_args[@]}" "${devices[@]}"); then
            IFS=, read -r -a devices <<< "$selected_devices"
            if [[ ${#devices[@]} -ne "$NPU_TP_SIZE" ]]; then
                echo "取消模型启动：选卡结果不满足原定卡数 $NPU_TP_SIZE。" >&2
                return 1
            fi
            if [[ "$selected_devices" != "$ASCEND_RT_VISIBLE_DEVICES" ]]; then
                npu_resolve_devices "$default_tp" "${devices[@]}" || return $?
            fi
            sleep 1
            echo "✅ [前置任务] 进程检查完成，继续启动！"
        else
            status=$?
            echo "取消模型启动：NPU 清理未完成。" >&2
            return "$status"
        fi
    else
        echo "⚠️ 警告：未找到可执行的清理脚本 $cleaner_path，将跳过清理直接启动。"
    fi
}

npu_parse_extra_args() {
    EXTRA_ARGS_ARR=()
    if [[ -n "${EXTRA_ARGS:-}" ]]; then
        read -r -a EXTRA_ARGS_ARR <<< "$EXTRA_ARGS"
        echo "➕ [EXTRA] 追加启动参数：${EXTRA_ARGS}"
    fi
}

npu_parse_mtp_args() {
    MTP_ARGS=()
    if [[ "${MTP:-0}" == "1" ]]; then
        MTP_ARGS=(
            --speculative-algorithm NEXTN
            --speculative-num-steps 3
            --speculative-eagle-topk 1
            --speculative-num-draft-tokens 4
        )
        echo "🔮 [MTP] NEXTN 已开启：num-steps=3, eagle-topk=1, num-draft-tokens=4"
    fi
}

npu_check_online_model_path() {
    local comp
    if [ ! -d "$MODEL_PATH" ]; then
        echo "错误：原始权重目录不存在：$MODEL_PATH" >&2
        return 1
    fi
    for comp in "" "/transformer" "/transformer_2"; do
        if [ -f "${MODEL_PATH}${comp}/quant_model_description.json" ]; then
            echo "错误：$MODEL_PATH 是 ModelSlim 离线量化 checkpoint，请使用 offline 启动脚本。" >&2
            return 1
        fi
    done
}

npu_check_offline_model_path() {
    if [ ! -f "$MODEL_PATH/quant_model_description.json" ] &&
        [ ! -f "$MODEL_PATH/transformer/quant_model_description.json" ] &&
        [ ! -f "$MODEL_PATH/transformer_2/quant_model_description.json" ]; then
        echo "错误：离线 ModelSlim 权重缺少 $MODEL_PATH/quant_model_description.json" >&2
        return 1
    fi
}

# 从同目录对应的 *_bf16.sh 读取默认 MODEL_PATH，使 online 脚本与 BF16 基线共享唯一权重路径。
npu_default_bf16_model_path() {
    local bf16_script=$1 val
    val=$(awk '
        /^MODEL_PATH="\$\{MODEL_PATH:-\/[^"$`]+\}"$/ {
            v = $0
            sub(/^MODEL_PATH="\$\{MODEL_PATH:-/, "", v)
            sub(/\}"$/, "", v)
            print v
            exit
        }
    ' "$bf16_script")
    if [[ -z "$val" ]]; then
        echo "错误：无法从 $bf16_script 读取默认 MODEL_PATH。" >&2
        return 1
    fi
    printf '%s\n' "$val"
}

# Qwen NPU serving 唯一入口；统一承载 FIA、SSM BF16、MTP、EXTRA_ARGS、清卡与在/离线路径校验。
# 用法: npu_serve_qwen <qwen3|qwen3.5> <bf16|online|offline> <quant|none> [launcher args...]
npu_serve_qwen() {
    local family=$1 mode=$2 quant=$3
    shift 3
    local -a quant_args=() mtp_args=()

    case "$family" in
        qwen3|qwen3.5) ;;
        *) echo "错误：不支持的 Qwen 家族：$family（应为 qwen3 或 qwen3.5）。" >&2; return 2 ;;
    esac
    case "$mode" in
        bf16)
            if [[ "$quant" != none ]]; then
                echo "错误：bf16 模式不允许传 --quantization（收到：$quant）。" >&2
                return 2
            fi
            ;;
        online)
            if [[ -z "$quant" || "$quant" == none || "$quant" == modelslim ]]; then
                echo "错误：online 模式必须指定有效在线量化方案（收到：$quant）。" >&2
                return 2
            fi
            npu_check_online_model_path || return $?
            quant_args=(--quantization "$quant")
            ;;
        offline)
            if [[ "$quant" != none ]]; then
                echo "错误：offline ModelSlim 模式由 quant_model_description.json 自动识别，禁止传 --quantization（收到：$quant）。" >&2
                return 2
            fi
            npu_check_offline_model_path || return $?
            ;;
        *) echo "错误：不支持的启动模式：$mode（应为 bf16、online 或 offline）。" >&2; return 2 ;;
    esac

    npu_prepare_launch 1 "$@" || return $?
    export ASCEND_USE_FIA=1

    if [[ "$family" == qwen3.5 ]]; then
        export SGLANG_MAMBA_SSM_DTYPE="${SGLANG_MAMBA_SSM_DTYPE:-bfloat16}"
        npu_parse_mtp_args
        mtp_args=(${MTP_ARGS[@]+"${MTP_ARGS[@]}"})
    fi
    npu_parse_extra_args

    exec sglang serve \
        --model-path "$MODEL_PATH" \
        --host "${SERVER_HOST:-127.0.0.1}" \
        --port "${VLLM_PORT:-6969}" \
        ${quant_args[@]+"${quant_args[@]}"} \
        --device npu \
        --tp "$NPU_TP_SIZE" \
        --reasoning-parser qwen3 \
        --context-length "${CONTEXT_LENGTH:-131072}" \
        --trust-remote-code \
        ${mtp_args[@]+"${mtp_args[@]}"} \
        ${EXTRA_ARGS_ARR[@]+"${EXTRA_ARGS_ARR[@]}"}
}
