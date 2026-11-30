#!/usr/bin/env bash

set -euo pipefail

IMAGE_PROMPT='请客观描述这张图片的内容，包括场景、主要主体、主体特征、动作以及主体之间的位置关系。不要编造图片中不可见的信息。'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${BASE_DIR:-${SCRIPT_DIR}/assets}"
VLLM_PORT="${VLLM_PORT:-6969}"
MODEL_NAME="${MODEL_NAME:-qwen3.5}"
CHAT_URL="http://127.0.0.1:${VLLM_PORT}/v1/chat/completions"

if [[ -t 1 ]] && [[ -z "${NO_COLOR:-}" ]]; then
    C_BOLD=$'\033[1m'
    C_DIM=$'\033[2m'
    C_RED=$'\033[31m'
    C_GREEN=$'\033[32m'
    C_CYAN=$'\033[36m'
    C_BLUE=$'\033[34m'
    C_RESET=$'\033[0m'
else
    C_BOLD=''
    C_DIM=''
    C_RED=''
    C_GREEN=''
    C_CYAN=''
    C_BLUE=''
    C_RESET=''
fi

PASS_COUNT=0
FAIL_COUNT=0
TOTAL_COUNT=0

print_banner() {
    local label="$1"
    local title="$2"
    printf '%s========================================================================%s\n' "$C_BLUE" "$C_RESET"
    printf '%s[%s]%s %s\n' "$C_BOLD" "$label" "$C_RESET" "$title"
    printf '%s------------------------------------------------------------------------%s\n' "$C_DIM" "$C_RESET"
}

format_response() {
    local body="$1"
    local http_code="$2"
    local elapsed="$3"

    if [[ -z "$body" ]] || ! printf '%s' "$body" | jq -e . >/dev/null 2>&1; then
        printf '%s[FAIL]%s HTTP %s | Time: %ss\n' "$C_RED" "$C_RESET" "$http_code" "$elapsed"
        printf '%s\n' "${body:-<empty response>}"
        return 1
    fi

    local is_err=0
    if [[ "$http_code" =~ ^[0-9]+$ ]] && (( http_code >= 400 )); then
        is_err=1
    elif printf '%s' "$body" | jq -e '.object == "error" or .error != null' >/dev/null 2>&1; then
        is_err=1
    fi

    if [[ "$is_err" -eq 1 ]]; then
        local err_msg
        err_msg=$(printf '%s' "$body" | jq -r '
            if (.error | type) == "object" then
                ((.error.type // "Error") + ": " + (.error.message // (.error | tostring)))
            elif .error != null then
                (.error | tostring)
            else
                ((.type // "Error") + ": " + (.message // tostring))
            end
        ')
        printf '%s[FAIL]%s HTTP %s | Time: %ss\n' "$C_RED" "$C_RESET" "$http_code" "$elapsed"
        printf '  %s\n' "$err_msg"
        return 1
    fi

    if ! printf '%s' "$body" | jq -e '(.choices | type == "array") and (.choices | length > 0)' >/dev/null 2>&1; then
        printf '%s[OK]%s HTTP %s | Time: %ss\n' "$C_GREEN" "$C_RESET" "$http_code" "$elapsed"
        printf '%s' "$body" | jq .
        return 0
    fi

    local finish_reason prompt_tok comp_tok total_tok reasoning content
    finish_reason=$(printf '%s' "$body" | jq -r '.choices[0].finish_reason // "unknown"')
    prompt_tok=$(printf '%s' "$body" | jq -r '.usage.prompt_tokens // "-"')
    comp_tok=$(printf '%s' "$body" | jq -r '.usage.completion_tokens // "-"')
    total_tok=$(printf '%s' "$body" | jq -r '.usage.total_tokens // "-"')
    reasoning=$(printf '%s' "$body" | jq -r '.choices[0].message.reasoning_content // .choices[0].message.reasoning // ""')
    content=$(printf '%s' "$body" | jq -r '.choices[0].message.content // ""')

    printf '%s[OK]%s HTTP %s | Time: %ss | Finish: %s | Tokens: in=%s out=%s total=%s\n' \
        "$C_GREEN" "$C_RESET" "$http_code" "$elapsed" "$finish_reason" "$prompt_tok" "$comp_tok" "$total_tok"

    if [[ -n "$reasoning" ]]; then
        printf '\n%s[思考]%s\n' "$C_DIM" "$C_RESET"
        printf '%s%s%s\n' "$C_DIM" "$reasoning" "$C_RESET"
    fi

    if [[ -n "$content" ]]; then
        printf '\n%s[回复]%s\n' "$C_CYAN" "$C_RESET"
        printf '%s\n' "$content"
    fi

    if [[ -z "$reasoning" ]] && [[ -z "$content" ]]; then
        printf '\n'
        printf '%s' "$body" | jq .
    fi

    return 0
}

run_chat_request() {
    local label="$1"
    local title="$2"

    TOTAL_COUNT=$((TOTAL_COUNT + 1))
    print_banner "$label" "$title"

    local raw_response=""
    local curl_rc=0
    raw_response=$(curl -sS -w '\n__CURL_META__ %{http_code} %{time_total}' "$CHAT_URL" \
        -H "Content-Type: application/json" \
        --data-binary @-) || curl_rc=$?

    if [[ "$curl_rc" -ne 0 ]]; then
        FAIL_COUNT=$((FAIL_COUNT + 1))
        printf '%s[FAIL]%s curl 请求失败 (exit=%s)\n' "$C_RED" "$C_RESET" "$curl_rc"
        if [[ -n "$raw_response" ]]; then
            printf '%s\n' "$raw_response"
        fi
        printf '\n'
        return 0
    fi

    local meta_line body http_code elapsed
    meta_line="${raw_response##*$'\n'__CURL_META__ }"
    body="${raw_response%$'\n'__CURL_META__ *}"
    read -r http_code elapsed <<< "$meta_line"

    if format_response "$body" "${http_code:-000}" "${elapsed:-0}"; then
        PASS_COUNT=$((PASS_COUNT + 1))
    else
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
    printf '\n'
}

send_image_request() {
    local label="$1"
    local image_name="$2"
    local max_tokens="${3:-}"
    local image_path="${BASE_DIR}/${image_name}"

    base64 < "$image_path" | tr -d '\r\n' | jq -Rs \
        --arg model "$MODEL_NAME" \
        --arg prompt "$IMAGE_PROMPT" \
        --arg max_tokens "$max_tokens" \
        '{
          model: $model,
          temperature: 0,
          top_p: 0.95,
          messages: [
            {
              role: "user",
              content: [
                { type: "text", text: $prompt },
                { type: "image_url", image_url: { url: ("data:image/png;base64," + .) } }
              ]
            }
          ]
        } + (if $max_tokens != "" then { max_tokens: ($max_tokens | tonumber) } else {} end)' \
        | run_chat_request "$label" "图片理解: ${image_name}"
}

send_text_request() {
    local label="$1"
    local title="$2"
    local prompt="$3"
    local max_tokens="${4:-}"

    jq -n \
        --arg model "$MODEL_NAME" \
        --arg prompt "$prompt" \
        --arg max_tokens "$max_tokens" \
        '{
          model: $model,
          temperature: 0,
          top_p: 0.95,
          min_p: 0,
          messages: [
            {
              role: "user",
              content: $prompt
            }
          ]
        } + (if $max_tokens != "" then { max_tokens: ($max_tokens | tonumber) } else {} end)' \
        | run_chat_request "$label" "$title"
}

main() {
    for image_name in outdoor-courtyard.png indoor-kitchen.png; do
        if [[ ! -r "${BASE_DIR}/${image_name}" ]]; then
            echo "ERROR: missing or unreadable image ${BASE_DIR}/${image_name}" >&2
            exit 2
        fi
    done

    send_image_request "Test 1" "outdoor-courtyard.png" 500
    sleep 2
    send_image_request "Test 2" "indoor-kitchen.png"
    sleep 2
    send_text_request "Test 3" "纯文本请求 1 (身份问答)" "你好啊？你叫什么名字？"
    sleep 2
    send_text_request "Test 4" "纯文本请求 2 (JoJo 知识问答)" "解释一下JoJo的奇妙冒险里面败者食尘能力是什么。" 500

    printf '%s========================================================================%s\n' "$C_BLUE" "$C_RESET"
    if [[ "$FAIL_COUNT" -eq 0 ]]; then
        printf '%s测试汇总: %d/%d 成功%s\n' "$C_GREEN" "$PASS_COUNT" "$TOTAL_COUNT" "$C_RESET"
    else
        printf '%s测试汇总: %d/%d 成功, %d 失败%s\n' "$C_RED" "$PASS_COUNT" "$TOTAL_COUNT" "$FAIL_COUNT" "$C_RESET"
    fi
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi
