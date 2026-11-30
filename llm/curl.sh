#!/usr/bin/env bash

set -euo pipefail

IMAGE_PROMPT='请客观描述这张图片的内容，包括场景、主要主体、主体特征、动作以及主体之间的位置关系。不要编造图片中不可见的信息。'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${BASE_DIR:-${SCRIPT_DIR}/assets}"
VLLM_PORT="${VLLM_PORT:-6969}"
MODEL_NAME="${MODEL_NAME:-qwen3.5}"
CHAT_URL="http://127.0.0.1:${VLLM_PORT}/v1/chat/completions"

for image_name in outdoor-courtyard.png indoor-kitchen.png; do
    if [[ ! -r "${BASE_DIR}/${image_name}" ]]; then
        echo "ERROR: missing or unreadable image ${BASE_DIR}/${image_name}" >&2
        exit 2
    fi
done

send_image_request() {
    local label="$1"
    local image_name="$2"
    local image_path="${BASE_DIR}/${image_name}"

    echo "[$label] 正在发送图片 ${image_name} ..."
    base64 < "$image_path" | tr -d '\r\n' | jq -Rs \
        --arg model "$MODEL_NAME" \
        --arg prompt "$IMAGE_PROMPT" \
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
        }' | curl -sS "$CHAT_URL" \
        -H "Content-Type: application/json" \
        --data-binary @-
    printf '\n\n'
    sleep 2
}

send_image_request "Test 1" "outdoor-courtyard.png"
send_image_request "Test 2" "indoor-kitchen.png"

echo "[Test 3] 正在发送纯文本请求 1 (身份问答) ..."
jq -n \
    --arg model "$MODEL_NAME" \
    '{
      model: $model,
      temperature: 0,
      top_p: 0.95,
      min_p: 0,
      messages: [
        {
          role: "user",
          content: "你好啊？你叫什么名字？"
        }
      ]
    }' | curl -sS "$CHAT_URL" \
    -H "Content-Type: application/json" \
    --data-binary @-

printf '\n\n'
sleep 2

echo "[Test 4] 正在发送纯文本请求 2 (JoJo 知识问答) ..."
jq -n \
    --arg model "$MODEL_NAME" \
    '{
      model: $model,
      temperature: 0,
      max_tokens: 500,
      top_p: 0.95,
      min_p: 0,
      messages: [
        {
          role: "user",
          content: "解释一下JoJo的奇妙冒险里面败者食尘能力是什么。"
        }
      ]
    }' | curl -sS "$CHAT_URL" \
    -H "Content-Type: application/json" \
    --data-binary @-

printf '\n'
