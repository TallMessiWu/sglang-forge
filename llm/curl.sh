#!/usr/bin/env bash

set -euo pipefail

IMAGE_PROMPT='请客观描述这张图片的内容，包括场景、主要主体、主体特征、动作以及主体之间的位置关系。不要编造图片中不可见的信息。'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${BASE_DIR:-${SCRIPT_DIR}/assets}"
VLLM_PORT="${VLLM_PORT:-6969}"
MODEL_NAME="${MODEL_NAME:-}"
MAX_TOKENS="${MAX_TOKENS:-}"
CHAT_URL="http://127.0.0.1:${VLLM_PORT}/v1/chat/completions"

if [[ -t 1 ]] && [[ -z "${NO_COLOR:-}" ]]; then
    USE_COLOR=1
    C_BOLD=$'\033[1m'
    C_DIM=$'\033[2m'
    C_RED=$'\033[31m'
    C_GREEN=$'\033[32m'
    C_CYAN=$'\033[36m'
    C_BLUE=$'\033[34m'
    C_RESET=$'\033[0m'
else
    USE_COLOR=0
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

read -r -d '' STREAM_FORMATTER_PY <<'PY' || true
import json
import os
import re
import shutil
import sys
import time
import unicodedata

use_color = os.environ.get("USE_COLOR") == "1"
is_tty = sys.stdout.isatty()

C_DIM = "\033[2m" if use_color else ""
C_RED = "\033[31m" if use_color else ""
C_GREEN = "\033[32m" if use_color else ""
C_CYAN = "\033[36m" if use_color else ""
C_RESET = "\033[0m" if use_color else ""


def extract_error_msg(obj):
    err = obj.get("error")
    if isinstance(err, dict):
        return f"{err.get('type') or 'Error'}: {err.get('message') or json.dumps(err, ensure_ascii=False)}"
    if err is not None:
        return str(err)
    return f"{obj.get('type') or 'Error'}: {obj.get('message') or json.dumps(obj, ensure_ascii=False)}"


def read_headers():
    while True:
        status_line = sys.stdin.buffer.readline()
        if not status_line:
            return None, {}
        line_str = status_line.decode("utf-8", errors="replace").strip()
        if not line_str:
            continue
        m = re.match(r"^HTTP/\S+\s+(\d{3})", line_str)
        code = int(m.group(1)) if m else 0
        headers = {}
        while True:
            hline = sys.stdin.buffer.readline()
            if not hline or hline in (b"\r\n", b"\n"):
                break
            hstr = hline.decode("utf-8", errors="replace").strip()
            if ":" in hstr:
                k, v = hstr.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        if 100 <= code < 200:
            continue
        return code, headers


def build_status_line(code, ttft, elapsed, finish_reason, usage):
    parts = [f"{C_GREEN}[OK]{C_RESET} HTTP {code}"]
    if ttft is not None:
        parts.append(f"TTFT: {ttft:.3f}s")
    parts.append(f"Time: {elapsed:.3f}s")
    if finish_reason:
        parts.append(f"Finish: {finish_reason}")
    if isinstance(usage, dict):
        p = usage.get("prompt_tokens", "-")
        c = usage.get("completion_tokens", "-")
        t = usage.get("total_tokens", "-")
        tok_str = f"Tokens: in={p} out={c} total={t}"
        if isinstance(c, int) and c > 0 and elapsed > 0:
            tok_str += f" ({c / elapsed:.1f} tok/s)"
        parts.append(tok_str)
    return " | ".join(parts)


def render_clean_sections(reasoning, content):
    out = []
    r_clean = reasoning.strip()
    c_clean = content.strip()
    if r_clean:
        out.append(f"{C_DIM}[思考]{C_RESET}\n{C_DIM}{r_clean}{C_RESET}")
    if c_clean:
        out.append(f"{C_CYAN}[回复]{C_RESET}\n{c_clean}")
    return "\n\n".join(out)


def main():
    start_t = time.monotonic()
    waiting_shown = False

    if is_tty:
        sys.stdout.write(f"{C_DIM}等待首 token...{C_RESET}")
        sys.stdout.flush()
        waiting_shown = True

    def clear_waiting():
        nonlocal waiting_shown
        if waiting_shown:
            sys.stdout.write("\r\033[2K")
            sys.stdout.flush()
            waiting_shown = False

    code, headers = read_headers()
    if code is None:
        clear_waiting()
        elapsed = time.monotonic() - start_t
        print(f"{C_RED}[FAIL]{C_RESET} 未收到服务端响应 (Time: {elapsed:.3f}s)")
        return 1

    content_type = headers.get("content-type", "").lower()
    is_sse = "text/event-stream" in content_type and code < 400

    if not is_sse:
        raw_body = sys.stdin.buffer.read().decode("utf-8", errors="replace").strip()
        clear_waiting()
        elapsed = time.monotonic() - start_t
        if not raw_body:
            print(f"{C_RED}[FAIL]{C_RESET} HTTP {code} | Time: {elapsed:.3f}s")
            print("<empty response>")
            return 1
        try:
            obj = json.loads(raw_body)
        except json.JSONDecodeError:
            print(f"{C_RED}[FAIL]{C_RESET} HTTP {code} | Time: {elapsed:.3f}s")
            print(raw_body)
            return 1

        if code >= 400 or obj.get("object") == "error" or obj.get("error") is not None:
            print(f"{C_RED}[FAIL]{C_RESET} HTTP {code} | Time: {elapsed:.3f}s")
            print(f"  {extract_error_msg(obj)}")
            return 1

        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices:
            print(f"{C_GREEN}[OK]{C_RESET} HTTP {code} | Time: {elapsed:.3f}s")
            print(json.dumps(obj, ensure_ascii=False, indent=2))
            return 0

        choice = choices[0]
        msg = choice.get("message") or {}
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        content = msg.get("content") or ""
        print(build_status_line(code, None, elapsed, choice.get("finish_reason") or "unknown", obj.get("usage")))
        sections = render_clean_sections(reasoning, content)
        if sections:
            print()
            print(sections)
        else:
            print()
            print(json.dumps(obj, ensure_ascii=False, indent=2))
        return 0

    term_size = shutil.get_terminal_size((120, 40))
    term_cols = max(20, term_size.columns)
    term_rows = max(10, term_size.lines)
    streamed_rows = 0
    cur_col = 0

    def write_tracked(text, prefix="", suffix=""):
        nonlocal streamed_rows, cur_col
        if not text:
            return
        sys.stdout.write(f"{prefix}{text}{suffix}")
        sys.stdout.flush()
        for ch in text:
            if ch == "\n":
                streamed_rows += 1
                cur_col = 0
            elif ch == "\r":
                cur_col = 0
            elif ch == "\t":
                step = 8 - (cur_col % 8)
                if cur_col + step > term_cols:
                    streamed_rows += 1
                    cur_col = 0
                else:
                    cur_col += step
            elif ord(ch) < 32:
                continue
            else:
                w = 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
                if cur_col + w > term_cols:
                    streamed_rows += 1
                    cur_col = w
                else:
                    cur_col += w

    reasoning_parts = []
    content_parts = []
    active_section = None
    first_token_t = None
    finish_reason = None
    usage = None
    stream_error = None
    any_streamed = False

    while True:
        raw_line = sys.stdin.buffer.readline()
        if not raw_line:
            break
        line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
        if not line.startswith("data:"):
            continue
        payload = line[5:].lstrip(" ")
        if payload == "[DONE]":
            break
        try:
            chunk = json.loads(payload)
        except json.JSONDecodeError:
            continue

        if chunk.get("object") == "error" or chunk.get("error") is not None:
            stream_error = chunk
            break

        if isinstance(chunk.get("usage"), dict):
            usage = chunk["usage"]

        choices = chunk.get("choices") or []
        if not choices:
            continue
        choice = choices[0]
        if choice.get("finish_reason"):
            finish_reason = choice["finish_reason"]

        delta = choice.get("delta") or {}
        delta_r = delta.get("reasoning_content")
        if delta_r is None:
            delta_r = delta.get("reasoning")
        delta_c = delta.get("content")

        if delta_r:
            if first_token_t is None:
                first_token_t = time.monotonic()
            clear_waiting()
            if active_section != "reasoning":
                if not reasoning_parts:
                    delta_r = delta_r.lstrip("\r\n")
                if delta_r:
                    prefix = "\n\n" if active_section is not None else ""
                    write_tracked(f"{prefix}[思考]\n", C_DIM, C_RESET)
                    active_section = "reasoning"
            if delta_r:
                reasoning_parts.append(delta_r)
                write_tracked(delta_r, C_DIM, C_RESET)
                any_streamed = True

        if delta_c:
            if first_token_t is None:
                first_token_t = time.monotonic()
            clear_waiting()
            if active_section != "content":
                if not content_parts:
                    delta_c = delta_c.lstrip("\r\n")
                if delta_c:
                    prefix = "\n\n" if active_section is not None else ""
                    write_tracked(f"{prefix}[回复]\n", C_CYAN, C_RESET)
                    active_section = "content"
            if delta_c:
                content_parts.append(delta_c)
                write_tracked(delta_c)
                any_streamed = True

    clear_waiting()
    elapsed = time.monotonic() - start_t
    ttft = (first_token_t - start_t) if first_token_t is not None else None

    if stream_error is not None:
        if any_streamed and cur_col != 0:
            sys.stdout.write("\n")
        print(f"{C_RED}[FAIL]{C_RESET} HTTP {code} | Time: {elapsed:.3f}s")
        print(f"  {extract_error_msg(stream_error)}")
        return 1

    reasoning_full = "".join(reasoning_parts)
    content_full = "".join(content_parts)
    status_line = build_status_line(code, ttft, elapsed, finish_reason or "unknown", usage)

    if is_tty and any_streamed and streamed_rows <= term_rows - 4:
        up = f"\033[{streamed_rows}A" if streamed_rows > 0 else ""
        sys.stdout.write(f"\r{up}\033[J")
        print(status_line)
        sections = render_clean_sections(reasoning_full, content_full)
        if sections:
            print()
            print(sections)
    else:
        if any_streamed and cur_col != 0:
            sys.stdout.write("\n")
        if any_streamed:
            print(f"{C_DIM}------------------------------------------------------------------------{C_RESET}")
        print(status_line)
        if not any_streamed:
            sections = render_clean_sections(reasoning_full, content_full)
            if sections:
                print()
                print(sections)

    return 0


sys.exit(main())
PY

print_banner() {
    local label="$1"
    local title="$2"
    printf '%s========================================================================%s\n' "$C_BLUE" "$C_RESET"
    printf '%s[%s]%s %s\n' "$C_BOLD" "$label" "$C_RESET" "$title"
    printf '%s------------------------------------------------------------------------%s\n' "$C_DIM" "$C_RESET"
}

run_chat_request() {
    local label="$1"
    local title="$2"

    TOTAL_COUNT=$((TOTAL_COUNT + 1))
    print_banner "$label" "$title"

    local rc=0
    curl -sSN -i -H "Expect:" "$CHAT_URL" \
        -H "Content-Type: application/json" \
        --data-binary @- \
        | USE_COLOR="$USE_COLOR" python3 -u -c "$STREAM_FORMATTER_PY" || rc=$?

    if [[ "$rc" -eq 0 ]]; then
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

    run_chat_request "$label" "图片理解: ${image_name}" < <(
        base64 < "$image_path" | tr -d '\r\n' | jq -Rs \
            --arg model "$MODEL_NAME" \
            --arg prompt "$IMAGE_PROMPT" \
            --arg max_tokens "$max_tokens" \
            '{
              model: $model,
              stream: true,
              stream_options: { include_usage: true },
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
            } + (if $max_tokens != "" then { max_tokens: ($max_tokens | tonumber) } else {} end)'
    )
}

send_text_request() {
    local label="$1"
    local title="$2"
    local prompt="$3"
    local max_tokens="${4:-}"

    run_chat_request "$label" "$title" < <(
        jq -n \
            --arg model "$MODEL_NAME" \
            --arg prompt "$prompt" \
            --arg max_tokens "$max_tokens" \
            '{
              model: $model,
              stream: true,
              stream_options: { include_usage: true },
              temperature: 0,
              top_p: 0.95,
              min_p: 0,
              messages: [
                {
                  role: "user",
                  content: $prompt
                }
              ]
            } + (if $max_tokens != "" then { max_tokens: ($max_tokens | tonumber) } else {} end)'
    )
}

main() {
    for image_name in outdoor-courtyard.png indoor-kitchen.png; do
        if [[ ! -r "${BASE_DIR}/${image_name}" ]]; then
            echo "ERROR: missing or unreadable image ${BASE_DIR}/${image_name}" >&2
            exit 2
        fi
    done

    send_image_request "Test 1" "outdoor-courtyard.png" "$MAX_TOKENS"
    sleep 2
    send_image_request "Test 2" "indoor-kitchen.png" "$MAX_TOKENS"
    sleep 2
    send_text_request "Test 3" "纯文本请求 1 (身份问答)" "你好啊？你叫什么名字？" "$MAX_TOKENS"
    sleep 2
    send_text_request "Test 4" "纯文本请求 2 (JoJo 知识问答)" "解释一下JoJo的奇妙冒险里面败者食尘能力是什么。" "$MAX_TOKENS"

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
