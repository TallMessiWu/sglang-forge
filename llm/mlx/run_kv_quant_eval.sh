#!/usr/bin/env bash
# Reproduce R3.5d 64K+ MLX KV quantization benchmarks on Apple Silicon.
# Default cwd: llm/ (e.g. bash ./mlx/run_kv_quant_eval.sh --model-path ...)
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"

worktree="${SGLANG_MLX_WORKTREE:-$repo_root/sglang/mlx_quantized_kv_pool}"
python_bin="${SGLANG_MLX_PYTHON:-$repo_root/tmp/venv-r34/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    python_bin="$(command -v python3)"
fi

tmp_dir="${SGLANG_MLX_TMPDIR:-$repo_root/tmp/pytest_tmp}"
mkdir -p "$tmp_dir"
export TMPDIR="$tmp_dir"

aot_py="$worktree/python/sglang/kernels/aot/python"
srt_py="$worktree/python"
if [[ -n "${PYTHONPATH:-}" ]]; then
    export PYTHONPATH="$aot_py:$srt_py:$PYTHONPATH"
else
    export PYTHONPATH="$aot_py:$srt_py"
fi

default_report="$repo_root/tmp/r35-impl/bench/r35d_m5_report.md"
has_report=0
report_target="$default_report"
prev=""
for arg in "$@"; do
    if [[ "$prev" == "--report" ]]; then
        report_target="$arg"
        has_report=1
        break
    fi
    case "$arg" in
        --report=*)
            report_target="${arg#--report=}"
            has_report=1
            break
            ;;
        --report)
            has_report=1
            ;;
    esac
    prev="$arg"
done

mkdir -p "$(dirname "$report_target")"

extra_args=()
if (( has_report == 0 )); then
    extra_args+=(--report "$default_report")
fi

exec "$python_bin" "$script_dir/bench_kv_quant_64k.py" "$@" "${extra_args[@]}"
