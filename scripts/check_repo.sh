#!/usr/bin/env bash
# Single repo verification entrypoint: run the exact same checks locally and in CI.
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python_bin="$repo_root/.venv/bin/python"
if [[ ! -x "$python_bin" ]]; then
    python_bin=$(command -v python3)
fi

commit_range=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --commit-range)
            commit_range=${2:?--commit-range requires a git revision range}
            shift 2
            ;;
        -h|--help)
            echo "用法: bash scripts/check_repo.sh [--commit-range <rev1..rev2>]"
            exit 0
            ;;
        *)
            echo "未知参数: $1" >&2
            exit 2
            ;;
    esac
done

echo "==> [1/3] Main-repo contract tests (tests/test_repo_contracts.py)"
"$python_bin" -m unittest "$repo_root/tests/test_repo_contracts.py" -v

echo "==> [2/3] Python syntax check (all tracked *.py)"
py_files=()
while IFS= read -r rel_path; do
    if [[ -f "$repo_root/$rel_path" ]]; then
        py_files+=("$repo_root/$rel_path")
    fi
done < <(git -C "$repo_root" ls-files '*.py')
if (( ${#py_files[@]} > 0 )); then
    "$python_bin" -m py_compile "${py_files[@]}"
fi

echo "==> [3/3] Script & launcher behavior tests (llm/tests)"
(cd "$repo_root/llm" && "$python_bin" -m unittest discover -s tests -p 'test_*.py' -v)

if [[ -n "$commit_range" ]]; then
    echo "==> [commit-msg] Validate main-repo commit subjects in $commit_range"
    bad=0
    while IFS=$'\t' read -r sha subject; do
        [[ -z "$sha" ]] && continue
        case "$subject" in
            "Merge "*|"Revert \""*|"fixup! "*|"squash! "*|"amend! "*) continue ;;
        esac
        if ! "$python_bin" "$repo_root/scripts/check_text_conventions.py" commit-msg --repo main "$subject" >/dev/null; then
            echo "Commit $sha violates main-repo commit convention: $subject" >&2
            "$python_bin" "$repo_root/scripts/check_text_conventions.py" commit-msg --repo main "$subject" || true
            bad=1
        fi
    done < <(git -C "$repo_root" log --no-merges --pretty=format:'%h%x09%s' "$commit_range")
    if (( bad != 0 )); then
        exit 1
    fi
fi

echo "ALL CHECKS PASSED"
