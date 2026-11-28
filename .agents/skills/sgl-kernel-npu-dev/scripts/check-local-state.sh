#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=${1:-$(cd -- "$script_dir/../../../.." && pwd)}

printf '\n== Kernel worktrees ==\n'
git -C "$repo_root/sgl-kernel-npu/main" worktree list --porcelain
printf '\n== Kernel branches ==\n'
git -C "$repo_root/sgl-kernel-npu/main" branch -vv
printf '\n== Kernel remotes ==\n'
git -C "$repo_root/sgl-kernel-npu/main" remote -v
printf '\n== Registered SGLang worktrees ==\n'
git -C "$repo_root/sglang/main" worktree list --porcelain
