---
name: gitmoji-commit
description: Review task-scoped changes in the main repo (Chinese commit messages), sglang/<worktree>/, or sgl-kernel-npu/<worktree>/ (English commit messages), create a Gitmoji commit using official text codes, and publish with a normal push when authorized. Does not cover GitHub PR titles.
---

# Gitmoji commits

## Select the changes

1. Check the target checkout, branch, remote, and [repository publication rules](../../../AGENTS.md#提交与发布). Inspect `git status --short`, `git diff`, and `git diff --cached` to identify the task's changes and any existing staged work.
2. If the index is empty, stage the authorized paths with `git add -- <paths>`. Use `git add -p` when a file also contains unrelated unstaged changes. Read the staged diff before committing.
3. If unrelated work is already staged, leave it in place. When the task owns the entire selected files, stage any new files by exact path so Git knows about them, then review `git diff HEAD -- <paths>` and commit with `git commit --only -m "…" -- <paths>`. This records the working-tree versions of those paths and preserves other paths in the index. If a path includes unrelated staged hunks, clarify the intended split before touching those hunks.

## Write and publish the commit

Use `:gitmoji_code: type(scope): subject`, choosing the commit language by repository:

- **Main repo (`sglang-forge`)**: Write the subject and optional body in **Chinese** (concise imperative/action summary). Example: `:memo: docs(repo): 切换主仓默认中文 README 与语言规范`.
- **Upstream repos (`sglang/<worktree>/` and `sgl-kernel-npu/<worktree>/`)**: Write the subject in **English**, start it with an imperative verb, and limit the subject to 50 characters. Add an English body only when the reasoning needs one. Example: `:bug: fix(loader): preserve scale offsets across ranks`.

- **Always** write a Gitmoji text code (for example `:bug:`). **Never** output raw Unicode emoji characters, and **never** invent codes outside the tables.
- For upstream repos (`sglang/` and `sgl-kernel-npu/`), check commit messages and new user-facing text against [official Ascend chip naming](../../../docs/agents/upstream-conventions.md#对外文本的芯片命名) (e.g., `Ascend 950` / `950`, not `A5`).

After an authorized commit, push normally to the intended remote branch unless the user asked for a local-only commit. Report the branch and the push result. Follow repository rules for any extra version checks. If the push is rejected, inspect the reason. Rewriting published history, including with `--force-with-lease`, requires explicit confirmation.

## Common Gitmoji Codes

| Code | Description |
| :--- | :--- |
| `:sparkles:` | Introduce new features. |
| `:bug:` | Fix a bug. |
| `:recycle:` | Refactor code. |
| `:zap:` | Improve performance. |
| `:memo:` | Add or update documentation. |
| `:white_check_mark:` | Add, update, or pass tests. |
| `:wrench:` | Add or update configuration files. |
| `:hammer:` | Add or update development scripts. |
| `:fire:` | Remove code or files. |
| `:truck:` | Move or rename resources (e.g.: files, paths, routes). |
| `:twisted_rightwards_arrows:` | Merge branches. |
| `:rewind:` | Revert changes. |
| `:construction:` | Work in progress. |
| `:package:` | Add or update compiled files or packages. |
| `:robot:` | (Custom extension) Agent/automation related changes. |

If the change does not match any code in the common table above, read [references/gitmoji-table.md](references/gitmoji-table.md) and select the matching official code instead of guessing or inventing one.
