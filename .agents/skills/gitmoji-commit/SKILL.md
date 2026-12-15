---
name: gitmoji-commit
description: 审查主仓（中文 commit 信息）、sglang/<worktree>/ 或 sgl-kernel-npu/<worktree>/（英文 commit 信息）中本次任务范围内的改动，使用官方 Gitmoji 文本 code 创建提交，并在获得授权后执行普通推送。不适用于 GitHub PR 标题。
---

# Gitmoji 提交规范

## 选择要提交的改动

1. 检查目标 checkout、分支、remote 与[发布规则](../../../AGENTS.md#提交与发布)，运行 `git status --short`、`git diff`、`git diff --cached` 区分本次改动与暂存区已有内容。
2. 暂存区为空时用 `git add -- <paths>`（同文件混有无关改动时用 `git add -p`），提交前通读暂存 diff。
3. 暂存区已有无关改动时保留不动：先按精确路径暂存新增文件，复核 `git diff HEAD -- <paths>`，再用 `git commit --only -m "…" -- <paths>` 仅提交目标路径；若同文件内混有无关已暂存 hunk，动前先确认拆分意图。

## 校验、编写并发布提交

提交前用强检脚本校验 subject（自动检查 `:gitmoji_code: type(scope): subject` 格式、官方 code、禁原始 Unicode emoji；`--repo upstream` 同步强检英文、≤50 字符与 Ascend 正式芯片名）：

```bash
./.venv/bin/python scripts/check_text_conventions.py commit-msg --repo <main|upstream> "<subject>"
```

- **主仓（`sglang-forge`）**：中文简明祈使摘要，例：`:memo: docs(repo): 切换主仓默认中文 README 与语言规范`。
- **上游仓（`sglang/<worktree>/`、`sgl-kernel-npu/<worktree>/`）**：英文祈使动词开头，必要时补英文 body，例：`:bug: fix(loader): preserve scale offsets across ranks`。
- 完成授权提交后，除非用户要求仅本地提交，直接向目标远端分支普通 push 并汇报分支与结果；任何历史改写（含 `--force-with-lease`）须先获明确确认。

## 常用 Gitmoji Code

| Code | 说明 |
| :--- | :--- |
| `:sparkles:` | 新功能 |
| `:bug:` | 修 bug |
| `:recycle:` | 重构 |
| `:zap:` | 性能优化 |
| `:memo:` | 文档 |
| `:white_check_mark:` | 测试 |
| `:wrench:` | 配置文件 |
| `:hammer:` | 开发脚本 |
| `:fire:` | 移除代码/文件 |
| `:truck:` | 移动/重命名资源 |
| `:twisted_rightwards_arrows:` | 合并分支 |
| `:rewind:` | 回滚 |
| `:construction:` | WIP |
| `:package:` | 编译产物/依赖包 |
| `:robot:` | （本仓扩展）Agent/自动化 |

表外改动查 [references/gitmoji-table.md](references/gitmoji-table.md)。
