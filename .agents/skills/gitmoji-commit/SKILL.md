---
name: gitmoji-commit
description: 审查主仓（中文 commit 信息）、sglang/<worktree>/ 或 sgl-kernel-npu/<worktree>/（英文 commit 信息）中本次任务范围内的改动，使用官方 Gitmoji 文本 code 创建提交，并在获得授权后执行普通推送。不适用于 GitHub PR 标题。
---

# Gitmoji 提交规范

## 选择要提交的改动

1. 检查目标 checkout、分支、remote 以及[仓库发布规则](../../../AGENTS.md#提交与发布)。运行 `git status --short`、`git diff` 与 `git diff --cached`，识别本次任务的改动及暂存区已有内容。
2. 若暂存区为空，使用 `git add -- <paths>` 暂存授权路径；当同一文件混有不相关的未暂存改动时，改用 `git add -p`。提交前须通读已暂存的 diff。
3. 若暂存区已有不相关的改动，保留不动。当本次任务独占所选文件的全部内容时，先按精确路径暂存新增文件让 Git 跟踪，复核 `git diff HEAD -- <paths>`，再使用 `git commit --only -m "…" -- <paths>` 提交——这会提交这些路径的工作区版本，同时保留暂存区中的其他路径。若某文件内部混有不相关的已暂存 hunk，动这些 hunk 前须先确认拆分意图。

## 编写并发布提交

统一采用 `:gitmoji_code: type(scope): subject` 格式，并按仓库选择提交语言：

- **主仓（`sglang-forge`）**：subject 与可选 body 使用**中文**（简明祈使/动作摘要）。示例：`:memo: docs(repo): 切换主仓默认中文 README 与语言规范`。
- **上游仓库（`sglang/<worktree>/` 与 `sgl-kernel-npu/<worktree>/`）**：subject 使用**英文**，以祈使动词开头，长度不超过 50 字符；仅在需要阐明原因时补充英文 body。示例：`:bug: fix(loader): preserve scale offsets across ranks`。

- **始终**使用 Gitmoji 文本 code（例如 `:bug:`）。**严禁**输出原始 Unicode emoji 字符，也**严禁**杜撰表外 code。
- 面向**上游仓库（`sglang/` 与 `sgl-kernel-npu/`）**提交前，按[官方昇腾芯片命名](../../../docs/agents/upstream-conventions.md#对外文本的芯片命名)核对 commit 信息与新增对外文本（例如写 `Ascend 950` / `950`，而非 `A5`）。

完成授权提交后，除非用户明确要求仅本地提交，否则直接向目标远端分支执行普通 push，并汇报目标分支与推送结果。按仓库规则执行其他额外版本检查。若 push 被拒绝，先排查原因；任何改写已发布历史的操作（包括 `--force-with-lease`）都必须先获得明确确认。

## 常用 Gitmoji Code

| Code | 说明 |
| :--- | :--- |
| `:sparkles:` | 引入新功能。 |
| `:bug:` | 修复 bug。 |
| `:recycle:` | 重构代码。 |
| `:zap:` | 提升性能。 |
| `:memo:` | 新增或更新文档。 |
| `:white_check_mark:` | 新增、更新或通过测试。 |
| `:wrench:` | 新增或更新配置文件。 |
| `:hammer:` | 新增或更新开发脚本。 |
| `:fire:` | 移除代码或文件。 |
| `:truck:` | 移动或重命名资源（如文件、路径、路由）。 |
| `:twisted_rightwards_arrows:` | 合并分支。 |
| `:rewind:` | 回滚改动。 |
| `:construction:` | 进行中的工作（WIP）。 |
| `:package:` | 新增或更新编译产物或依赖包。 |
| `:robot:` | （本仓自定义扩展）Agent 或自动化相关改动。 |

若当前改动不匹配上方常用表中的任何条目，请查阅 [references/gitmoji-table.md](references/gitmoji-table.md) 选用对应的官方 code，切勿凭空猜测或杜撰。
