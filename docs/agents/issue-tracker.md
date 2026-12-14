# Issue 追踪器：GitHub

本仓的 Issue 与规格文档统一存放在 `TallMessiWu/sglang-forge` 的 GitHub Issues 中，所有操作均通过 `gh` CLI 完成。`TallMessiWu/sglang-forge` 中的 Issue 标题、正文与评论默认使用**中文**；上游 `sgl-project/sglang` 与 `sgl-project/sgl-kernel-npu` 的 PR 和 Issue 保持**英文**。

## 操作约定

- **创建 Issue**：`gh issue create --title "..." --body "..."`。多行正文使用 heredoc。
- **查看 Issue**：`gh issue view <number> --json number,title,body,labels,comments`。
- **列出 Issue**：`gh issue list --state open --json number,title,body,labels,comments --jq '[.[] | {number, title, body, labels: [.labels[].name], comments: [.comments[].body]}]'`，按需配合 `--label` 与 `--state` 过滤。
- **关联父子 Issue（Sub-issue）**：使用 `gh issue create --parent <parent> ...`，或在创建后执行 `gh issue edit <parent> --add-sub-issue <child>`（需 `gh` 2.94+）。旧版 `gh` 可调用 `gh api --method POST repos/<owner>/<repo>/issues/<parent>/sub_issues -F sub_issue_id=<child-db-id>`（数据库 ID，获取方式见下方**阻塞依赖**）。若未启用 sub-issues，则在子 Issue 正文顶部写入 `Part of #<parent>`。
- **阻塞依赖（Blocking）**：使用 GitHub **原生 Issue 依赖（native issue dependencies）**作为规范且在 UI 可见的表示方式。通过 `gh issue create --blocked-by <n>,<n> ...` 或 `gh issue edit <child> --add-blocked-by <blocker>` 添加依赖边（需 `gh` 2.94+）。旧版 `gh` 可调用 `gh api --method POST repos/<owner>/<repo>/issues/<child>/dependencies/blocked_by -F issue_id=<blocker-db-id>`，其中 `<blocker-db-id>` 为阻塞项的数值型 **database id**（通过 `gh api repos/<owner>/<repo>/issues/<n> --jq .id` 获取，_不是_ `#number` 或 `node_id`）。若原生依赖不可用，则退回到在子 Issue 正文顶部写入 `Blocked by: #<n>, #<n>` 行。当全部阻塞项关闭后，该工单即解除阻塞。
- **统计未关闭的阻塞项**：`gh api repos/<owner>/<repo>/issues/<n> --jq .issue_dependencies_summary.blocked_by`（仅统计 open 状态的阻塞项；为 `0` 表示可立即开工）。`gh issue view <n> --json blockedBy` 也会包含已关闭的阻塞项，因此需配合过滤：`--jq '[.blockedBy.nodes[] | select(.state == "OPEN")] | length'`。
- **评论 Issue**：`gh issue comment <number> --body "..."`。
- **增删标签**：`gh issue edit <number> --add-label "..."` / `--remove-label "..."`。
- **关闭 Issue**：先通过 `gh issue comment <number> --body "..."` 发布说明，再执行 `gh issue close <number>`。对已关闭的 Issue 执行 `gh issue close --comment` 会静默丢弃评论且仍返回退出码 0，因此不要依赖该写法。

目标仓库由 `git remote -v` 推断；在本地 clone 目录内执行时 `gh` 会自动识别。

仅向 `TallMessiWu/sglang-forge` 提交 Issue。除非明确要求，切勿向 `mattpocock/skills` 或上游 `sgl-project/sglang` / `sgl-project/sgl-kernel-npu` 创建本地追踪 Issue。每次会话首次执行 `gh issue create` 前，先运行 `gh repo view --json nameWithOwner` 核对目标仓库。

## 跨仓 PR / Issue 三级同步

本仓采用“**代码/PR 在上游（`sgl-project/sglang`、`sgl-project/sgl-kernel-npu`），进度追踪在本仓 GitHub Issues**”的模式；GitHub 不会跨仓自动关单或勾选任务列表，须由 agent 在关键节点主动同步。

- **触发时机**：在上游创建 Draft PR、PR 转 Ready for Review、PR 合入或关闭，以及完成阶段性真机基准/验收结论时立即执行，无需等待用户提醒。
- **操作原则**：先通过 `gh issue view <number> --json body --jq .body` 读取原文，只改对应条目及状态区，保留其余内容，再用 `gh issue edit <number> --body-file ...` 写回。
- **三级同步动作**：
  1. **子 Issue（如 `#16`–`#23`）**：更新正文 `Acceptance criteria` 勾选框与 `## Status`（上游 PR 链接、分支/最新 SHA、实测摘要），必要时补一条简短评论；上游 PR 合入后先 `gh issue comment` 再 `gh issue close`。
  2. **Triage 标签联动**（按 [triage-labels.md](triage-labels.md)）：
     - 开发与本地验证完成、已提交 PR 等待上游评审 / 人工触发 CI / 决策（如 Draft 转 Ready）→ 移除 `可交付agent`，添加 `需人工处理`；
     - 上游评审给出明确可由 agent 直接执行的修改任务 → 视需要切回 `可交付agent`；
     - 上游 PR 已合入关闭子 Issue 前 → 移除进行中 triage 标签（`待梳理` / `待补信息` / `可交付agent` / `需人工处理`），保留类别标签（`bug` / `enhancement`）；
     - 归属不确定时保留原标签并在汇报中提示。
  3. **父追踪 Issue（RFC `#9`–`#12` 或 `#2`）**：更新对应分项条目的状态括注（子 Issue、上游 PR 链接与关键结论）；仅在 PR 已合入时将 `[ ]` 改为 `[x]`。其中 `#2` 仅跟踪 Ascend MXFP 重构（G1–G6）相关 PR。
  4. **演进总纲 `#13`**（凡属 RFC-01 ~ RFC-04 任务）：同步刷新 `> **近期进度（YYYY-MM-DD）**：` 的日期与摘要。
  5. **上游 PR 全景看板 `#41`**：凡在上游创建 Draft PR、PR 转 Ready、PR 合入/关闭/超时待重开时，同步更新 `#41` 对应设备 section（`公共` / `Ascend NPU` / `Apple Silicon` / `NVIDIA`），涵盖独立 PR（如 `#4`、`#8`、`#15`）；各设备节内按 PR 创建日期从最早到最近升序排列，并显式标注 `🟢 可并行推进` / `🔒 阻塞于` 与解锁关系。
- **完成判据**：向用户汇报 PR 创建、状态变更或合入前，所有受影响层级的 Issue 正文均已落盘，并在回复中附上更新链接。

## PR 分诊入口（Pull requests as a triage surface）

**PRs as a request surface: no.** _（若本仓将外部 PR 视作需求入口则改为 `yes`；`/triage` 会读取此标记。）_

当设置为 `yes` 时，PR 沿用与 Issue 相同的标签与状态，操作换用对应的 `gh pr` 命令：

- **查看 PR**：先 `gh pr view <number>`，再 `gh pr view <number> --comments`（非 TTY 环境下 `--comments` 仅输出评论而不含正文），查看改动用 `gh pr diff <number>`。
- **列出待分诊的外部 PR**：`gh api --paginate 'repos/{owner}/{repo}/pulls?state=open' --jq '.[] | select(.author_association | IN("OWNER","MEMBER","COLLABORATOR") | not) | {number, title, author: .user.login, author_association, labels: [.labels[].name]}'`。
- **评论 / 标签 / 关闭**：`gh pr comment`、`gh pr edit --add-label`/`--remove-label`、`gh pr close`。

GitHub 的 Issue 与 PR 共享同一编号空间，单独出现的 `#42` 可能是其中任意一种：先用 `gh pr view 42` 解析，失败再回退到 `gh issue view 42`。

## 当 Skill 要求 "publish to the issue tracker" 时

在 `TallMessiWu/sglang-forge` 中创建 GitHub Issue。

## 当 Skill 要求 "fetch the relevant ticket" 时

按上方**查看 Issue** 约定读取。

## Wayfinding 操作（Wayfinding operations）

供 `/wayfinder` 使用。**map** 是单个主 Issue，各个工单是其**子 Issue（child issues）**。

- **Map**：带 `wayfinder:map` 标签的单个 Issue，正文维护 `Notes` / `Decisions-so-far` / `Fog` 分节。命令：`gh issue create --label wayfinder:map`。
- **Child ticket**：作为 GitHub sub-issue 关联到 map（见上方**关联父子 Issue**）。若未启用 sub-issues，则将该子工单加入 map 正文的任务列表，并在子工单正文顶部写入 `Part of #<map>`。标签使用 `wayfinder:<type>`（`research`/`prototype`/`grilling`/`task`）。工单认领后指派给负责推进的开发者。
- **Blocking**：见上方操作约定中的**阻塞依赖（Blocking）**。
- **Frontier query**：列出 map 下所有 open 状态的 child ticket（`gh issue list --state open`，范围限定在 map 的 sub-issues / 任务列表内），剔除存在未关闭阻塞项（见**统计未关闭的阻塞项**，或 `Blocked by` 行中仍有 open Issue）以及已有 assignee 的工单；按 map 中的先后顺序取第一条。
- **Claim**：`gh issue edit <n> --add-assignee @me`，作为会话的首次写入操作。
- **Resolve**：先 `gh issue comment <n> --body "<answer>"`，再 `gh issue close <n>`，随后向 map 正文的 `Decisions-so-far` 追加上下文指针（gist + 链接）。
