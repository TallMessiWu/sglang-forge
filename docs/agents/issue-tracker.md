# Issue tracker: GitHub

Issues and specs for this repo live as GitHub issues in `TallMessiWu/sglang-forge`. Use the `gh` CLI for all operations. Issue titles, bodies, and comments in `TallMessiWu/sglang-forge` default to **Chinese**, while PRs and issues in upstream `sgl-project/sglang` and `sgl-project/sgl-kernel-npu` remain in **English**.

## Conventions

- **Create an issue**: `gh issue create --title "..." --body "..."`. Use a heredoc for multi-line bodies.
- **Read an issue**: `gh issue view <number> --json number,title,body,labels,comments`.
- **List issues**: `gh issue list --state open --json number,title,body,labels,comments --jq '[.[] | {number, title, body, labels: [.labels[].name], comments: [.comments[].body]}]'` with appropriate `--label` and `--state` filters.
- **Make an issue a sub-issue of a parent**: `gh issue create --parent <parent> ...`, or `gh issue edit <parent> --add-sub-issue <child>` afterwards (`gh` 2.94+). Older `gh`: `gh api --method POST repos/<owner>/<repo>/issues/<parent>/sub_issues -F sub_issue_id=<child-db-id>` (database id, as in **Blocking** below). Without sub-issues, put `Part of #<parent>` at the top of the child body.
- **Blocking**: GitHub's **native issue dependencies**, the canonical, UI-visible representation. Add an edge with `gh issue create --blocked-by <n>,<n> ...` or `gh issue edit <child> --add-blocked-by <blocker>` (`gh` 2.94+). Older `gh`: `gh api --method POST repos/<owner>/<repo>/issues/<child>/dependencies/blocked_by -F issue_id=<blocker-db-id>`, where `<blocker-db-id>` is the blocker's numeric **database id** (`gh api repos/<owner>/<repo>/issues/<n> --jq .id`, _not_ the `#number` or `node_id`). Where dependencies aren't available, fall back to a `Blocked by: #<n>, #<n>` line at the top of the child body. A ticket is unblocked when every blocker is closed.
- **Count open blockers**: `gh api repos/<owner>/<repo>/issues/<n> --jq .issue_dependencies_summary.blocked_by` (open blockers only; 0 means startable). `gh issue view <n> --json blockedBy` also lists closed blockers, so filter it: `--jq '[.blockedBy.nodes[] | select(.state == "OPEN")] | length'`.
- **Comment on an issue**: `gh issue comment <number> --body "..."`
- **Apply / remove labels**: `gh issue edit <number> --add-label "..."` / `--remove-label "..."`
- **Close**: post the explanation with `gh issue comment <number> --body "..."`, then `gh issue close <number>`. On an already-closed issue, `gh issue close --comment` drops the comment and still exits 0.

Infer the repo from `git remote -v`; `gh` does this automatically when run inside a clone.

File issues only into `TallMessiWu/sglang-forge`. Never file local tracking issues into `mattpocock/skills` or upstream `sgl-project/sglang` / `sgl-project/sgl-kernel-npu` unless explicitly asked. Before the first `gh issue create` of a session, verify the target with `gh repo view --json nameWithOwner`.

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
  3. **父追踪 Issue（RFC `#9`–`#12` 或 `#2`）**：更新对应分项条目的状态括注（子 Issue、上游 PR 链接与关键结论）；仅在 PR 已合入时将 `[ ]` 改为 `[x]`。
  4. **演进总纲 `#13`**（凡属 RFC-01 ~ RFC-04 任务）：同步刷新 `> **近期进度（YYYY-MM-DD）**：` 的日期与摘要。
- **完成判据**：向用户汇报 PR 创建、状态变更或合入前，所有受影响层级的 Issue 正文均已落盘，并在回复中附上更新链接。

## Pull requests as a triage surface

**PRs as a request surface: no.** _(Set to `yes` if this repo treats external PRs as feature requests; `/triage` reads this flag.)_

When set to `yes`, PRs run through the same labels and states as issues, using the `gh pr` equivalents:

- **Read a PR**: `gh pr view <number>`, then `gh pr view <number> --comments` (off a TTY, `--comments` prints only the comments, not the body), and `gh pr diff <number>` for the diff.
- **List external PRs for triage**: `gh api --paginate 'repos/{owner}/{repo}/pulls?state=open' --jq '.[] | select(.author_association | IN("OWNER","MEMBER","COLLABORATOR") | not) | {number, title, author: .user.login, author_association, labels: [.labels[].name]}'`.
- **Comment / label / close**: `gh pr comment`, `gh pr edit --add-label`/`--remove-label`, `gh pr close`.

GitHub shares one number space across issues and PRs, so a bare `#42` may be either: resolve with `gh pr view 42` and fall back to `gh issue view 42`.

## When a skill says "publish to the issue tracker"

Create a GitHub issue in `TallMessiWu/sglang-forge`.

## When a skill says "fetch the relevant ticket"

Read it as in **Read an issue** above.

## Wayfinding operations

Used by `/wayfinder`. The **map** is a single issue with **child** issues as tickets.

- **Map**: a single issue labelled `wayfinder:map`, holding the Notes / Decisions-so-far / Fog body. `gh issue create --label wayfinder:map`.
- **Child ticket**: an issue linked to the map as a GitHub sub-issue (see **Make an issue a sub-issue of a parent**). Where sub-issues aren't enabled, add the child to a task list in the map body and put `Part of #<map>` at the top of the child body. Labels: `wayfinder:<type>` (`research`/`prototype`/`grilling`/`task`). Once claimed, the ticket is assigned to the driving dev.
- **Blocking**: see **Blocking** under Conventions.
- **Frontier query**: list the map's open children (`gh issue list --state open`, scoped to the map's sub-issues / task list), drop any with an open blocker (see **Count open blockers**, or an open issue in the `Blocked by` line) or an assignee; first in map order wins.
- **Claim**: `gh issue edit <n> --add-assignee @me`, the session's first write.
- **Resolve**: `gh issue comment <n> --body "<answer>"`, then `gh issue close <n>`, then append a context pointer (gist + link) to the map's Decisions-so-far.
