---
name: pr-review-comment
description: 以评审者视角起草、打包并提交 GitHub PR 检视评论（带自洽上下文的行内单行/多行评论，或仅用于架构级反馈的顶层评论）。适用于给 GitHub PR（尤其是上游 sgl-project/sglang 或 sgl-project/sgl-kernel-npu）撰写或提交 review comments。不适用于撰写 PR 描述（请用 pr）、本地分支审计（请用 code-review），或作为作者回复自己 PR 上已有的检视意见（请用 pr-review-reply）。
---

# PR 检视评论规范

撰写简洁、维护者风格的英文 PR review comments；将同一轮评审的全部行内评论打包成一次 GitHub PR Review 提交，并在发送前核对实时 diff。

## 工作流

### 1. 检查 PR 实时状态

1. 拉取最新的 `headRefOid`、完整 diff 及已有评审评论（`gh pr view <pr> --repo <owner>/<repo> --json headRefOid,comments,reviews` 和 `gh pr diff`）。
2. 直接根据 diff hunk 计算精确的右侧（`+` / 未修改行）行号；禁止仅凭读取源文件猜测行号。

### 2. 选择评论形式

- **默认使用行内单行/多行评论**：将代码级反馈锚定到目标 diff 行，通过一次批量的 `POST /repos/<owner>/<repo>/pulls/<pr>/reviews` 调用提交，并配一段简短的总结 `body`（`EVENT` 取 `COMMENT` 或 `REQUEST_CHANGES`）。禁止逐条单独发评论（避免刷屏通知）。
- **仅在顶层架构反馈时使用顶层 PR 评论**：只适用于横跨整体设计、无法自然锚定到具体代码块的意见。
- **小范围可直接替换的改动附带 ```` ```suggestion ```` 块**：当完整替换内容能干净落入所选行范围时添加（严格对齐缩进）。

### 3. 确保每条行内评论上下文自洽

每条行内评论都应**独立可读**，无需作者跳转源文件四处翻找上下文：

- **在选中行范围内带出紧邻上下文**：在 hunk 内选中足够多的连续行（例如在冗余兜底检查上方多选 1–2 行门控判断），让高亮片段本身就能讲清问题。
- **处理远距离代码、跨 hunk 代码或被 diff 截断的行（不要拉大选区）**：
  - 不要把几十行无关代码框进同一个 `start_line`–`line` 选区（既影响可读性，也会破坏一键 `suggestion` 可用性）。
  - 将选区锚定在 diff hunk 内的主触发点，再在评论正文中通过以下两种方式引入关联代码：
    - 独立成行的同仓 GitHub **Permalink**，带精确 commit SHA 与 `#L<start>-L<end>`（如 `https://github.com/<owner>/<repo>/blob/<commit_sha>/<path>#L64-L72`，GitHub 会自动渲染为内嵌代码卡片）；或
    - 引用略超出 diff hunk 的几行时，使用带显式行号的**简短代码摘录**（`# path/to/file.py (lines 64-72)`）。
- **文件级或重复出现的模式**：单文件内多处零散问题可用文件级评论（`subject_type: "file"`），或在最具代表性的位置写透一条行内评论并简短点出同类调用点（`and similarly in ...`），不要在每个文件重复贴同样的评论。

### 4. 语气、准确度与命名规范

- **简短直接的开场**：总结/顶层评论直接切入（如 `Thanks for the PR.` 或 `Thanks for the update — ...`）。跳过空泛夸奖，也不要复述作者已在 PR 描述中写明的契约细节。
- **零范围夸大**：所有计数、受影响路径以及冷路径/热路径判断都必须对照实时 diff 核实（例如写 `~23 calls`，不要把 init/weight-load 路径标成 `hot-path`）。
- **清晰可执行的请求**：优先使用礼貌直接的请求句式（`Could you ...?`），少用含糊试探（`What do you think about ...?`）。
- **自洽的代码示例**：除 ```` ```suggestion ```` 外的每段建议代码块，首行都要写明文件路径注释（例如 `# python/sglang/kernels/npu_ops.py`）。
- **昇腾芯片命名**：对外英文文本严格使用官方昇腾芯片名称（`Ascend 950`、`Ascend 910B`、`Ascend 910C`、`Ascend 310P`），详见[官方芯片命名](../../../docs/agents/upstream-conventions.md#对外文本的芯片命名)。

### 5. 发送前预览并获取明确确认

在调用任何 GitHub 写入 API 之前，向用户完整展示可直接在终端核对的预览（仅在用户明确确认后发送）：
- 目标 PR、`headRefOid`、review event（`COMMENT` / `REQUEST_CHANGES`）与总结 `body`；
- 每条行内评论的文件路径、行号范围与**锚定 diff 片段**（`start_line`–`line` 对应的带行号 diff 行）；
- 每条评论的完整正文；若正文包含独立成行的 GitHub Permalink（`.../blob/<sha>/<path>#L<start>-L<end>`），在整份预览顶部统一加一句说明（实际提交仍发送独立裸 Permalink 由 GitHub 自动渲染卡片），正文内将该 Permalink 渲染为短文本 Markdown 链接（`` [`<path>#L<start>-L<end>`](<permalink>) ``，避免终端折行截断链接），并紧跟下方就地展开对应 commit 下的带行号源码（≤ 15 行完整展示；超过 15 行保留关键行并以 `... (Lxxx-Lyyy omitted)` 省略无关行），不在每条链接下重复提示语。

### 6. 单次批量提交并验证

1. 将 JSON payload 写入仓内 gitignored 的 `tmp/` 目录（禁止写到系统 `/tmp`），用 `python3 -m json.tool` 校验格式后，通过 `gh api repos/<owner>/<repo>/pulls/<pr>/reviews --method POST --input tmp/<payload>.json` 一次提交。
2. 核对返回 JSON 的 `state`，并查看 `gh api repos/<owner>/<repo>/pulls/<pr>/reviews/<review_id>/comments`（检查 `diff_hunk`、`path`）确认每条评论落点准确、上下文可读。
3. 删除 `tmp/` 下的临时 payload 文件，然后向用户汇报 review 链接与摘要。

## GitHub API Payload 清单

- **Review payload 必填字段**：`commit_id`（已核验的 `headRefOid`）、`event`、`body`、`comments`。
- **单行行内评论**：设置 `path`、`line`、`side: "RIGHT"` —— **省略 `start_line` 和 `start_side`**。
- **多行行内评论**：设置 `start_line`、`line`（`start_line < line`）、`start_side: "RIGHT"`、`side: "RIGHT"`。
- **Diff hunk 边界规则**：`start_line` 和 `line` 都必须落在对应文件的 PR diff hunk 内；超出 hunk 的行会返回 `HTTP 422 (could not be resolved)`。不要把选区越界拉出 hunk，改为在 `body` 中引用代码片段或放 Permalink。
- **确认替代方案前禁止先删评论**：需要调整已发布评论的行号范围时，先确认 GitHub 接受新范围（或通过 `PATCH /repos/<owner>/<repo>/pulls/comments/<comment_id>` 原地修改），再决定是否删除旧评论。
