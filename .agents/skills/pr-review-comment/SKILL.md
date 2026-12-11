---
name: pr-review-comment
description: 以评审者视角起草、打包并提交 GitHub PR 检视评论（精炼直入主题的行内单行/多行评论，或仅用于架构级反馈的顶层评论）。适用于给 GitHub PR（尤其是上游 sgl-project/sglang 或 sgl-project/sgl-kernel-npu）撰写或提交 review comments。不适用于撰写 PR 描述（请用 pr）、本地分支审计（请用 code-review），或作为作者回复自己 PR 上已有的检视意见（请用 pr-review-reply）。
---

# PR 检视评论规范

撰写极简、维护者风格的英文 PR review comments（与 `pr-review-reply` 保持同一精炼风格）；将同一轮评审的全部行内评论打包成一次 GitHub PR Review 提交，并在发送前核对实时 diff。

## 工作流

### 1. 检查 PR 实时状态

1. 拉取最新的 PR 标题与正文、`headRefOid`、完整 diff 及已有评审评论（`gh pr view <pr> --repo <owner>/<repo> --json title,body,headRefOid,comments,reviews` 和 `gh pr diff`）。
2. 需要查阅 PR 完整源码或跨文件引用时，优先在主 clone 执行只读拉取 `git -C <main-clone> fetch upstream pull/<pr>/head --no-tags`，再用 `git show FETCH_HEAD:<path>` / `git grep ... FETCH_HEAD` 检索（比 `gh api .../contents/` 更稳且不改动任何本地分支与工作区）。
3. 直接根据 diff hunk 计算精确的右侧（`+` / 未修改行）行号。

### 2. 选择评论形式

- **默认单次批量行内评论**：将代码级反馈锚定到目标 diff 行，通过一次 `POST /repos/<owner>/<repo>/pulls/<pr>/reviews` 提交（`EVENT` 取 `COMMENT` 或 `REQUEST_CHANGES`）。
- **按规模决定是否写 Summary `body`**：
  - 仅 1–2 条常规 `COMMENT` 行内建议时，留空 `body: ""`，避免重复行内内容；
  - `REQUEST_CHANGES`、评论 ≥ 3 条、或有跨文件整体定性结论时，才配 1–2 句极简 Summary（如 `Thanks for the PR. ...`）。
- **优先用 ```` ```suggestion ```` 展示锚定行的改后形态**：只要建议修改的是当前锚定行本身，默认直接附带对齐缩进的 ```` ```suggestion ```` 块；正文只陈述目标形态，把配套的基类/子类签名调整留给作者自行处理（仅在存在非显而易见的隐蔽陷阱时才点出）。仅在展示**非当前锚定文件**的代码示例时使用普通代码块，并在首行注明文件路径（`# path/to/file.py`）。
- **顶层 PR 评论仅用于跨文件架构反馈**：只适用于无法自然锚定到具体代码块的整体设计建议。

### 3. 按场景控制篇幅与上下文

- **显性改法 / 对齐已有模式 / 补测与验证请求**：直接 1 句提诉求 + ```` ```suggestion ````，每句只做一件事，保持单句紧凑。点到即止，省去复述 diff 现状、展开同文件已导入 helper 的细节、括号嵌套实现指导或防御性守卫后的 `in case ...` 长从句；相邻小诉求合并成一句。
  - 示例（复用已有 helper + 防御性守卫）：
    > Could you use the `npu_format_cast` helper already imported at the top of this file instead of calling `torch.ops.npu.npu_format_cast` directly?
    >
    > Also, consider adding a guard for `weight.numel() > 0`.
  - 示例（对齐模式 + 合并补测/验证诉求）：
    > Could we mirror `process_weights_after_loading` by dispatching per prefix to both `w13_kernel` and `w2_kernel`?
    >
    > Also, could you add a CPU unit test covering this and verify it with NPU Graph enabled?
- **隐蔽 bug / 跨文件非显而易见的故障链**：用 1–2 句点出触发条件与具体后果，并引入关键远距离代码：
  - 独立成行的同仓 GitHub **Permalink**，带精确 commit SHA 与 `#L<start>-L<end>`（如 `https://github.com/<owner>/<repo>/blob/<commit_sha>/<path>#L64-L72`，GitHub 自动渲染为内嵌代码卡片）；或
  - 略超出 diff hunk 的几行时，使用带显式行号的简短代码摘录（`# path/to/file.py (lines 64-72)`）。
  - 本文件已导入的常规 helper 直接点名即可，仅对非显而易见的远距离模式或调用链附 Permalink。
- **紧凑选区与同类问题去重**：在 hunk 内只框选紧邻主触发点（可多带 1–2 行门控上下文，保持 ```` ```suggestion ```` 可直接应用）；同类模式只在其余位置容易漏改时才简短点出（`and similarly in ...`），单文件多处零散问题可用文件级评论（`subject_type: "file"`）。

### 4. 语气、用词与命名规范

- **极简平实、直入主题**：用直白具体的工程英语陈述可观察事实（如 `probes expert IDs that do not exist in the checkpoint`），不用隐喻或学术腔词汇（如 `phantom`、`vacuously`）；跳过不言自明的推论，也不在正文复述 ```` ```suggestion ```` 里已体现的细节（如 fallback 写法）。明确改法用 `Could you ...?` / `Could we ...?`，续接第二条请求用 `Also, could you ...?` / `Also, consider adding ...` 错开句首，省去客套夸奖和复述 PR 描述。
- **零范围夸大**：所有计数、受影响路径与冷/热路径判断均对照实时 diff 核实（例如写 `~23 calls`，不把 init/weight-load 路径标成 `hot-path`）。
- **昇腾芯片命名**：对外英文文本严格使用官方昇腾芯片名称（`Ascend 950`、`Ascend 910B`、`Ascend 910C`、`Ascend 310P`），详见[官方芯片命名](../../../docs/agents/upstream-conventions.md#对外文本的芯片命名)。

### 5. 介绍 PR 概览并预览确认

在调用任何 GitHub 写入 API 之前，先向用户交代 PR 背景，再展示可直接在终端核对的完整预览（仅在用户明确确认后发送）：
- **PR 概览（仅本地面向用户，不写入 GitHub）**：在给出具体修改建议前，先用简明中文介绍该 PR 要解决的问题、核心改动思路与主要涉及的文件/模块，并概括本次评审发现的问题主线，让用户先看懂 PR 再审阅评论；若同一对话中已介绍过该 PR 且 `headRefOid` 未变，后续微调草稿时跳过重复介绍。
- **Review 元信息**：目标 PR（编号与标题）、`headRefOid`、review event（`COMMENT` / `REQUEST_CHANGES`）与总结 `body`（为空时标明为空）；
- **每条行内评论**：文件路径、行号范围与**锚定 diff 片段**（`start_line`–`line` 对应的带行号 diff 行）；
- **每条评论正文**：完整英文正文；若正文包含独立成行的 GitHub Permalink（`.../blob/<sha>/<path>#L<start>-L<end>`），在整份预览顶部统一加一句说明（实际提交仍发送独立裸 Permalink 由 GitHub 自动渲染卡片），正文内将该 Permalink 渲染为短文本 Markdown 链接（`` [`<path>#L<start>-L<end>`](<permalink>) ``，避免终端折行截断链接），并紧跟下方就地展开对应 commit 下的带行号源码（≤ 15 行完整展示；超过 15 行保留关键行并以 `... (Lxxx-Lyyy omitted)` 省略无关行），不在每条链接下重复提示语。

### 6. 单次批量提交并验证

1. 将 JSON payload 写入仓内 gitignored 的 `tmp/` 目录，用 `python3 -m json.tool` 校验格式后，通过 `gh api repos/<owner>/<repo>/pulls/<pr>/reviews --method POST --input tmp/<payload>.json` 一次提交。
2. 核对返回 JSON 的 `state`，并查看 `gh api repos/<owner>/<repo>/pulls/<pr>/comments`（检查 `path`、`start_line`、`line`、`diff_hunk`）确认每条评论落点准确、上下文可读。
3. 删除 `tmp/` 下的临时 payload 文件，向用户汇报 review 链接与摘要。

## GitHub API Payload 清单

- **Review payload 必填字段**：`commit_id`（已核验的 `headRefOid`）、`event`、`body`（无总结时传 `""`）、`comments`。
- **单行行内评论**：设置 `path`、`line`、`side: "RIGHT"`，省略 `start_line` 和 `start_side`。
- **多行行内评论**：设置 `start_line`、`line`（`start_line < line`）、`start_side: "RIGHT"`、`side: "RIGHT"`。
- **Diff hunk 边界规则**：`start_line` 和 `line` 均须落在对应文件的 PR diff hunk 内（越界会返回 `HTTP 422 (could not be resolved)`）；引用 hunk 外代码改用正文摘录或 Permalink。
- **修改已发布评论**：先确认 GitHub 接受新行号范围（或通过 `PATCH /repos/<owner>/<repo>/pulls/comments/<comment_id>` 原地修改），再决定是否删除旧评论。
