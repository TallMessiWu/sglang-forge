---
name: pr-review-comment
description: 以评审者视角起草、打包并提交 GitHub PR 检视评论（精炼直入主题的行内单行/多行评论，或仅用于架构级反馈的顶层评论）。适用于给 GitHub PR（尤其是上游 sgl-project/sglang 或 sgl-project/sgl-kernel-npu）撰写或提交 review comments。不适用于撰写 PR 描述（请用 pr）、本地分支审计（请用 code-review），或作为作者回复自己 PR 上已有的检视意见（请用 pr-review-reply）。
---

# PR 检视评论规范

撰写极简、维护者风格的英文 PR review comments（与 `pr-review-reply` 保持同一精炼风格）；将同一轮评审的全部行内评论打包成一次 GitHub PR Review 提交，并在发送前核对实时 diff。

## 工作流

### 1. 检查 PR 实时状态与核验

1. 运行 `python3 .agents/skills/pr-review-comment/scripts/pr_context.py <owner>/<repo> <pr>`，一次性落盘实时元数据与 `headRefOid`（`summary.md`）、含 `resolved`/`outdated`/回复链的 GraphQL review threads（`threads.md`）以及带精确右侧行号的 diff（`pr.numbered.diff`）到 `tmp/pr<pr>/`。
2. 需要查阅 PR 完整源码或跨文件引用时，优先在主 clone 执行只读拉取 `git -C <main-clone> fetch upstream pull/<pr>/head --no-tags`，随后一律按步骤 1 拿到的固定 `<headRefOid>` 检索（`git show <headRefOid>:<path>` / `git grep ... <headRefOid>`），避开共享 `.git/FETCH_HEAD` 在多 worktree 并发 fetch 下的竞态。
3. 直接读取 `pr.numbered.diff` 中的右侧行号确定 `start_line` / `line`。
4. **先证伪再起草运行时结论**：凡涉及运行时崩溃、缓存过期或上下文状态（如 `inference_mode` / `no_grad` / graph capture / 默认开关）的问题，先追完真实入口调用链与默认配置/环境变量以区分「默认主路径必现」与「防御性边界」；涉及 Python/PyTorch 语义时，直接用本机 `./.venv/bin/python` 跑最小复现验证失败与修复，并优先对比消费/写入侧能否 1 行原地修复而非重写分配侧。

### 2. 选择评论形式

- **默认单次批量行内评论**：将代码级反馈锚定到目标 diff 行，通过一次 `POST /repos/<owner>/<repo>/pulls/<pr>/reviews` 提交（`EVENT` 取 `COMMENT` 或 `REQUEST_CHANGES`）。
- **只提净新增意见**：对照步骤 1 拉取的已有 `comments` 与 `reviews`，跳过其他评审者已提出且无新增信息的点，仅就尚未覆盖的问题发评论。
- **按规模决定是否写 Summary `body`**：
  - 仅 1–2 条常规 `COMMENT` 行内建议时，留空 `body: ""`；
  - `REQUEST_CHANGES`、评论 ≥ 3 条、或有跨文件整体定性结论时，配 **1 句极简路标**（如 `Thx for the updates. Just a couple more places to fix.`），具体问题留给行内评论。
- **优先用 ```` ```suggestion ```` 展示锚定行的改后形态**：只要建议修改的是当前锚定行本身，默认直接附带对齐缩进的 ```` ```suggestion ```` 块；正文只陈述目标形态，把配套的基类/子类签名调整留给作者自行处理（仅在存在非显而易见的隐蔽陷阱时才点出）。仅在展示**非当前锚定文件**的代码示例时使用普通代码块，并在首行注明文件路径（`# path/to/file.py`）。
- **顶层 PR 评论仅用于跨文件架构反馈**：只适用于无法自然锚定到具体代码块的整体设计建议。

### 3. 按场景控制篇幅与上下文

- **Permalink 自带证据时一句话点题**：当独立 Permalink 已直接呈现相关实现或关键行时，正文只写 **1 句自然直接的英文**，让 Permalink 承担代码证据，省去括号复述调用链、`Nonblocking:` 标签与例行性补测追问（仅在存在明确未覆盖风险时才提补测）：
  - 示例（漏改覆写 + Permalink）：
    > I think you forgot to override `fuse_routed_scaling_factor_in_topk = True` for `CompressedTensorsW4A16Mxfp4MoE`?
  - 示例（原地优化 + Permalink + suggestion）：
    > We can scale in-place here to avoid allocating an extra output tensor on every call cuz `out_hidden_states` is already newly assigned.
- **显性改法 / 对齐已有模式**：直接 1 句提诉求 + ```` ```suggestion ````，每句只做一件事，保持单句紧凑。点到即止，省去复述 diff 现状、展开同文件已导入 helper 的细节或括号嵌套实现指导；相邻小诉求合并成一句。
  - 示例（复用已有 helper + 防御性守卫）：
    > Could you use the `npu_format_cast` helper already imported at the top of this file instead of calling `torch.ops.npu.npu_format_cast` directly?
    >
    > Also, consider adding a guard for `weight.numel() > 0`.
  - 示例（对齐模式，确需验证时再附验证诉求）：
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
- **单句单事实（首稿即终稿尺度）**：每句只陈述一个可观察事实或一个明确诉求，按「触发条件 → 故障后果 → 改法诉求」拆成平铺主谓宾短句（不把多层继承或调用链揉进 `with ... whose ...` 嵌套长从句），首次预览即按最终精简尺度起草。
- **零范围夸大**：所有计数、受影响路径与冷/热路径判断均对照实时 diff 核实（例如写 `~23 calls`，不把 init/weight-load 路径标成 `hot-path`）。
- **去 AI 味校验（复用 `unslop`）**：英文评论定稿前读取并对照 [unslop](../unslop/SKILL.md) 过一遍（重点遵守 `#3`、`#7`–`#10`、`#13`–`#14`、`#22`–`#23`、`#26`–`#29`、`#31`–`#32`），**跳过 `#33`** 以保留极简维护者口语（如 `Thx`、`cuz`）。
- **昇腾芯片命名**：对外英文文本严格使用官方昇腾芯片名称（`Ascend 950`、`Ascend 910B`、`Ascend 910C`、`Ascend 310P`），详见[官方芯片命名](../../../docs/agents/upstream-conventions.md#对外文本的芯片命名)。

### 5. 介绍 PR 概览并预览确认

在调用任何 GitHub 写入 API 之前，先向用户交代 PR 背景，再展示可直接在终端核对的完整预览（仅在用户明确确认后发送）：
- **PR 概览与跨文件佐证（仅本地面向用户，不写入 GitHub）**：在给出具体修改建议前，先用简明中文介绍该 PR 要解决的问题、核心改动思路与主要涉及的文件/模块，并概括本次评审发现的问题主线；若某条意见依赖**跨文件对照**（如其他同类路径已处理、当前路径遗漏）、**同文件 hunk 外的关联方法/调用点**或**非显而易见的安全性前提**（如原地修改不 alias 输入张量），附带精简的关键对照源码帮助用户快速核验，同时保持英文评论正文极简；若问题涉及**多层继承、多态派发或双层对象**（如外层 `quant_method` 与内层 `kernel`），直接拆成两段紧凑 ASCII 树——「继承关系与方法来源（标明 `[原有]` / `[本PR]` / `[继承]`）」与「运行时调用链」——方便终端一次看清；若同一对话中已介绍过该 PR 且 `headRefOid` 未变，后续微调草稿时跳过重复介绍。
- **Review 元信息**：目标 PR（编号与标题）、`headRefOid`、review event（`COMMENT` / `REQUEST_CHANGES`）与总结 `body`（为空时标明为空）；
- **每条行内评论**：文件路径、行号范围与**锚定 diff 片段**（`start_line`–`line` 对应的带行号 diff 行）；
- **每条评论正文**：完整英文正文；若正文包含独立成行的 GitHub Permalink（`.../blob/<sha>/<path>#L<start>-L<end>`），在整份预览顶部统一加一句说明（实际提交仍发送独立裸 Permalink 由 GitHub 自动渲染卡片），正文内将该 Permalink 渲染为短文本 Markdown 链接（`` [`<path>#L<start>-L<end>`](<permalink>) ``，避免终端折行截断链接），并紧跟下方就地展开对应 commit 下的带行号源码（≤ 15 行完整展示；超过 15 行保留关键行并以 `... (Lxxx-Lyyy omitted)` 省略无关行），不在每条链接下重复提示语。

### 6. 单次批量提交并验证

1. 将 JSON payload 写入仓内 gitignored 的 `tmp/` 目录，用 `python3 -m json.tool` 校验格式后，通过 `gh api repos/<owner>/<repo>/pulls/<pr>/reviews --method POST --input tmp/<payload>.json` 一次提交。
2. 核对返回 JSON 的 `id` 与 `state`，再通过 `gh api repos/<owner>/<repo>/pulls/<pr>/comments --jq '.[] | select(.pull_request_review_id == <review_id>) | {id, path, start_line, line, side, html_url}'` 确认每条评论落点准确、上下文可读（`/reviews/<id>/comments` 子端点可能省略 `line`/`start_line`）。
3. 删除 `tmp/` 下的临时 payload 与抓取目录，向用户汇报 review 链接与摘要。

## GitHub API Payload 清单

- **Review payload 必填字段**：`commit_id`（已核验的 `headRefOid`）、`event`、`body`（无总结时传 `""`）、`comments`。
- **单行行内评论**：设置 `path`、`line`、`side: "RIGHT"`，省略 `start_line` 和 `start_side`。
- **多行行内评论**：设置 `start_line`、`line`（`start_line < line`）、`start_side: "RIGHT"`、`side: "RIGHT"`。
- **Diff hunk 边界规则**：`start_line` 和 `line` 均须落在对应文件的 PR diff hunk 内（越界会返回 `HTTP 422 (could not be resolved)`）；引用 hunk 外代码改用正文摘录或 Permalink。
- **修改已发布评论**：先确认 GitHub 接受新行号范围（或通过 `PATCH /repos/<owner>/<repo>/pulls/comments/<comment_id>` 原地修改），再决定是否删除旧评论。
