---
name: pr-review-comment
description: 以评审者视角初审、复核或复审 GitHub PR，起草、打包并提交检视评论或 Approve。用户说“复核这个 PR”“再看一下作者的更新”“之前提的问题改了吗”或要求核验旧 review threads 时，即使未要求写评论也使用本技能。尤其适用于上游 sgl-project/sglang 和 sgl-project/sgl-kernel-npu。不适用于撰写 PR 描述（请用 pr）、本地分支审计（请用 code-review），或作为作者回复自己 PR 上已有的检视意见（请用 pr-review-reply）。
---

# PR 检视评论规范

撰写极简、维护者风格的英文 PR review comments（与 `pr-review-reply` 保持同一精炼风格）；将同一轮评审的全部行内评论打包成一次 GitHub PR Review 提交，并在发送前核对实时 diff。

## 先判定本人评审轮次

每次先执行步骤 1，再根据**本人在这个 PR 上是否已公开发表过检视意见**选择流程。用户说“再看一下”或“复核”只表达本次核验需求，不能据此判定轮次。

- **初审**。查全历史后没有本人检视记录，评审整个 PR。有意见时走步骤 2–6，未发现问题时走下方共用批准流程。即使已有 `sglang-bot`、作者或其他评审者的意见，仍是本人初审。需要时单独说明“核验他人意见”，不要称为“上轮我提出的问题”，也不要因此只看增量。用户限定核验范围时遵守该范围。
- **复审（复核）**。找到本人此前已提交的正式评审结论（含空正文批准、要求修改），或本人已发表的实质性检视意见（Review 正文、行内评论或回复、PR 顶层评论），按下节复核。已解决或过时的意见仍算。未发布的草稿、单纯催审、转发和一般讨论不算。
- **暂无法判定**。未找到本人意见且账号或历史查询不完整时，先重试补查。仍无法确认则说明缺口，按完整初审范围检查，不断言轮次。

按步骤 5 先介绍 PR，再用一句话说明轮次和依据。复审时附本人上次检视记录链接，以本人上轮评审为增量基线。

## 复核已有 PR

仅在判定为复审时执行以下流程。只有需要新增检视意见时才走步骤 2–4。

1. 对照当前 GitHub 账号此前的行内意见、Review 总结、PR 顶层评论和作者回复，逐条检查最新 head 的实际实现。包含 resolved 和 outdated 线程，不能仅凭线程状态或作者回复认定修复。历史不全时分页补查。
2. 重点看上轮评审提交到当前 head 的增量及其影响。只追踪仍成立的旧问题和本轮引入、经核实的新 bug，跳过风格、措辞、可选重构等建议。避免重复开帖。缺少上轮基线或关键证据时说明核验范围和不确定项。
3. 先按步骤 5 介绍 PR 概览，再简述旧意见的处理结果和新增回归。旧问题已修复或有充分依据不再成立，且未发现新问题时，走下方共用批准流程。

## 初审与复审共用批准流程

初审未发现问题或复审通过时，直接建议 **Approve**。仍有实质问题或关键修复无法核实时，说明证据和缺口，暂缓批准。

1. **预览并一次确认**。按步骤 5 展示 PR、head、`APPROVE`（空正文、无行内评论）。按下方去重规则预查历史，一并说明是否需要单独发顶层评论 `LGTM @ping1jing2 Take a look?`。对于 `sgl-project/sglang`，按下节预查当前 head 的 CI，列出拟发命令及原因或跳过依据。用户一次确认覆盖批准、按需补触发 CI 和维护者提醒。
2. **先批准**。重新查询 PR 状态和 head。若 PR 已关闭则停止，若 head 变化则先检查增量并重新确认。当前 head 尚未获本人批准时，按步骤 6 校验并提交 `event: APPROVE`、`commit_id` 为确认过的 head、`body: ""`、`comments: []` 的 Review，已有有效批准则跳过重复提交。核实本人 Review 为 `APPROVED` 且提交匹配后，再处理 CI 和提醒。
3. **按需补触发 CI**。按下节执行。CI 尚未结束不影响后续提醒。任何写入前若 head 变化，停止剩余操作，检查增量并重新确认。
4. **再查重并提醒**。预览时和批准后发提醒前，均按步骤 1 分页查全该 PR 的顶层评论、Review 正文和行内评论（含回复）。这里检查所有参与者的已发布内容，不按本人过滤。只要有人提及过完整账号 `@ping1jing2`（忽略大小写，措辞不限），就跳过提醒。仅在确认从未提及、PR 仍开放且 head 未变时，用 `gh pr comment <pr> --repo <owner>/<repo> --body 'LGTM @ping1jing2 Take a look?'` 发一次。查询失败时不盲发，重试前重新核对已成功的操作。汇报批准链接和评论链接或跳过原因。

### SGLang 当前提交的 CI 检查

仅适用于 `sgl-project/sglang`，初审和复审相同。GitHub Review 的 Approve 与 CI 执行授权相互独立。以实时 [维护者说明](https://github.com/sgl-project/sglang/blob/main/.github/MAINTAINER.md)、[门禁规则](https://github.com/sgl-project/sglang/blob/main/.github/FOLDER_README.md) 和 [命令处理器](https://github.com/sgl-project/sglang/blob/main/scripts/ci/utils/slash_command_handler.py) 为准。

1. 预览时和批准后都查 PR 状态、head、标签、该 head 的提交状态、适用的 PR 测试 runs 及 jobs。用 `gh api --paginate` 查 `repos/sgl-project/sglang/actions/runs?head_sha=<head>&event=pull_request` 和对应 `actions/runs/<id>/jobs`，核对 PR 归属及最新 attempt。旧提交、Bot 检查、lint 和门禁本身不能证明测试已跑。门禁步骤 `Skip tests` 执行成功表示测试被跳过，即使整个 run 显示成功或失败。
2. 仅对仍开放、非 Draft、已审查且与确认一致的 head，确认适用的常规测试因门禁未启动时补触发。缺 `run-ci` 标签用 `/tag-and-rerun-ci`。已有标签、工作流要求逐提交批准且当前提交缺少有效的 `ci/run-ci-approved` 时用 `/approve-ci`，注意具备批准权限的作者可豁免。核对当前账号有仓库写权限或 [CI_PERMISSIONS.json](https://github.com/sgl-project/sglang/blob/main/.github/CI_PERMISSIONS.json) 中的 `can_tag_run_ci_label`。
3. 当前提交的常规测试已排队、运行中或实际运行过（包括失败、取消）就跳过。路径过滤、未选额外硬件、没有可重跑的 run、权限不足或原因不明时说明情况，不猜测触发，不自动重跑失败项。查最新顶层评论及命令反馈，当前 head 已有同等命令处理中时不重复发，旧 head 的命令不阻止本轮。
4. 仍符合预览条件时，用 `gh pr comment <pr> --repo sgl-project/sglang --body '<命令>'` 单独新发一条顶层评论，不编辑旧评论，不与 LGTM 合并。复查 head、命令反馈、标签、批准状态及 run 的排队或新 attempt，汇报评论和运行链接。只有评论成功而未观察到测试启动时，明确写“命令已发，启动待确认”，不要重复发或宣称已启动。

## 工作流

### 1. 检查 PR 实时状态与核验

1. 运行 `python3 .agents/skills/pr-review-comment/scripts/pr_context.py <owner>/<repo> <pr>`，一次性落盘实时元数据与 `headRefOid`（`summary.md`）、含 `resolved`/`outdated`/回复链的 GraphQL review threads（`threads.md`）以及带精确右侧行号的 diff（`pr.numbered.diff`）到 `tmp/pr<pr>/`。
2. 用 `gh api user --jq .id` 确认当前账号。对同一仓库和 PR 分别用 `gh api --paginate` 查全 `repos/<owner>/<repo>/pulls/<pr>/reviews`、`repos/<owner>/<repo>/pulls/<pr>/comments` 和 `repos/<owner>/<repo>/issues/<pr>/comments`。按 `user.id` 匹配本人，核对发布状态、完整正文和关联行内意见，按上方规则判定轮次。不能仅凭 `summary.md` 的摘要、有限的线程列表或请求评审名单判断。
3. 需要查阅 PR 完整源码或跨文件引用时，优先在主 clone 执行只读拉取 `git -C <main-clone> fetch upstream pull/<pr>/head --no-tags`，随后一律按步骤 1 拿到的固定 `<headRefOid>` 检索（`git show <headRefOid>:<path>` / `git grep ... <headRefOid>`），避开共享 `.git/FETCH_HEAD` 在多 worktree 并发 fetch 下的竞态。
4. 直接读取 `pr.numbered.diff` 中的右侧行号确定 `start_line` / `line`。
5. **先证伪再起草运行时结论**：凡涉及运行时崩溃、缓存过期或上下文状态（如 `inference_mode` / `no_grad` / graph capture / 默认开关）的问题，先追完真实入口调用链与默认配置/环境变量以区分「默认主路径必现」与「防御性边界」；涉及 Python/PyTorch 语义时，直接用本机 `./.venv/bin/python` 跑最小复现验证失败与修复，并优先对比消费/写入侧能否 1 行原地修复而非重写分配侧。

### 2. 选择评论形式

- **默认单次批量行内评论**：将代码级反馈锚定到目标 diff 行，通过一次 `POST /repos/<owner>/<repo>/pulls/<pr>/reviews` 提交（`EVENT` 取 `COMMENT` 或 `REQUEST_CHANGES`）。
- **只提净新增、经核实的意见**：对照步骤 1 的已有 `comments`/`reviews` 跳过重复点；绝不凭未核验的外部文档/记忆猜测算子签名或参数顺序，未经当前 checkout/环境实证的问题不写入评论。
- **Summary `body`**：`REQUEST_CHANGES`、评论 ≥ 3 条或有跨文件定性结论时配 1 句极简路标（如 `Thx for the updates. Just a couple more places to fix.`）；1–2 条常规 `COMMENT` 留空 `body: ""`（由 `validate_payload.py` 强检）。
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
- **去 AI 味校验（复用 `unslop`）**：英文评论定稿前读取并对照 [unslop](../unslop/SKILL.md) 过一遍（重点遵守 `#3`、`#7`–`#10`、`#13`–`#14`、`#22`–`#23`、`#26`–`#29`、`#31`–`#32`），**跳过 `#33`** 以保留极简维护者口语（如 `Thx`、`cuz`）。（官方 Ascend 芯片命名与客套开场由步骤 6 的 `validate_payload.py` 自动强检。）

### 5. 介绍 PR 概览并预览确认

在调用任何 GitHub 写入 API 之前，按以下顺序完整预览，用户明确确认后才发送。中文讲解、锚定 diff 和本地展开的源码仅供用户核对。

**PR 概览必须放在汇报最开头**。初审、复核、仅核验旧意见或直接建议 Approve 时都要先用中文讲清以下四点，再给评审结论或逐条意见。假设用户还没读过这个 PR。

1. **背景**。这段功能用在什么场景，负责什么。
2. **原有问题**。改动前的行为有什么限制，什么情况下会影响谁。新增功能则说明此前缺少的能力。
3. **这个 PR 解决了什么**。说明改动后的实际行为和适用范围，区分 PR 目标与已验证的效果。
4. **关键实现**。沿入口、关键函数和数据流讲清核心改动如何解决上述问题，避免只罗列文件名或复述 PR 标题。

涉及多层继承或双层对象时，用紧凑 ASCII 树标清 `[原有]` / `[本PR]` / `[继承]` 与调用链。同一对话中仅微调同一 head 的草稿时可跳过重复介绍。

**逐条检视意见**。每条用「序号 · 中文问题标题」作为小标题，按以下顺序讲完一条再进入下一条。没有意见时跳过此节。

1. **问题与影响**。先用中文指出具体位置和触发条件，解释为什么当前实现会导致该后果。行内意见紧接文件路径和带右侧行号的锚定 diff，范围与 `start_line`–`line` 一致。
2. **修复建议**。用中文说明改哪里、怎么改、为什么有效。涉及跨文件依赖、hunk 外方法或隐含前提时，点出关键符号和行号，结合源码说明依据。
3. **拟发送的英文评论**。用 Markdown 引用块展示完整英文原稿，保留实际要发的代码块、`suggestion` 和链接。预览用的引用前缀不写入评论。

**同一段代码只展示一次**。原实现看锚定 diff，改后代码看英文评论里的 `suggestion`。英文评论已含的示例或 Permalink 证据，中文直接按符号和行号引用。仅供本地解释的额外源码放在对应中文段落旁。后续意见复用已有证据时注明意见编号和行号，仍要保证每条英文原稿独立完整。

若含 Permalink，在 PR 概览之后、首条意见之前统一说明一次实际提交使用独立成行的裸链接，由 GitHub 渲染代码卡片。预览时在英文原稿中用短链接（`[路径#L起-L止](permalink)`），紧接引用块下方按链接顺序展开对应 commit 的带行号源码。≤ 15 行完整展示，超过 15 行保留关键行并用 `... (Lxxx-Lyyy omitted)` 标明省略范围。

**提交确认**。末尾列出 PR 编号与标题、`headRefOid`、event（`COMMENT` / `REQUEST_CHANGES` / `APPROVE`）、行内评论数量和完整总结 `body`（为空时注明），无需再汇总英文评论。初审或复审建议 Approve 时一并说明 CI 处理方案和是否需要单独发提醒。

### 6. 校验、单次批量提交并验证

1. 将 JSON payload 写入仓内 `tmp/` 目录，运行强检脚本校验 schema、单/多行字段、`headRefOid`、右侧 diff hunk 越界（防 `HTTP 422`）及正式芯片命名，通过后一次提交：
   ```bash
   ./.venv/bin/python .agents/skills/pr-review-comment/scripts/validate_payload.py \
     tmp/<payload>.json --diff tmp/pr<pr>/pr.numbered.diff --head-sha <headRefOid>
   gh api repos/<owner>/<repo>/pulls/<pr>/reviews --method POST --input tmp/<payload>.json
   ```
   （修改已发布评论时，先确认 GitHub 接受新行号范围或用 `PATCH /repos/<owner>/<repo>/pulls/comments/<comment_id>` 原地修改，再决定是否删除旧评论。）
2. 核对返回 JSON 的 `id` 与 `state`，再通过 `gh api repos/<owner>/<repo>/pulls/<pr>/comments --jq '.[] | select(.pull_request_review_id == <review_id>) | {id, path, start_line, line, side, html_url}'` 确认每条评论落点准确、上下文可读（`/reviews/<id>/comments` 子端点可能省略 `line`/`start_line`）。
3. 删除 `tmp/` 下的临时 payload 与抓取目录，向用户汇报 review 链接与摘要。
