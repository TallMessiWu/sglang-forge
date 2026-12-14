# 上游与 PR 约定

本文件收录跨会话的 agent 行为约定：**我们交给上游的文本怎么写**、**一个 PR 该装多少东西**。流程类指令若已在 `AGENTS.md` 写明，以 `AGENTS.md` 为准。

## 开工与送审

做 SGLang 或 sgl-kernel-npu 的功能与修复，动手前在当前对话回答四个问题。小改动合成一段即可。

| 问题 | 计划里写什么 |
| --- | --- |
| 这次改什么？ | 写一句用户或调用方能观察到的变化，划定本 PR 负责的部分。 |
| 准备复用什么？ | 指出最接近的已有实现，查同一组件的在途 PR。需要另写逻辑时，说清已有实现在什么输入或环节不适用。 |
| 最可能弄坏什么？ | 选一个能区分对错的输入。例如 `K=4304、TP=2` 时，rank 1 从全局元素 2152 开始，首个 scale 块应为 67；对每个分片单独向上取整会得到 68。[原始评审](https://github.com/sgl-project/sglang/pull/32745#discussion_r4286602657) |
| 怎样判断做对了？ | 写出已有测试、对照基线和所需的硬件证据。改精度看同配置 BF16 对照，改加载显存量加载期峰值，改 profiler 看后台解析失败时生成请求能否成功返回。 |

送审时把计划中的预期换成实际结果，区分已测配置和待验证项，复用到 PR 描述。按 GitHub 目标分支检查完整 diff；有未合入前置时，附上从前置分支到本分支的增量比较链接。

本次约定从 2026-11-19 起试用。后续五个收到人工实质评审的 PR 齐备后，从原 review 看哪些需要重新分层、哪些漏掉关键边界、哪些被追问首版就可提供的证据。

## 提交前 Lint 检查

向 `sglang/<worktree>/` 提交并推送改动前，先对本次修改的文件跑一遍上游 `.pre-commit-config.yaml` 检查（覆盖 `ruff`、`ruff-format`、`isort`、`codespell`、`check-chinese-characters`、空白符及导入/注册测试约束等）：

```bash
cd sglang/<worktree> && \
PRE_COMMIT_HOME="<repo-root>/tmp/pre-commit-cache" \
"<repo-root>/.venv/bin/pre-commit" run --files <changed-files...>
```

- 缓存固定放主仓 `tmp/pre-commit-cache`（已 `.gitignore`），不写系统缓存目录；首次初始化 hook 环境需联网。
- 若当前环境无法跑完整 `pre-commit`，至少用主仓 `.venv` 对改动文件执行对应项：`.venv/bin/ruff check`（按上游 `.pre-commit-config.yaml` 规则集）、`.venv/bin/ruff format --check`、`.venv/bin/isort --check-only --settings-path sglang/<worktree>/.isort.cfg` 与 `.venv/bin/codespell --config sglang/<worktree>/.codespellrc`，并明确说明未覆盖的项。
- 若 hook 自动修改了文件，须复查 diff 并重跑相关单测后再提交。

## 对外文本的芯片命名

**规则**：凡是我们作者并交给上游的文本，用正式 Ascend 芯片名。

| 非正式写法 | 对外文本用 |
| --- | --- |
| A5 | `Ascend 950`（简短场合 `950` / `Ascend950*`） |
| A2 | `Ascend 910B`（PR 描述里） |
| A3 | `Ascend 910C`（PR 描述里） |

- **代码里的 A2/A3 暂时保留**（用户 2026-09-17 明确推迟：「代码里先不改 a2 a3」），不要顺手改。
- 代码标识符可以照原样用反引号引用，例如 `SGL_KERNEL_ENABLE_A3_ONLY_OPS`。
- 适用范围：代码注释、help / 报错文本、文档、测试名、commit message、PR 标题与描述。

**边界**：只改我们自己写的文本；上游和其他贡献者既有的 `A5` / `A2` / `A3` 措辞不要动。**仓内**笔记（`AGENTS.md`、`docs/`、本文件）可以继续用 A2/A3/A5。

**由来**：2026-09-17，用户在 sgl-kernel-npu #638 与 SGLang #32745 上要求「不要提 a5，应该用正式名字 950」，并把我们早先的 A5 措辞从两处 PR 历史里改掉；随后要求 #638 描述也把 A2/A3 换成正式名。

**怎么用**：提出 commit、改文件或写 PR 描述之前，先扫一遍新产生的文本。

## SGLang PR 标题

**本仓约定（2026-10-30 用户明确要求）**：向 `sgl-project/sglang` 提交的普通 PR，在上游要求的标题结构内，将 Gitmoji 文本 code 放在 `scope:` 后、英文描述前：

```text
[Type] [Hardware] scope: :gitmoji_code: English title
[Type] scope: :gitmoji_code: English title
```

例如：`[Feat] [Ascend] quantization: :sparkles: Support online W4A8 MoE`。

- 上游强制的是 `[Type] [Hardware] scope: title` / `[Type] scope: title` 结构；在描述前加 Gitmoji 是本仓偏好，不是上游的必填规则。
- `Type` 使用 `Feat`、`Fix`、`Refactor`、`Perf`、`Doc`、`Test`、`CI` 或 `Chore`；`scope` 必填，使用模块或模型名，以字母/数字组成的片段及 `.`、`_`、`/`、`-` 分隔。
- 硬件标签可省略；通常全大写，如 `[NPU]`、`[AMD]`，品牌特例为 `[Intel]`、`[Apple]`、`[Huawei]`、`[Ascend]`。字段间及 scope 冒号后用一个空格，无首尾空白。
- Gitmoji 使用 `:sparkles:`、`:bug:`、`:recycle:` 等文本 code，不使用原始 emoji。不能放在整条标题开头、`[Type]` / `[Hardware]` 与 scope 之间，也不能写成 `:sparkles:quantization:`。
- Draft 由 GitHub 状态表示，不把 `[WIP]` 当作 Type；可在描述前保留 `:construction:`。GitHub 自动生成的 `Revert "original title"` 按上游特例保留。
- 这条规则只改变 SGLang PR 标题，不改变 Git commit 的 `:gitmoji: type(scope): Subject` 约定，也不要求重写已发布提交历史。改标题时不顺带改变 Draft、base、标签、正文或代码。
- 操作前读取[上游当前标题校验](https://github.com/sgl-project/sglang/blob/main/.github/workflows/pr-title.yml)，不把本文快照当作永久有效的上游规则。

## PR 职责边界

**规则**：一个 PR 只担一个职责（用户原话：「我们尽量把每个 pr 职责分开」）。

- 一个修复只有在**该 PR 既定目标需要它**时才折进来。
- 相关但可分离的工作另开 PR，而且**要用户点名后才建**；不要自己顺手开一个跟进 PR。
- 上游 main 已落地等价修复时，从我们的 PR 里**删掉我们那份**，而不是留一个重复实现。

**例子（2026-09-17）**：

- sgl-kernel-npu #638 的目标是保证 Qwen3.5 在 A5 上能跑，所以把被误划为 A3-only 的 `causal_conv1d` 解除门控留在 #638。
- 移植 vllm-ascend 对 `recurrent_gated_delta_rule` 的 A5 适配（Qwen3.5 MTP 需要）明确推迟到另一个 PR。
- 同日上游 [#802](https://github.com/sgl-project/sgl-kernel-npu/pull/802) 用同样方式解除了 `causal_conv1d`，用户说「既然上游已经修好了……那移除我们多余的……修复代码」；#638 因此删掉该提交（当次已获授权的历史改写，不代表后续可以自行强推）并 merge 上游 main，让分支仍然带着这个修复。

**怎么用**：发现的问题超出当前 PR 目标时，说清哪部分属于本 PR、其余建议另开分支 / PR，并且不要先动手。同步或汇报 PR 状态前，先查上游是否已落地重叠修复；若已落地，提议删掉我们那份（并 merge 上游让分支继续可用），同时把 PR 描述改到与 diff 一致。

## PR 状态与 CI 的核对陷阱

以下是 2026-09 至 10 月操作记录提炼的核对方法；具体权限、workflow 和检查规则以目标仓当前版本为准。

- **操作提示不是最终状态。** 曾出现 CLI 打印 `Reopened`，独立查询仍为 CLOSED 且没有 ReopenedEvent；已获授权的变更执行后应再查状态和事件。通用 422 或 `viewerCanReopen=false` 不足以证明具体拒绝原因，不靠反复重试推断权限。
- **PR head 与分支 tip 可能不同。** 已关闭 PR 的 `headRefOid` 曾停在关闭时，而 `headRef.target.oid` 已前进；对照 fork ref、远端分支与本地 HEAD，再确认 CI run 的事件和实际测试 SHA（含可能的 merge ref）。旧 PR 的 checks 不代表新分支或替代 PR 已验证。
- **触发阻塞与测试失败分别归因。** 从日志区分 Draft、缺 `run-ci` / `run-ci-extra`、用户级冷却、`action_required` 与实际执行后的失败；规则不写死，读取该次 workflow。gate 后的测试未跑不等于通过；import 阶段的镜像依赖冲突也不能直接归为 NPU 回归。
- **squash 合入按内容核实。** 原 head 不是 main 祖先不代表功能未合入；检查 PR 的 merge commit，并比较相关 diff/blob，必要时辅助用 patch-id。删除重复实现前核对语义，不能只看标题或提交哈希。
- **注册测试会随 main 漂移。** 长期分支曾因 `kernels/` 目录与 CPU suite 不匹配，只在 CI 合并最新 main 后失败。按当前 `scripts/lint/check_registered_tests.py`、CI registry 和 workflow 检查目录、注册项及实际收集；本地旧 checker 通过或测试文件存在都不证明 CI 会执行。

当前状态只更新 [上游 PR 全景看板 #41](https://github.com/TallMessiWu/sglang-forge/issues/41)、[Ascend MXFP Tracking Issue #2](https://github.com/TallMessiWu/sglang-forge/issues/2) 与 [跨硬件演进总纲 #13](https://github.com/TallMessiWu/sglang-forge/issues/13)；本节不保存每次检查计数，也不授权重开、改标签或触发 CI。
