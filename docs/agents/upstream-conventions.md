# 上游与 PR 约定

本文件收录跨会话的上游文本与 PR 行为约定；通用流程以 [AGENTS.md](../../AGENTS.md) 为准。

## 开工与送审

做 SGLang 或 sgl-kernel-npu 的功能与修复，动手前在当前对话回答四个问题（小改动合成一段即可）：

| 问题 | 计划里写什么 |
| --- | --- |
| 这次改什么？ | 写一句用户或调用方能观察到的变化，划定本 PR 负责的部分。 |
| 准备复用什么？ | 指出最接近的已有实现，查同一组件的在途 PR；需另写逻辑时说清已有实现为何不适用。 |
| 最可能弄坏什么？ | 选一个能区分对错的输入（例：`K=4304、TP=2` 时 rank 1 首个 scale 块为 67，单独向上取整得 68）。 |
| 怎样判断做对了？ | 写出已有测试、对照基线与所需硬件证据（精度看同配置 BF16、显存量加载期峰值、profiler 看解析失败不影响返回）。 |

送审时将预期替换为实测结果，区分已测配置与待验证项并复用到 PR 描述；按 GitHub 目标分支检查完整 diff，有未合入前置时附前置分支到本分支的增量比较链接。

## 提交前 Lint 检查

向 `sglang/<worktree>/` 提交并推送前，先对本次修改的文件跑上游 `.pre-commit-config.yaml`：

```bash
cd sglang/<worktree> && \
PRE_COMMIT_HOME="<repo-root>/tmp/pre-commit-cache" \
"<repo-root>/.venv/bin/pre-commit" run --files <changed-files...>
```

- 缓存固定放主仓 `tmp/pre-commit-cache`，首次初始化 hook 需联网。
- 无法跑完整 `pre-commit` 时，至少用主仓 `.venv` 执行 `ruff check`、`ruff format --check`、`isort --check-only --settings-path sglang/<worktree>/.isort.cfg` 与 `codespell --config sglang/<worktree>/.codespellrc`，并说明未覆盖项。
- 若 hook 自动修改了文件，复查 diff 并重跑相关单测后再提交。

## 对外文本的芯片命名

凡是我们撰写并提交给上游的文本（注释、help/报错、文档、测试名、commit、PR 标题与描述），提交前用检查脚本扫描：

```bash
./.venv/bin/python scripts/check_text_conventions.py ascend-names --file <file>
```

**人工边界（脚本不判断归属）**：
- **代码里的既有 A2/A3 符号暂时保留**，不要顺手改名；反引号包裹的代码标识符（如 `SGL_KERNEL_ENABLE_A3_ONLY_OPS`）照原样引用。
- 只改我们新增/改写的对外文本；上游和其他贡献者既有 `A5`/`A2`/`A3` 措辞不动；仓内笔记（`AGENTS.md`、`docs/`）可继续用 A2/A3/A5。

## SGLang PR 标题

向 `sgl-project/sglang` 提交 PR 前，用脚本校验标题（自动强检 `[Type] [Hardware] scope: :gitmoji_code: English title` 结构、Type/Hardware 枚举、官方 gitmoji code 位置与正式芯片名）：

```bash
./.venv/bin/python scripts/check_text_conventions.py pr-title "<title>"
```

- 操作前核对[上游当前标题校验](https://github.com/sgl-project/sglang/blob/main/.github/workflows/pr-title.yml)，不以本地脚本为永久上游规则。
- 该规则不影响 Git commit 格式，也不要求重写已发布提交历史；修改 PR 标题时不顺带改动 Draft、base、标签、正文或代码。

## PR 职责边界

- **一个 PR 只担一个职责**：修复仅在当前 PR 目标必需时折入；可分离工作待用户点名后再另开 PR，不顺手建跟进 PR。
- **去重上游已落地修复**：同步或汇报状态前，先查上游 main 是否已合入等价修复；若已落地，提议删除我们重复实现（并 merge 上游保持可用），同时把 PR 描述更新至与 diff 一致。

## PR 状态与 CI 的核对陷阱

具体权限、workflow 与规则以目标仓当前版本为准：

- **操作提示不是最终状态**：已获授权变更（如 Reopen）执行后须再查状态与事件；通用 422 或 `viewerCanReopen=false` 不靠反复重试推断权限。
- **PR head 与分支 tip 可能不同**：已关闭 PR 的 `headRefOid` 可能停在关闭时；对照 fork ref、远端分支、本地 HEAD 与 CI run 实际测试 SHA（含 merge ref），旧 PR 的 checks 不代表替代 PR 已验证。
- **触发阻塞与测试失败分别归因**：从该次 workflow 日志区分 Draft、缺 `run-ci`/`run-ci-extra`、冷却、`action_required` 与实际失败；gate 后的未跑测试不等于通过，镜像依赖冲突不直接归为 NPU 回归。
- **squash 合入按内容核实**：原 head 非 main 祖先不代表未合入；按 merge commit 的 diff/blob（必要时 `patch-id`）核对语义后再删重复实现。
- **注册测试会随 main 漂移**：按当前 `scripts/lint/check_registered_tests.py`、CI registry 与 workflow 检查目录、注册项及实际收集。

实时状态只更新 [#41](https://github.com/TallMessiWu/sglang-forge/issues/41)、[#2](https://github.com/TallMessiWu/sglang-forge/issues/2) 与 [#13](https://github.com/TallMessiWu/sglang-forge/issues/13)；本节不授权重开、改标签或触发 CI。
