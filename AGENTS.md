# AGENTS.md

`sglang-forge` 是面向 **Ascend NPU**、**NVIDIA GPU（RTX 5080 `SM120` / H20 `SM90`）** 与 **Apple Silicon（Mac M5）** 的 SGLang 跨硬件研发、量化与评测工作台（fork：<https://github.com/TallMessiWu/sglang>）。

## Worktree 与仓库硬规则

- 所有需要修改 `sglang` 或 `sgl-kernel-npu` 代码的分支，必须在 `sglang/<worktree>/` 或 `sgl-kernel-npu/<worktree>/` 直属目录下拥有独立 worktree（`main/` 持有共享 `.git` 并追踪 `upstream/main`，仅作镜像、不在其上开发）。
- 动手前先运行 `git -C sglang/main worktree list --porcelain`（kernel 仓同理），以命令输出为准；**严禁在现有 worktree 内 `git checkout`/`git switch` 到另一功能分支**。若目标分支已在容器目录外注册，先停止修改并迁移回容器内。
- 不主动覆盖、重置或清理用户的分支、worktree、参考子模块（`vllm-ascend/`、`MindIE-SD/`、`msmodelslim/`、`ops-transformer/`）及无关脏文件；不批量删除归属或独有提交不明的远端 refs，清理分支须明确确认并保留归档 tag。

## 验证、控制边界与临时产物

- 撰写、修改或续写给服务器 Agent 的提示词时，使用 `$server-agent-prompt`。
- **临时产物**：所有日志、结果、交接草稿（`/handoff`）与运行缓存写入仓内已忽略目录（优先 `tmp/`）或当前命令子目录，禁止默认写系统 `$TMPDIR`、`/tmp`、`/var`、`/root`（优先于第三方 skill 默认约定）。
- **用户命令口径**：给用户的 LLM 启动/压测/探针命令默认 cwd 为 `llm/`（如 `bash ./bench_serving.sh`、`bash ./npu/qwen3.5_moe_online_w4a8.sh ...`），避免主仓同名 `sglang/` 遮蔽安装环境；保持最简，只给本次必要参数，不附加整套缓存环境变量，不重加用户已跳过的数值前置。
- **四端控制边界**（详见 [ADR-0002](docs/adr/0002-machine-control-modes-and-evidence.md)）：Mac M5 为 `Local Direct`（唯一编码源，环境 `./.venv/bin/python`）；RTX 5080 WSL2（`RoachDesktop-WSL`）为 `Controlled SSH Verifier`（可只读检查、拉分支跑测试/探针，禁止在 5080 直接改源码，未经授权禁止改全局环境、下大权重或强推）；Ascend NPU 与 H20 为 `Manual Remote`（人工控机回传日志；H20 须先经 Mac/5080 预验证）。
- **证据分级**：Python 语法、AST、shape probe 与 CPU/mock 单测不能表述为 NPU/CUDA 端到端通过；各端硬件证据互不外推；用户真机反馈仅计入其报告场景并注明来源，旧故障与复测按日期区分。大规模 merge/rebase 后先重跑 baseline；性能候选无净收益即停止，换机/换栈不沿用旧微基准阈值。
- **时效事实**：PR head、CI、review、remote、依赖与 worktree 均为时效信息，报告或修改前实时查询 GitHub 并对照本地 `HEAD`。

## 提交与发布

- **语言**：主仓（`sglang-forge`）README、提交信息、GitHub Issue 与文档默认中文；`sglang/` 与 `sgl-kernel-npu/` 的提交信息、PR 与 Issue 用英文。
- **提交与推送**：需服务器拉取的代码/脚本改动完成验证后，默认用 `gitmoji-commit` 提交并普通 push（不等待重复提醒）；文档遵循当次授权；改写已发布历史（`--force` / `--force-with-lease`）须先获明确确认。
- **上游 PR 与评审**：功能/修复先在当前对话写[开工计划](docs/agents/upstream-conventions.md#开工与送审)，一个 PR 只担一个职责，可分离移植由用户点名后另开 PR；上游 PR 初审、复核（含检查旧意见是否已修复）默认用 `pr-review-comment`，初审未发现问题或复核通过时均建议 Approve，用户确认后先批准，对 `sgl-project/sglang` 按需补触发当前提交的 CI，再查重并按需提醒维护者。
- **跨仓 Issue 联动**：上游创建 Draft PR、转 Ready、合入/关闭或达成真机里程碑后，立即按[三级同步规则](docs/agents/issue-tracker.md#跨仓-pr--issue-三级同步)同步 `TallMessiWu/sglang-forge` 对应 Issue 与 `#41`，无需等待提醒。
- **执行偏好**：本仓默认单 agent，除非用户明确要求不创建 agent team 或子 agent；除非用户明确要求，不主动计算 SHA/文件哈希校验值。

## 规则与强检对照表（修改主仓或上游文本前必查）

统一门禁（本地与 CI 同命令）：`bash scripts/check_repo.sh`；首次克隆启用本地 commit hook：`git config core.hooksPath .githooks`。

| 规则 / 约束 | 强检机制（最高有效层级） |
| --- | --- |
| Qwen NPU 启动脚本统一 FIA、SSM BF16、MTP、`EXTRA_ARGS`、清卡、在/离线校验与 online 复用 BF16 权重 | **架构（L1）**：[npu-launch.sh](llm/npu/common/npu-launch.sh) `npu_serve_qwen` / `npu_default_bf16_model_path` + `tests/test_repo_contracts.py` + `llm/tests/` |
| `bench_serving.sh` 菜单跨平台顺序与 `a5_fia_mixed_split_serve.sh` 默认目录 | **架构 + 行为测试（L1/L3）**：`LC_ALL=C` 展开 + `llm/tests/test_bench_serving.py` + `llm/tests/test_npu_cleaner.py` |
| 主仓提交格式（`:gitmoji_code: type(scope): 中文摘要`、禁原始 emoji） | **Hook + CI（L2）**：`.githooks/commit-msg` + `.github/workflows/repo-checks.yml`（调用 `scripts/check_text_conventions.py commit-msg --repo main`） |
| 可执行脚本 `100755`、`bash -n`、`py_compile`、`AGENTS.md` ≤150 行、Markdown 断链/锚点、`.gitignore`/无 gitlink、全部 skill 元数据 | **测试 + CI（L2）**：`bash scripts/check_repo.sh`（`tests/test_repo_contracts.py` + `.github/workflows/repo-checks.yml`） |
| 上游 PR 标题、上游 commit、对外文本 Ascend 正式芯片名与 PR 评审/回复去客套 | **校验 CLI（L2）**：`scripts/check_text_conventions.py {pr-title\|commit-msg\|ascend-names\|review-reply}` + [validate_payload.py](.agents/skills/pr-review-comment/scripts/validate_payload.py)（共享单一校验源） |
| Worktree 隔离、四端控制边界、证据分级、时效事实核实、PR 职责边界与跨仓 Issue 三级同步 | **人工判断（L4）**：跨仓/外部系统决策，无法由本仓静态测试强检，按上方硬规则与下方索引执行 |

## 唯一索引（按需阅读）

- **进度与蓝图**：跨硬件演进总纲 [Issue #13](https://github.com/TallMessiWu/sglang-forge/issues/13)｜上游 PR 全景 [Issue #41](https://github.com/TallMessiWu/sglang-forge/issues/41)｜Ascend MXFP 重构 G1–G6 [Issue #2](https://github.com/TallMessiWu/sglang-forge/issues/2)
- **领域与决策**：[GLOSSARY.md](GLOSSARY.md)｜[docs/adr/](docs/adr/)
- **仓库与分支**：[docs/branches.md](docs/branches.md)（remote、worktree 与永久归档 tag）
- **Ascend 量化与内核**：[docs/quantization-overview.md](docs/quantization-overview.md)（含上游 RFC 索引）｜[docs/known-pitfalls.md](docs/known-pitfalls.md)｜[docs/sgl-kernel-npu-build.md](docs/sgl-kernel-npu-build.md)｜[sgl-kernel-npu-dev](.agents/skills/sgl-kernel-npu-dev/SKILL.md)
- **上游规范与协作**：[docs/agents/upstream-conventions.md](docs/agents/upstream-conventions.md)（开工计划、pre-commit、芯片命名、PR 标题与职责）｜[docs/agents/issue-tracker.md](docs/agents/issue-tracker.md)｜[docs/agents/triage-labels.md](docs/agents/triage-labels.md)
- **运行脚本**：[llm/README.md](llm/README.md)｜[diffusion/README.md](diffusion/README.md)
