# AGENTS.md

本仓库（`sglang-forge`）是面向 **Ascend NPU**、**NVIDIA GPU（RTX 5080 `SM120` / H20 `SM90`）** 与 **Apple Silicon（Mac M5）** 的 SGLang 跨硬件研发、量化与评测工作台，覆盖 Diffusion `multimodal_gen`、LLM `srt` 与原生算子生态。

- SGLang fork：<https://github.com/TallMessiWu/sglang>
- 上游核心 RFC / Roadmap（索引见 [docs/quantization-overview.md](docs/quantization-overview.md#上游架构-rfc-与路线图索引)）：[NPU Quant Q2 #14424](https://github.com/sgl-project/sglang/issues/14424)、[A5 MXFP #21584](https://github.com/sgl-project/sglang/issues/21584)、[Quant H2 #31783](https://github.com/sgl-project/sglang/issues/31783)、[A5 MXFP Tracking #34559](https://github.com/sgl-project/sglang/issues/34559)、[Cross-Gen #35709](https://github.com/sgl-project/sglang/issues/35709)、[Ascend MoE #50795](https://github.com/sgl-project/sglang/issues/50795)
- 跨硬件 RFC 蓝图与进度：[GitHub Issue #13](https://github.com/TallMessiWu/sglang-forge/issues/13)、[GitHub Issue #2](https://github.com/TallMessiWu/sglang-forge/issues/2)（Ascend MXFP 重构）、[GitHub Issue #41](https://github.com/TallMessiWu/sglang-forge/issues/41)（上游 PR 全景）
- 领域词汇与架构决策：[GLOSSARY.md](GLOSSARY.md)、[docs/adr/](docs/adr/)
- worktree / remote 约定与归档恢复 tag：[docs/branches.md](docs/branches.md)
- 能力矩阵与关键代码路径：[docs/quantization-overview.md](docs/quantization-overview.md)
- SGLang 全景与量化交互式架构图：[docs/sglang-architecture-explorer.html](docs/sglang-architecture-explorer.html)
- 已知故障模式与机制：[docs/known-pitfalls.md](docs/known-pitfalls.md)

## SGLang worktree 硬规则

1. **所有需要修改 SGLang 代码的分支，都必须有一个位于 `sglang/` 直属目录下的独立 worktree。** 不得在临时目录、仓库外目录或其他分支的 worktree 中修改。
2. `sglang/main/` 是当前主 clone，持有共享 `.git` 并追踪 `upstream/main`；其他 SGLang 目录是它派生的 worktree。
3. 修改前必须从任一现有 SGLang checkout 执行：

   ```bash
   git -C sglang/main worktree list --porcelain
   ```

   以命令输出为准，不按文档快照猜测。
4. 进入与目标分支对应的 worktree 修改；**不要在现有 worktree 内 `git checkout`/`git switch` 到另一功能分支**。
5. 新建修改分支时，同时创建 `sglang/<worktree-name>/`。如果该分支已在 `sglang/` 外注册，先停止修改，再将其迁移或移除后重建到 `sglang/`。
6. `sglang/` 整体被主仓 `.gitignore` 忽略，不是子模块；SGLang 提交和推送都在具体 worktree 内完成，主仓不记录其 gitlink。
7. PR 全景状态统一在 [GitHub Issue #41](https://github.com/TallMessiWu/sglang-forge/issues/41)（按设备分组）跟踪，Ascend MXFP 重构目标与依赖维护在 [GitHub Issue #2](https://github.com/TallMessiWu/sglang-forge/issues/2)，永久归档 tag 与仓库/remote 约定维护在 [docs/branches.md](docs/branches.md)，不要在本地另建重复状态表，也不要把易漂移的 HEAD/PR 状态复制回本文件。

当前映射与归档恢复点见 [docs/branches.md](docs/branches.md)。清理分支须明确确认范围，保留可恢复的远端 tag；不批量删除归属或独有提交用途不明的 refs。

## 仓库与远程约定

| Checkout | `origin` | `upstream` | 主仓关系 |
| --- | --- | --- | --- |
| `sglang/<worktree>/` | `TallMessiWu/sglang` | `sgl-project/sglang` | 本地 worktree，主仓忽略 |
| `sgl-kernel-npu/<worktree>/` | `TallMessiWu/sgl-kernel-npu` | `sgl-project/sgl-kernel-npu` | 本地 worktree，主仓忽略 |
| `vllm-ascend/` | 以本地 remote 为准 | `vllm-project/vllm-ascend` | 参考子模块 |
| `MindIE-SD/`、`msmodelslim/`、`ops-transformer/` | 以 `.gitmodules` 为准 | 以本地 remote 为准 | 参考子模块 |

- SGLang 与 `sgl-kernel-npu` fork 的 `main` 只作上游镜像，不在其上开发；功能改动放独立分支。同步遇到 fork 独有提交时先确认处置方式，未经授权不得强推丢弃。
- LLM serving (`srt`) 的 MXFP8/MXFP4 实现优先对齐 `vllm-ascend` 的语义和 NPU API 契约。
- Diffusion (`multimodal_gen`) 优先参考 `MindIE-SD`。
- 离线 checkpoint 的真实存储格式以当前 `msmodelslim` 导出代码和 `quant_model_description.json` 为准。
- CANN Transformer 算子（Attention、MoE、GMM、MC2、Mamba 等）的底层实现与硬件约束（含 Ascend 910/950）可对照 `ops-transformer/`。
- Qwen3 与 Qwen3.5 共用底层 Linear/MoE 量化算子；不要为模型名复制一套量化实现。

## 量化开发约定

- **在线量化**：从 BF16/FP16 加载，在初始化阶段准备权重（post-load 或逻辑权重加载完成即量化）；推理期动态量化 activation。SRT 常用入口为 `mxfp8`、`mxfp_w4a8`、`mxfp4`；Diffusion NPU FP4 为 `mxfp4_npu`。
- **离线 ModelSlim**：加载预量化 checkpoint，scheme 由 `quant_model_description.json` 自动检测；启动脚本通常不需要显式传 `--quantization modelslim`。
- NPU-only import 必须受 `sglang.srt.utils.is_npu()` 保护；不要在跨平台模块顶层无条件 `import torch_npu`，也不要用未安装 NPU 插件时恒假的 `current_platform.is_npu()` 代替。
- ModelSlim MXFP4 权重是 packed `uint8 [out, in/2]`；已打包权重不得二次 cast/pack。
- A5 默认 ATB attention 可能在 warmup/解码失败；本仓库 `llm/` 服务脚本用 `ASCEND_USE_FIA=1` 选择 FIA 路径。
- SGLang 上游文档改动写入 `docs/docs/` 的 `.mdx`（`docs_new/` 已被上游改回 `docs/`）；改之前查一次实际路径，见 [docs/known-pitfalls.md](docs/known-pitfalls.md)。
- Ascend 代际差异按 [RFC #35709](https://github.com/sgl-project/sglang/issues/35709) 分层：能藏在一个独立算子后面的（如 Gemma RMSNorm）由 `sgl-kernel-npu` wheel **构建期**选 provider，SGLang 只调用稳定 API；跨算子的运行时 dtype/layout/metadata 契约放 `srt/hardware_backend/npu/device_op.py` 的 device operator，启动时解析一次。两种情况都不要在 feature 代码里写 `is_npu_a5()` / `get_soc_version() == 260` 一类运行时代际分支。kernel 侧工作使用 `$sgl-kernel-npu-dev` skill，用户文档见 [docs/sgl-kernel-npu-build.md](docs/sgl-kernel-npu-build.md)。
- 本文件含空行保持 **150 行以内**，只保留长期规则和入口；新增细则优先写入 `docs/agents/` 或对应专题文档并链接。状态记录保留结论、关键证据、未测范围和下一步，中间过程由 Git 历史追溯，不另建重复状态表。
- 更细的 layout、dtype、offset、routing、GMM 与视觉塔契约统一放在 [docs/known-pitfalls.md](docs/known-pitfalls.md)。

## 验证与结论边界

- 所有与本仓库有关的临时产物（日志、结果、交接文档 `/handoff`、草稿、临时文件与运行缓存），如无特殊情况一律写入本仓内已被 `.gitignore` 忽略的目录（优先 `tmp/`，如 `tmp/handoff/`）或执行命令的当前目录子目录，方便统一管理与清理；不要默认写系统 `$TMPDIR`、`/tmp`、`/var`、`/root` 或其他系统盘目录（本条优先于第三方 Skill 默认的外部临时目录约定）。生成命令时显式设置输出路径及可配置的临时/缓存目录。
- 用户运行已有实现时，优先沿用或补充 `diffusion/`、`llm/` 及其硬件子目录（如 `llm/npu/`、`diffusion/npu/`）的普通启动脚本。**给用户的 LLM 启动/压测/探针命令默认 cwd 为 `llm/`**，写 `bash ./bench_serving.sh`、`bash ./npu/qwen3.5_moe_online_w4a8.sh ...` / `python3 diagnostics/...`，不从主仓根目录运行，以避开用户部署中同名 `sglang/` 的导入遮蔽。服务器分支由用户手动选择；启动脚本不自动 fetch、切换分支、创建 worktree 或修改 PYTHONPATH。用户已选择跳过的数值对照不再作为启动前置，也不换成新的 smoke/验收框架。
- 用户手动启动命令保持最简，只给本次必要参数；沿用已有环境和脚本管理的输出/缓存，不再机械附加 TMPDIR/XDG/HF/TRITON/INDUCTOR/PYCACHE/Ascend 日志等整套 export。agent 自行执行的工具仍遵守当前目录内输出规则。性能实验先复用已有证据；换机器或软件栈后不得继续推荐旧微基准阈值，候选无净收益就停止，避免连续添加开关、扫参和重复整机压测。
- 先确认目标 worktree、分支、diff 和用户已有改动；保留不相关的脏文件。
- 四端机器控制边界按 [ADR-0002](docs/adr/0002-machine-control-modes-and-evidence.md) 执行：Mac M5 为 `Local Direct`（唯一编码源，负责 CPU/mock 与 Apple 真机测试；本地 Python/PyTorch 环境为 `./.venv/bin/python`）；RTX 5080 WSL2（`RoachDesktop-WSL`）为 `Controlled SSH Verifier`（Agent 可只读检查、拉分支运行探针/pytest/短时推理，禁止在 5080 直接改源码，未获当次授权禁止改写全局环境、自动下载大权重或强推）；Ascend NPU 与 H20 为 `Manual Remote`（人工控机运行脚本并回传日志；H20 须先经 Mac/5080 预验证后再短时冲刺）。
- 优先做最小、可证伪验证。Python 语法、AST、shape probe 和 CPU 单测只能证明静态契约，不能表述为 NPU/CUDA 端到端通过；各端硬件证据互不外推。
- NPU kernel/layout 变更需要对应硬件 probe；模型加载、warmup、文本/图片请求、精度和性能结论需要真实 e2e 日志。
- 用户真机反馈可记录为对应场景的功能通过，并标明证据来源；不能扩写为本机已执行、完整数值等价、性能或未报告配置的验收。旧故障与后续复测结论按日期区分。
- 大规模 merge/rebase 后先重新跑 baseline，再叠加新改动，避免把上游移植回归误归因于当前修改。
- PR head、CI、review、remote、依赖和 worktree 都是时效信息；报告或修改前实时查询 GitHub，并与本地 `HEAD` 对照。

## 提交与发布

- **语言约定**：主仓（`sglang-forge`）的 README、提交信息、GitHub Issue 与文档默认使用中文；`sglang/` 与 `sgl-kernel-npu/` 的提交信息、PR 及 Issue 保留英文。
- 需要服务器拉取的代码和启动脚本改动，完成验证后默认使用 `gitmoji-commit` skill 提交并普通推送，不等用户重复提醒；明确要求暂不提交的内容除外。文档遵循当次授权，用户要求提交文档时一并发布。
- 已获发布授权时，提交后直接普通 push，按命令结果报告目标分支和成败。使用 `--force` / `--force-with-lease` 改写已发布历史前须获得明确确认。
- **SGLang 上游 PR 标题**按本仓约定使用 `[Type] [Hardware] scope: :gitmoji_code: English title`（硬件标签可省略），例如 `[Feat] [Ascend] quantization: :sparkles: Support online W4A8 MoE`。Gitmoji 使用文本 code，只放在 `scope:` 后，不能放在整条标题或 scope 前；commit message 格式不变。细则见 [PR 标题约定](docs/agents/upstream-conventions.md#sglang-pr-标题)。
- **上游 PR 评审评论**默认使用 `pr-review-comment` skill 起草、预览并单次打包提交（除整体架构级建议外采用行内选中代码块评论，单条自带完整上下文）。
- 功能与修复先在当前对话写[开工计划](docs/agents/upstream-conventions.md#开工与送审)。每个 PR 只担一个职责，可分离的移植由用户点名后另开 PR。
- **跨仓 Issue 联动**：每次在上游创建 Draft PR、PR 转 Ready、PR 合入/关闭，或完成子任务里程碑验证后，立即按 [跨仓 Issue 同步规则](docs/agents/issue-tracker.md#跨仓-pr--issue-三级同步) 同步更新 `TallMessiWu/sglang-forge` 的子 Issue 正文、父追踪 Issue（RFC `#9`–`#12` / `#2`）、总纲 `#13` 与上游 PR 全景 `#41`，无需等待提醒。
- SGLang 改动在对应 `sglang/<worktree>/` 中提交并推到 `origin`；主仓无需更新 SGLang 指针。
- `sgl-kernel-npu/` 与 `sglang/` 一样被主仓忽略，按 `sgl-kernel-npu/<worktree>/` 管理（`sgl-kernel-npu/main/` 持有共享 `.git` 并追踪 `upstream/main`）；改动在对应功能 worktree 中提交并推到 `origin`，主仓不记录 gitlink。
- 不主动覆盖、重置或清理用户的分支、worktree、子模块改动。
- 本仓默认单 agent；除非用户明确要求，不创建 agent team 或子 agent。
- 除非用户明确要求，不主动计算 SHA、文件哈希等校验值，也不反复核对；常规提交/push 不额外做此类校验，本条优先于相关默认校验要求。

## 文档入口

- 跨硬件演进蓝图（RFC-01 ~ RFC-04）：[GitHub Issue #13](https://github.com/TallMessiWu/sglang-forge/issues/13)
- 上游 PR 全景跟踪（按设备分组）：[GitHub Issue #41](https://github.com/TallMessiWu/sglang-forge/issues/41)
- Ascend MXFP 重构目标 G1–G6：[GitHub Tracking Issue #2](https://github.com/TallMessiWu/sglang-forge/issues/2)
- worktree / remote 约定与归档恢复 tag：[docs/branches.md](docs/branches.md)
- 量化状态、入口与代码路径：[docs/quantization-overview.md](docs/quantization-overview.md)
- 全景与量化交互式架构图：[docs/sglang-architecture-explorer.html](docs/sglang-architecture-explorer.html)
- 详细陷阱：[docs/known-pitfalls.md](docs/known-pitfalls.md)
- `sgl-kernel-npu` 构建与 target wheel：[docs/sgl-kernel-npu-build.md](docs/sgl-kernel-npu-build.md)
- `sgl-kernel-npu` 仓库级工作流 skill：[.agents/skills/sgl-kernel-npu-dev/](.agents/skills/sgl-kernel-npu-dev/)
- Ascend API：[docs/npu-api/](docs/npu-api/)
- 上游文本命名与 PR 职责边界：[docs/agents/upstream-conventions.md](docs/agents/upstream-conventions.md)
- 启动与评测脚本：`llm/`、`diffusion/`

## Agent skills

### Issue tracker

本仓使用 GitHub Issues（`TallMessiWu/sglang-forge`，通过 `gh` CLI 操作）。详见 [docs/agents/issue-tracker.md](docs/agents/issue-tracker.md)。

### Triage labels

除 `bug` 外标签统一使用中文：5 个状态标签（`待梳理` / `待补信息` / `可交付agent` / `需人工处理` / `不予处理`）、类别标签（`bug` / `功能`）与父追踪标签（`追踪`）。详见 [docs/agents/triage-labels.md](docs/agents/triage-labels.md)。

### Domain docs

单上下文布局：仓库根 `GLOSSARY.md` + `docs/adr/`（按需懒创建）。详见 [docs/agents/domain.md](docs/agents/domain.md)。
