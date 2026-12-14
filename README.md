# sglang-forge — SGLang 跨硬件研发与评测工作台

[English](README_en.md)

面向 **Ascend NPU**、**NVIDIA GPU（RTX 5080 `SM120` / H20 `SM90`）** 与 **Apple Silicon（Mac M5 Metal/MLX）** 的 SGLang 跨硬件研发、评测与上游孵化工作台，当前主轴覆盖 Diffusion（`multimodal_gen`）低比特量化、流式零峰值加载、原生算子以及高杠杆 LLM（`srt`）专项。

- SGLang fork：<https://github.com/TallMessiWu/sglang>
- 上游跟踪：[Diffusion #14424](https://github.com/sgl-project/sglang/issues/14424)、[LLM #21584](https://github.com/sgl-project/sglang/issues/21584)。

## 从这里开始

| 需求 | 唯一入口 |
| --- | --- |
| 启动与评测 LLM | [llm/README.md](llm/README.md)，默认在 `llm/` 运行 |
| 视频生成 | [diffusion/README.md](diffusion/README.md) |
| 跨硬件演进蓝图（RFC-01 ~ RFC-04） | [GitHub Issue #13](https://github.com/TallMessiWu/sglang-forge/issues/13)（子任务 [#9](https://github.com/TallMessiWu/sglang-forge/issues/9)–[#12](https://github.com/TallMessiWu/sglang-forge/issues/12)） |
| 上游 PR 全景跟踪（按设备分组） | [GitHub Issue #41](https://github.com/TallMessiWu/sglang-forge/issues/41) |
| Ascend MXFP 重构目标（G1–G6）与验收 | [GitHub Issue #2](https://github.com/TallMessiWu/sglang-forge/issues/2) |
| 领域词汇表与架构决策记录 | [GLOSSARY.md](GLOSSARY.md)、[docs/adr/](docs/adr/) |
| Worktree 约定与归档恢复 tag | [分支与归档](docs/branches.md) |
| 格式与源码路径 | [量化概览](docs/quantization-overview.md) |
| 全景与量化交互式架构图 | [交互式架构图](docs/sglang-architecture-explorer.html) |
| 加载、布局与部署故障机制 | [已知陷阱](docs/known-pitfalls.md) |
| 配套 910/950 kernel wheel | [构建说明](docs/sgl-kernel-npu-build.md) |

## 仓库边界

`sglang/` 是被 Git 忽略的独立 worktree 容器，**不是子模块**。`sglang/main/` 持有共享 `.git` 并追踪 `upstream/main`，不能删除；每个修改分支都要有直属独立 worktree。

`sgl-kernel-npu/` 同样是被 Git 忽略的独立 worktree 容器（`sgl-kernel-npu/main/` 持有共享 `.git` 并追踪 `upstream/main`）。`vllm-ascend/`、`MindIE-SD/`、`msmodelslim/`、`ops-transformer/` 是参考子模块，实际 checkout 与主仓 gitlink 分开管理，清理不顺手记录版本变化。

顶层 `llm/`、`diffusion/` 保留跨硬件通用的评测、客户端工具与图片素材（`assets/`），Ascend NPU 专属启动与辅助工具归入 `llm/npu/` 与 `diffusion/npu/`，Apple Silicon MLX 长上下文量化 KV 评测工具归入 `llm/mlx/`。退出使用的补丁、重复 Python 启动器、一次性诊断脚本、量化描述样例和历史演示由 Git 恢复，不继续作为另一套运行说明。

## 量化与验证

在线从 BF16/FP16 权重出发，在初始化时准备量化张量。SRT 常用 `mxfp8`、`mxfp_w4a8`、`mxfp4`；Diffusion NPU FP4 脚本使用 `mxfp4_npu`。离线通常由 `quant_model_description.json` 自动选择 scheme，无需显式 ModelSlim 参数。

硬件支持取决于实际算子、格式、TP 后 shape 和 CANN/torch_npu/kernel wheel 组合。依赖以选定 SGLang checkout 为准，不用统一最低版本承诺全路径可用。实现存在、CPU/mock、NPU 数值、模型精度和 serving 性能分别记录。

## Agent 约定

[AGENTS.md](AGENTS.md) 维护操作与发布规则。

[项目技能](.agents/skills/) 聚焦可执行工作流：常用包括 `sglang-quant-lookup`（量化路径查找、调用链追踪、API 契约与跨仓对照）、`callchain-walkthrough`（源码调用链走读）、`sgl-kernel-npu-dev`（kernel worktree/wheel 构建与验证）、`pr-review-comment` / `pr-review-reply`（上游 PR 评审评论打包与作者回复）以及 `gitmoji-commit`（按任务范围提交与发布），完整清单见 `.agents/skills/`。格式边界与避坑清单统一维护在 `docs/`。
