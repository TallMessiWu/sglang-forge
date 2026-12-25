# sglang-forge — SGLang 跨硬件研发与评测工作台

[English](README_en.md)

面向 **Ascend NPU**、**NVIDIA GPU（RTX 5080 `SM120` / H20 `SM90`）** 与 **Apple Silicon（Mac M5 Metal/MLX）** 的 SGLang 跨硬件研发、评测与上游孵化工作台，聚焦 Diffusion（`multimodal_gen`）低比特量化、流式零峰值加载、原生算子与高杠杆 LLM（`srt`）专项。

- SGLang fork：<https://github.com/TallMessiWu/sglang>
- 上游跟踪：[Diffusion #14424](https://github.com/sgl-project/sglang/issues/14424)、[LLM #21584](https://github.com/sgl-project/sglang/issues/21584)

## 唯一入口

| 需求 | 入口 |
| --- | --- |
| 启动与评测 LLM | [llm/README.md](llm/README.md)（默认在 `llm/` 运行） |
| 视频生成与探针 | [diffusion/README.md](diffusion/README.md) |
| 跨硬件演进蓝图（RFC-01 ~ RFC-04） | [GitHub Issue #13](https://github.com/TallMessiWu/sglang-forge/issues/13)（子任务 [#9](https://github.com/TallMessiWu/sglang-forge/issues/9)–[#12](https://github.com/TallMessiWu/sglang-forge/issues/12)） |
| 上游贡献统计、代码检视与后续计划 | [docs/contributions.md](docs/contributions.md) |
| 上游 PR 全景跟踪（按设备分组） | [GitHub Issue #41](https://github.com/TallMessiWu/sglang-forge/issues/41) |
| Ascend MXFP 重构目标（G1–G6） | [GitHub Issue #2](https://github.com/TallMessiWu/sglang-forge/issues/2) |
| 领域词汇表与架构决策 | [GLOSSARY.md](GLOSSARY.md)、[docs/adr/](docs/adr/) |
| Worktree、子模块与归档恢复 tag | [docs/branches.md](docs/branches.md) |
| 量化格式、源码路径与上游 RFC 索引 | [docs/quantization-overview.md](docs/quantization-overview.md) |
| 全景与量化交互式架构图 | [docs/sglang-architecture-explorer.html](docs/sglang-architecture-explorer.html) |
| 加载、布局与部署故障机制 | [docs/known-pitfalls.md](docs/known-pitfalls.md) |
| 配套 910/950 kernel wheel 构建 | [docs/sgl-kernel-npu-build.md](docs/sgl-kernel-npu-build.md) |
| Agent 工作流与强检规则 | [AGENTS.md](AGENTS.md)、[.agents/skills/](.agents/skills/) |
| 常用 Agent 技能 | [服务器提示词](.agents/skills/server-agent-prompt/SKILL.md)、[PR 评审](.agents/skills/pr-review-comment/SKILL.md)、[提交与推送](.agents/skills/gitmoji-commit/SKILL.md) |

## 目录边界

- `sglang/`、`sgl-kernel-npu/` 为 Git 忽略的独立 worktree 容器（非子模块）；`vllm-ascend/`、`MindIE-SD/`、`msmodelslim/`、`ops-transformer/` 为按需初始化的参考子模块，详见 [docs/branches.md](docs/branches.md)。
- 顶层 `llm/`、`diffusion/` 保留跨硬件通用工具与素材；硬件专属脚本分置 `llm/npu/`、`diffusion/npu/`、`llm/mlx/`；主仓契约单测位于 `tests/test_repo_contracts.py`。
