# sglang-forge — Cross-Hardware SGLang Workbench

[中文](README.md)

Cross-hardware R&D, evaluation, and upstream-incubation workbench for SGLang across **Ascend NPU**, **NVIDIA GPU (`SM120` RTX 5080 / `SM90` H20)**, and **Apple Silicon (`M5` Metal/MLX)**, focused on Diffusion (`multimodal_gen`) low-bit quantization, streaming zero-peak loading, native kernels, and high-leverage LLM (`srt`) tracks.

- SGLang fork: <https://github.com/TallMessiWu/sglang>
- Upstream tracking: [Diffusion #14424](https://github.com/sgl-project/sglang/issues/14424), [LLM #21584](https://github.com/sgl-project/sglang/issues/21584)

## Start here

| Need | Entry |
| --- | --- |
| Run or benchmark LLMs | [llm/README.md](llm/README.md) (run from `llm/`) |
| Generate videos & probes | [diffusion/README.md](diffusion/README.md) |
| Cross-hardware RFC roadmap | [GitHub Issue #13](https://github.com/TallMessiWu/sglang-forge/issues/13) (`RFC-01`–`04`: [#9](https://github.com/TallMessiWu/sglang-forge/issues/9)–[#12](https://github.com/TallMessiWu/sglang-forge/issues/12)) |
| Upstream contributions, reviews and plans | [docs/contributions.md](docs/contributions.md) (Chinese) |
| Upstream PR tracker (by hardware) | [GitHub Issue #41](https://github.com/TallMessiWu/sglang-forge/issues/41) |
| Ascend MXFP refactoring goals (G1–G6) | [GitHub Issue #2](https://github.com/TallMessiWu/sglang-forge/issues/2) |
| Domain vocabulary & ADRs | [GLOSSARY.md](GLOSSARY.md), [docs/adr/](docs/adr/) |
| Worktrees, submodules & archive tags | [docs/branches.md](docs/branches.md) |
| Quantization formats, code paths & RFCs | [docs/quantization-overview.md](docs/quantization-overview.md) |
| Interactive architecture explorer | [docs/sglang-architecture-explorer.html](docs/sglang-architecture-explorer.html) |
| Layout/loading/deployment pitfalls | [docs/known-pitfalls.md](docs/known-pitfalls.md) |
| 910/950 kernel wheel build guide | [docs/sgl-kernel-npu-build.md](docs/sgl-kernel-npu-build.md) |
| Agent workflow & enforced checks | [AGENTS.md](AGENTS.md), [.agents/skills/](.agents/skills/) |
| Common agent skills | [Server prompts](.agents/skills/server-agent-prompt/SKILL.md), [PR reviews](.agents/skills/pr-review-comment/SKILL.md), [Commits and pushes](.agents/skills/gitmoji-commit/SKILL.md) |

## Repository layout

- `sglang/` and `sgl-kernel-npu/` are gitignored worktree containers (not submodules); `vllm-ascend/`, `MindIE-SD/`, `msmodelslim/`, and `ops-transformer/` are on-demand reference submodules (see [docs/branches.md](docs/branches.md)).
- Top-level `llm/` and `diffusion/` hold hardware-agnostic tools and assets; hardware-specific launchers live under `llm/npu/`, `diffusion/npu/`, and `llm/mlx/`; main-repo contract tests live in `tests/test_repo_contracts.py`.
