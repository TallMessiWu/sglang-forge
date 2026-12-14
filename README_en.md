# sglang-forge — Cross-Hardware SGLang Workbench

[中文](README.md)

Cross-hardware R&D, evaluation, and upstream-incubation workbench for SGLang across **Ascend NPU**, **NVIDIA GPU (`SM120` RTX 5080 / `SM90` H20)**, and **Apple Silicon (`M5` Metal/MLX)**, with primary focus on Diffusion (`multimodal_gen`) low-bit quantization, streaming zero-peak loading, native kernels, and high-leverage LLM (`srt`) tracks.

- SGLang fork: <https://github.com/TallMessiWu/sglang>
- Upstream tracking: [Diffusion #14424](https://github.com/sgl-project/sglang/issues/14424), [LLM #21584](https://github.com/sgl-project/sglang/issues/21584).

## Start here

| Need | Entry |
| --- | --- |
| Run or benchmark LLMs | [llm/README.md](llm/README.md) — run commands from `llm/` |
| Generate videos | [diffusion/README.md](diffusion/README.md) |
| Cross-hardware RFC roadmap | [GitHub Issue #13](https://github.com/TallMessiWu/sglang-forge/issues/13) (`RFC-01`–`04`: [#9](https://github.com/TallMessiWu/sglang-forge/issues/9)–[#12](https://github.com/TallMessiWu/sglang-forge/issues/12)) |
| Upstream PR tracker (by hardware) | [GitHub Issue #41](https://github.com/TallMessiWu/sglang-forge/issues/41) |
| Ascend MXFP refactoring goals (G1–G6) | [GitHub Issue #2](https://github.com/TallMessiWu/sglang-forge/issues/2) |
| Domain vocabulary & ADRs | [GLOSSARY.md](GLOSSARY.md) & [docs/adr/](docs/adr/) |
| Worktree conventions and archive tags | [Branches](docs/branches.md) |
| Formats and code paths | [Quantization overview](docs/quantization-overview.md) |
| Interactive architecture & quantization explorer | [Architecture explorer](docs/sglang-architecture-explorer.html) |
| Layout/loading/deployment failure mechanisms | [Known pitfalls](docs/known-pitfalls.md) |
| Build the matching 910/950 kernel wheel | [Kernel build guide](docs/sgl-kernel-npu-build.md) |

## Repository boundaries

`sglang/` is a gitignored container of independent worktrees, **not a submodule**. `sglang/main/` owns the shared `.git` and tracks `upstream/main`; never delete it. Each modified SGLang branch needs its own direct-child worktree.

`sgl-kernel-npu/` is also a gitignored container of independent worktrees (`sgl-kernel-npu/main/` owns the shared `.git` and tracks `upstream/main`). `vllm-ascend/`, `MindIE-SD/`, `msmodelslim/` and `ops-transformer/` are reference submodules; their checkout revisions are independent of the parent gitlinks and cleanup must not silently stage version changes.

Top-level `llm/` and `diffusion/` keep hardware-agnostic evaluation tools, clients and image assets (`assets/`), while Ascend NPU launchers and utilities live under `llm/npu/` and `diffusion/npu/`, and Apple Silicon MLX quantized-KV benchmarks live under `llm/mlx/`. Retired patches, duplicated Python launchers, one-off diagnostic scripts, sample quantization descriptions and historical presentations are recoverable through Git rather than maintained as competing instructions.

## Quantization and evidence

Online paths start from BF16/FP16 weights and prepare quantized tensors during initialization. SRT selectors include `mxfp8`, `mxfp_w4a8` and `mxfp4`; Diffusion's NPU FP4 launcher uses `mxfp4_npu`. Offline schemes are normally detected from `quant_model_description.json`, without an explicit ModelSlim flag.

Hardware support depends on the exact operator, format, TP shape and CANN/torch_npu/kernel-wheel combination. Follow the selected SGLang checkout's dependency requirements; there is no repository-wide minimum version that guarantees every path. Implementation, CPU/mock tests, NPU numerics, model quality and serving performance are separate claims.

## Agent guidance

[AGENTS.md](AGENTS.md) defines workflow and publication rules.

Project skills in [.agents/skills/](.agents/skills/) focus on executable workflows, including `sglang-quant-lookup` (lookup, tracing, API contracts, and reference comparisons), `callchain-walkthrough` (source call-chain walkthroughs), `sgl-kernel-npu-dev` (kernel worktree/wheel build and validation), `pr-review-comment` / `pr-review-reply` (batched upstream PR review comments and author replies), and `gitmoji-commit` (task-scoped commits and push); see `.agents/skills/` for the full catalog. Format checklists and pitfalls live in `docs/`.
