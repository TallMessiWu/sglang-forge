# 单仓统管多硬件工作台（Single Workspace for Multi-Hardware SGLang）

- Status: accepted

`sglang-forge` 从 Ascend NPU MXFP 量化延伸到 NVIDIA GPU（RTX 5080 `SM120` / H20 `SM90`）与 Apple Silicon（MacBook Pro M5）后，我们决定维持单一工作台仓库，不按硬件或个人/公司拆分仓库。

所有三端改动最终都提交给同一上游仓库 `sgl-project/sglang`，且核心专项（如 Diffusion 流式零峰值量化加载与 **Capability Contract**）横跨多端公共层。维持单仓可共用 `sglang/main/` 的 `.git` 对象库、`.agents/skills/`、**GLOSSARY.md** 与 GitHub Issues，并通过以下边界防止多端互相污染：

- **Consequences**:
  - `llm/` 与 `diffusion/` 顶层仅保留跨硬件通用的客户端/评测工具与素材，NPU 专属脚本隔离在 `llm/npu/` 与 `diffusion/npu/`（未来对称扩展 `cuda/`、`mps/`、`mlx/`）。
  - `.gitmodules` 中的 NPU 参考子模块保持按需初始化，在 5080 / H20 机器上不加 `--recurse-submodules` 克隆即可零负担拉取。
  - `AGENTS.md` 严格控制在 150 行以内，仅保留跨硬件通用约定，单硬件细则下沉到独立文档或按需加载的 Skill。
