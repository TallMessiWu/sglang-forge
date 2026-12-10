---
name: sglang-quant-lookup
description: 定位、追踪并审计 SGLang Ascend 量化路径（MXFP8、W4A8、W4A4，涵盖在线加载量化与离线 ModelSlim），覆盖配置、权重加载、准备与推理环节，核验 NPU 算子契约，并与 vllm-ascend、MindIE-SD、ModelSlim 及 ops-transformer 对比。不适用于非量化代码或 GitHub PR 状态查询。
---

# 量化路径排查与对照

1. 阅读本仓的 `AGENTS.md`、`docs/quantization-overview.md` 以及 `docs/known-pitfalls.md` 的相关章节。准备改动代码前，同时查阅 `docs/agents/upstream-conventions.md`，确保编辑前已核查相邻实现与在途 PR。以本 skill 目录的相对路径（`../../..`）解析主仓根目录，而非依赖调用方的当前工作目录（cwd）。
2. 执行 `git -C <repo>/sglang/main worktree list --porcelain`，结合 `docs/branches.md` 选定目标分支对应的 checkout，随后核验其 `HEAD` 与 diff。切勿假定 `<repo>/sglang/python` 是一个有效 checkout。
3. 明确运行时（SRT/Diffusion）、层类型（Linear/MoE）、权重来源（在线/ModelSlim）、量化格式（MXFP8/W4A8/W4A4）以及实际的 TP/EP/backend 配置。不要仅凭模型名称推断精度。
4. 只追踪相关调用链：CLI/config 注册 → quant method/scheme → 参数创建与原生 loader → preparation/completion → dispatch → apply/GMM，并覆盖 fallback 与 ignored-layer 决策。仅在选定的 checkout 内检索，不要扫描全部 worktree。
5. 在每个 NPU 算子调用点记录 payload/scale 的 dtype 与 shape、transpose/stride/ND/NZ、group-list 约定、bias、output dtype 以及所有权归属；明确区分 checkpoint 磁盘存储格式与准备完成后的运行时表示。提出修改方案前先核对已安装环境的 API 与版本。
6. 跨仓对照时，SRT 参考 `vllm-ascend/vllm_ascend/quantization/`，Diffusion 参考 `MindIE-SD/mindiesd/`，离线存储格式以当前 `msmodelslim/` 导出器代码为准，CANN 底层算子实现与输入/硬件约束可对照 `ops-transformer/`。核对各参考仓的 `HEAD`；名称相似并不代表契约一致。

输出一份带 `path:line`、相关版本以及契约差异的精简调用链。严格区分源码观测事实与推断、CPU 检查与 NPU 实测结果，以及可复用的执行路径与不兼容的加载格式。不要为 Qwen3.5 复制第二套量化实现，也不要把路径查询变成未经请求的顺手重构。
