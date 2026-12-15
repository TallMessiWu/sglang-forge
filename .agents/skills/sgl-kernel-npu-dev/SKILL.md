---
name: sgl-kernel-npu-dev
description: 开发、评审、构建与验证 sgl-kernel-npu 改动（算子、C++/Python schema 或构建期 target provider）、910/950 target wheel 及其配套的 SGLang 集成。
---

# sgl-kernel-npu 开发工作流

## 1. 选择 Checkout

在主仓根目录运行 `bash .agents/skills/sgl-kernel-npu-dev/scripts/check-local-state.sh` 核对 `sgl-kernel-npu/` 与 `sglang/` 的 worktree、分支与 remote（归档约定见 [docs/branches.md](../../../docs/branches.md)，在途 PR 状态实时查 GitHub 并与本地 `HEAD` 比对）。

## 2. 构建与验证 Wheel

- 按[构建指南](../../../docs/sgl-kernel-npu-build.md#构建)确认 target 别名与构建命令；仅构建 kernel wheel 时使用 `-a kernels`。
- 涉及构建期 target-provider 改动时，以 [Gemma RMSNorm 架构契约](../../../docs/sgl-kernel-npu-build.md#当前-gemma-rmsnorm-架构)为唯一事实源，核验 kernel 与 SGLang 两侧的模块集合一致性、参数顺序、返回值与不兼容包处理。
- 按[产物核验步骤](../../../docs/sgl-kernel-npu-build.md#验证)逐级检查 `build/lib` → wheel 清单与内容 → 干净环境 `site-packages`。
- 分层验证并汇报（涉及硬件结论必标明 wheel、设备型号与实际执行路径）：
  - **算子 / schema / 注册**：核验 host/device target 门控、Python/C++ schema 对齐与配套 SGLang 调用点。
  - **target-provider**：核验 staged/packaged/installed 产物，以及 950 常规/residual 校验 + 模型 smoke、910B/910C native-provider smoke。
