---
name: sgl-kernel-npu-dev
description: 开发、评审、构建与验证 sgl-kernel-npu 改动（算子、C++/Python schema 或构建期 target provider）、910/950 target wheel 及其配套的 SGLang 集成。
---

# sgl-kernel-npu 开发工作流

## 选择 Checkout

在主仓根目录执行 `bash .agents/skills/sgl-kernel-npu-dev/scripts/check-local-state.sh`。该[本地状态审计脚本](scripts/check-local-state.sh)会列出 kernel 的 worktree、分支、remote 以及已注册的 SGLang worktree。以 `upstream` 作为官方上游源码来源，用 `origin` 推送功能分支。遇到 PR 状态查询请求时，实时查询 GitHub 并将 PR head 与本地对应 checkout 比对。

kernel 改动一律在 `sgl-kernel-npu/` 直属目录下的独立 worktree 中进行（保持 `sgl-kernel-npu/main/` 追踪 `upstream/main`）；配套的 SGLang 改动则在 `sglang/` 直属目录下对应的 worktree 中进行。`sgl-kernel-npu/` 与 `sglang/` 均被主仓 `.gitignore` 忽略，无需在主仓更新 gitlink。checkout 与归档约定维护在 [docs/branches.md](../../../docs/branches.md)，在途 PR 状态与依赖统一在 GitHub Issues 跟踪（见 [docs/agents/issue-tracker.md](../../../docs/agents/issue-tracker.md)）。

## 构建与验证 Wheel

- 参照[构建指南](../../../docs/sgl-kernel-npu-build.md#构建)确认 target 别名、构建命令以及预期的编译器/wheel 目标。仅构建 kernel wheel 时选择 `-a kernels`。
- 涉及构建期 target-provider 改动时，以 [target-provider API 与打包契约](../../../docs/sgl-kernel-npu-build.md#当前-gemma-rmsnorm-架构)为唯一事实来源（SSOT），在 kernel 与 SGLang 两侧核验各 target 的模块集合一致性、参数顺序、返回值以及不兼容包处理。
- 按[产物核验步骤](../../../docs/sgl-kernel-npu-build.md#验证)逐级检查：从 `build/lib` 到 wheel 包内容，再到干净安装环境中的 `site-packages` 模块。
- 在对应层级完成验证并分层汇报结论：
  - 算子、schema 或注册改动：核验 host/device target 门控、Python/C++ schema 对齐以及配套 SGLang 调用点。
  - target-provider 改动（例如 Gemma RMSNorm）：核验 staged/packaged/installed 产物以及各目标硬件的正确性（如 950 上的常规/residual 校验与配套模型 smoke，910B/910C 上的 native-provider smoke）。
  - 凡涉及硬件结论，必须明确标明对应的 wheel、设备型号及实际执行路径。
