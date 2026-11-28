---
name: sgl-kernel-npu-dev
description: Develop, review, build, and validate sgl-kernel-npu changes (operators, C++/Python schemas, or build-time target providers), 910/950 target wheels, and paired SGLang integrations.
---

# sgl-kernel-npu development

## Select the checkout

From the repository root, run `bash .agents/skills/sgl-kernel-npu-dev/scripts/check-local-state.sh`. The [local audit](scripts/check-local-state.sh) shows kernel worktrees, branches, remotes, and registered SGLang worktrees. Use `upstream` for official sources and `origin` for publishing feature branches. For a PR status request, check GitHub and compare the PR head with the matching checkout.

Make kernel changes in a dedicated worktree directly under `sgl-kernel-npu/` (leaving `sgl-kernel-npu/main/` tracking `upstream/main`). Make paired SGLang changes in the matching worktree directly under `sglang/`. Both `sgl-kernel-npu/` and `sglang/` are gitignored by the parent repo, so no parent gitlink updates are needed. Maintain checkout/archive conventions in [docs/branches.md](../../../docs/branches.md) and track active PR status/dependencies in GitHub Issues (see [docs/agents/issue-tracker.md](../../../docs/agents/issue-tracker.md)).

## Build and verify the wheel

- Use the [build guide](../../../docs/sgl-kernel-npu-build.md#构建) for target aliases, commands, and expected compiler/wheel targets. Select the kernel-only build (`-a kernels`) for a kernel wheel.
- For build-time target-provider changes, follow the [target-provider API and packaging contract](../../../docs/sgl-kernel-npu-build.md#当前-gemma-rmsnorm-架构) as the single source of truth. Verify matching module sets across targets, argument order, return values, and incompatible-package handling on both kernel and SGLang sides.
- Follow the [artifact checks](../../../docs/sgl-kernel-npu-build.md#验证) from `build/lib`, through the wheel contents, to the module in a clean installation's `site-packages`.
- Verify changes at the appropriate layer and report each layer separately:
  - For operator, schema, or registration changes: verify host/device target guards, Python/C++ schema alignment, and paired SGLang call sites.
  - For target-provider changes (for example Gemma RMSNorm): verify staged/packaged/installed artifacts and target-specific correctness (e.g., ordinary/residual checks and paired model smoke on 950, native-provider smoke on 910B/910C).
  - For any hardware claim, identify the wheel, device, and exercised path.
