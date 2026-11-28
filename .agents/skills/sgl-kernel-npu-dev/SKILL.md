---
name: sgl-kernel-npu-dev
description: Develop, review, build and validate sgl-kernel-npu changes, including target-specific wheels and paired SGLang integrations.
---

# sgl-kernel-npu development

## Select the checkout

From the repository root, run `bash .agents/skills/sgl-kernel-npu-dev/scripts/check-local-state.sh`. The [local audit](scripts/check-local-state.sh) shows kernel worktrees, branches, remotes, and registered SGLang worktrees. Use `upstream` for official sources and `origin` for publishing feature branches. For a PR status request, check GitHub and compare the PR head with the matching checkout.

Make kernel changes in a dedicated worktree directly under `sgl-kernel-npu/` (leaving `sgl-kernel-npu/main/` tracking `upstream/main`). Make paired SGLang changes in the matching worktree directly under `sglang/`. Both `sgl-kernel-npu/` and `sglang/` are gitignored by the parent repo, so no parent gitlink updates are needed. Maintain the [checkout mapping](../../../docs/branches.md) and [PR dependencies](../../../docs/mxfp-refactoring-plan.md#merge-dependencies) in their respective locations.

## Build and verify the wheel

- Use the [build guide](../../../docs/sgl-kernel-npu-build.md#构建) for target aliases, commands and expected compiler and wheel targets. Select the kernel-only build for a kernel wheel.
- For a provider change, follow the [provider API and packaging contract](references/target-wheel.md). SGLang calls the same public API on both targets. Check the symbol, argument order, return values and handling of incompatible packages at both ends.
- Follow the [artifact checks](../../../docs/sgl-kernel-npu-build.md#验证) from the selected provider in `build/lib`, through the wheel contents, to the module in a clean installation's `site-packages`. Verify the selected implementation at all three points.
- Report what ran at each layer. For hardware claims, identify the wheel, device and exercised path. Gemma changes use ordinary and residual correctness on 950, the paired Qwen3.5 load/warmup/request, and native-provider smoke on 910B/910C as applicable.
