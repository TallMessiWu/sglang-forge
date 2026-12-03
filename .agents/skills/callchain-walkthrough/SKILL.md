---
name: callchain-walkthrough
description: >-
  Explain code execution flows, walk through PR diffs, or clarify technical concepts
  as a continuous, source-verified stitched call chain with zero logical jumps.
  Trigger when the user asks to teach code ("教我代码", "讲一下源码", "怎么跑的",
  "trace execution"), review/walk through a PR or commit ("带我走读 PR", "讲一下这个改动"),
  or explain a mechanism/concept ("解释概念", "原理是什么"). Do not use for silent bug fixes
  or pure single-symbol lookups that only need a location.
---

# Stitched Call-Chain Walkthrough

Explain every code flow, PR walkthrough, or technical mechanism as an unbroken, chronological **stitched chain**. Every step receives state from the previous step and hands state or control to the next—never leaving an unbridged gap, skipped hop, or unexecuted method.

## The stitched chain

Every step carries three explicit joints:

1. **Handoff-In (`承接`)**: Exact caller, hook, or prior invariant entering this step (and if a stack frame returned first, state what returned to whom, e.g., layer construction returning `model` to the loader before weight loading begins).
2. **Action**: What happens inside this step using only defined variables, real signatures, and live `path:line` symbols.
3. **Handoff-Out (`交接`)**: Exact next callee, returned object, or mutated state consumed by the next step.

## Workflow

### 1. Anchor scope and branch

Identify:
- **Entry & Outcome**: Starting point (CLI command, API route, trigger, or problem statement) and observable end state.
- **Active context**: Target worktree/commit, hardware/backend target, and runtime mode.
- **Branch**: Choose one — **Code / Architecture**, **PR / Diff**, or **Concept / Mechanism**.

### 2. Verify the live execution chain (Code & PR branches)

Read real source or diff before writing. Verify every hop against actual files:
- **Live MRO**: Trace actual inheritance at runtime; show only the `__init__` or `forward` methods that truly execute, omitting bypassed parent methods (e.g., if `QKVParallelLinear.__init__` calls `super()._initialize_partition()`, omit unexecuted `ColumnParallelLinear.__init__`).
- **Subsystem disambiguation**: Confirm exact module path when multiple subsystems share class names (e.g., `multimodal_gen/.../linear.py` vs `srt/layers/linear.py`).
- **Active hardware/config branch**: Follow the branch for the stated hardware or flag rather than pasting a sibling branch (e.g., `forward_prepare_npu` instead of a CUDA fused helper).
- **Container-to-leaf instantiation**: Show how container models/layers create concrete child layers before showing child init/forward internals.
- **Bridge & adapter hops**: Include intermediate wrappers/runners that convert signatures, tensor layouts, or data structures (e.g., `MoeRunner.run()` converting `DispatchOutput` to `AscendRunnerInput` before `AscendRunnerCore.run()`).

### 3. Present by branch

- **Code / Architecture**: Open with a one-line end-to-end chain (`Entry() -> ... -> Leaf()`). Present chronological numbered steps; each step has a hop header (`A() -> B() -> C()`), Handoff-In / Action / Handoff-Out prose, and minimal source-verified snippets with `path:line`.
- **PR / Commit / Diff**: Open with the pre-PR gap, core change, and entry hook. Walk changed hunks in **runtime execution order** (config/registration -> model/init -> load/prep -> dispatch/forward -> tests/guards) rather than alphabetical file order. Stitch each hunk into its unmodified caller and callee, calling out contract changes (dtype, layout, signature, lifecycle) at each boundary.
- **Concept / Mechanism**: Structure the explanation as a stitched causal chain (`Constraint -> Core Mechanism -> State_0 -> Transition_1 -> ... -> Outcome`). Define every term or invariant before the step that consumes it, and anchor abstract steps to real `path:line` code in the active repo whenever available.

### 4. Continuity audit (Completion gate)

Verify all four checks before replying:
- **Stitch**: Every consecutive pair of steps shares an explicit return, callback, or callee edge.
- **Active execution**: Every shown class, method, signature, variable, and `path:line` exists and runs on the active path.
- **Zero jumps**: No hidden container-to-leaf skips, implicit type/layout transforms, or missing wrapper layers.
- **Ground truth**: Separate verified code/diff facts from explicit inferences.
