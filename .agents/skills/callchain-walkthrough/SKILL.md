---
name: callchain-walkthrough
description: >-
  以零逻辑跳步、经源码核验的连续链式调用（stitched call chain）讲解代码执行流、走读 PR diff 或阐明技术概念与机制。
  当用户请求讲解代码（"教我代码"、"讲一下源码"、"怎么跑的"、"trace execution"）、走读 PR 或提交（"带我走读 PR"、"讲一下这个改动"）
  或解释原理机制（"解释概念"、"原理是什么"）时触发。不适用于直接静默修 bug，或只需给出位置的单一符号定位查询。
---

# 链式调用走读（Stitched Call-Chain Walkthrough）

将每一条代码执行流、PR 走读或技术机制讲解组织为一条按时间顺序推进、首尾无缝咬合的**连续调用链（stitched chain）**。每一步都显式承接上一步的状态，并将状态或控制权交接给下一步——不留断层、不跳步、也不展示实际未执行的方法。

## 链式衔接结构

每一步必须明确写出三个衔接点：

1. **承接（Handoff-In）**：进入当前步骤的确切调用方、钩子或前置不变量（若此前先发生栈帧返回，须说明谁向谁返回了什么，例如层构造完成后先将 `model` 返回给 loader，再开始权重加载）。
2. **执行动作（Action）**：仅使用已定义的变量、真实函数签名以及经核验的 `path:line` 符号，说明本步内部发生的操作。
3. **交接（Handoff-Out）**：交由下一步消费的确切下一个被调方、返回对象或被修改的状态。

## 工作流

### 1. 锚定范围与分支

明确以下三项：
- **入口与结果（Entry & Outcome）**：起点（CLI 命令、API 路由、触发入口或问题描述）以及可观测的最终状态。
- **当前上下文（Active context）**：目标 worktree/commit、目标硬件/后端以及运行模式。
- **讲解分支（Branch）**：三选一——**代码与架构（Code / Architecture）**、**PR / Diff** 或 **概念与机制（Concept / Mechanism）**。

### 2. 核验真实执行链（代码与 PR 分支）

动笔前先读取真实源码或 diff，逐跳核对实际文件：
- **实际 MRO（Live MRO）**：追踪运行时的真实继承链；只展示真正执行的 `__init__` 或 `forward` 方法，省略被绕过的父类方法（例如 `QKVParallelLinear.__init__` 直接调用 `super()._initialize_partition()` 时，不要展示未执行的 `ColumnParallelLinear.__init__`）。
- **子系统消歧**：多个子系统存在同名类时，确认精确模块路径（例如 `multimodal_gen/.../linear.py` 与 `srt/layers/linear.py`）。
- **当前硬件与配置分支**：沿既定硬件或开关对应的分支追踪，不要贴入同级的其他分支（例如追踪 `forward_prepare_npu`，而非 CUDA fused helper）。
- **容器到叶子的实例化**：先讲清容器模型/外层模块如何实例化具体子层，再展开子层内部的 init/forward 逻辑。
- **桥接与适配跳转**：补全用于转换函数签名、张量布局或数据结构的中间 wrapper/runner（例如 `MoeRunner.run()` 在调用 `AscendRunnerCore.run()` 之前先将 `DispatchOutput` 转换为 `AscendRunnerInput`）。

### 3. 按分支呈现

- **代码与架构（Code / Architecture）**：开篇先给出一行端到端调用链总览（`Entry() -> ... -> Leaf()`）；正文按时间顺序编号展开，每步包含跳转标题（`A() -> B() -> C()`）、承接 / 执行动作 / 交接三段说明，以及带 `path:line` 的最小源码核验片段。
- **PR / Commit / Diff**：开篇说明改前缺口、核心改动与入口钩子；按**运行时执行顺序**（配置/注册 -> 模型/初始化 -> 加载/准备 -> 分发/前向 -> 测试/保护）而非文件字母序走读改动 hunk；将每个 hunk 拼接回其未修改的调用方与被调方，并在每个边界点出契约变化（dtype、layout、签名、生命周期）。
- **概念与机制（Concept / Mechanism）**：按因果链组织讲解（`Constraint -> Core Mechanism -> State_0 -> Transition_1 -> ... -> Outcome`）；所有术语与不变量须在首次被消费的步骤之前定义，且在当前仓库有对应实现时，尽量将抽象步骤锚定到真实 `path:line` 代码。

### 4. 连续性审计（完成门禁）

回复前必须通过以下四项检查：
- **严丝合缝（Stitch）**：任意相邻两步之间都存在显式的返回、回调或调用边。
- **真实执行（Active execution）**：展示的每个类、方法、签名、变量和 `path:line` 都真实存在且在当前路径上运行。
- **零逻辑跳步（Zero jumps）**：不存在隐藏的容器到叶子跨层省略、隐式类型/布局变换或遗漏的 wrapper 层。
- **事实边界（Ground truth）**：明确区分经代码/diff 核实的事实与显式推断。
