# SGLang 跨硬件生态建设与 Committer 演进蓝图（RFC-01 ~ RFC-04）

更新于 2026-11-28。本文档面向个人单兵推进，规划横跨 **Ascend NPU + NVIDIA GPU（RTX 5080 `SM120` 与 H20 `SM90`）+ Apple Silicon（MacBook Pro M5 48GB）** 的体系化贡献路线，目标是在延续业务深度的同时，成为 `sgl-project/sglang` 社区正式 **`Write` (Committer)**。

> [!NOTE]
> **范围边界（不重复维护状态表）**：本文仅作长期架构蓝图与范围约定，不维护本地进度勾选表或易漂移的状态快照。
> - 现有 Ascend MXFP 重构目标与在途 PR 实时跟踪：[GitHub Issue #2](https://github.com/TallMessiWu/sglang-forge/issues/2)
> - RFC-01 ~ RFC-04 进度与子任务拆解（开工即建）：[#9 (RFC-01)](https://github.com/TallMessiWu/sglang-forge/issues/9) · [#10 (RFC-02)](https://github.com/TallMessiWu/sglang-forge/issues/10) · [#11 (RFC-03)](https://github.com/TallMessiWu/sglang-forge/issues/11) · [#12 (RFC-04)](https://github.com/TallMessiWu/sglang-forge/issues/12)
> - Worktree 约定与归档恢复点：[branches.md](branches.md)；领域术语与机器边界：[GLOSSARY.md](../GLOSSARY.md)、[ADR-0001](adr/0001-single-workspace-multi-hardware.md)、[ADR-0002](adr/0002-machine-control-modes-and-evidence.md)。

## 1. 社区治理锚点与单人核心策略

### 1.1 当前权限基线与晋升路径

对照上游 `.github/MAINTAINER.md`、`.github/CODEOWNERS` 与 `.github/CI_PERMISSIONS.json`，当前位置与四级权限阶梯如下：

1. **已持有地位（`CODEOWNERS`）**：`@TallMessiWu` 已是 `sgl-project/sglang` 以下 3 条核心路径的 Codeowner：
   - `/python/sglang/multimodal_gen/runtime/layers/quantization/`（Diffusion 全局量化层）
   - `/python/sglang/srt/layers/quantization`（SRT 全局跨硬件量化层）
   - `/python/sglang/srt/hardware_backend/npu/quantization`（NPU SRT 量化层）
2. **近期卡点与下一步晋升阶梯**：
   - **Step A：`CI_PERMISSIONS.json`** —— 获得 `/tag-and-rerun-ci` 与自助添加 `run-ci` 权限（`cooldown_interval_minutes: 0`），解除团队 PR 等外部审批触发 CI 的瓶颈。
   - **Step B：拓展跨硬件与核心模块 `CODEOWNERS`** —— 在 `multimodal_gen/runtime/loader/`、Apple `csrc/metal` / `mlx` 或 `SM120` 量化路径建立不可替代的维护口碑。
   - **Step C：联合背书与 `Write` (Committer)** —— 跨平台核心 Merge Oncall（如 `@BBuf` [Diffusion + Kernel + Quant]、`@mickqian` [Diffusion]、`@HaiShaw` [Diffusion Quant + Multi-HW]、`@iforgetmyname` [NPU]、`@yeahdongcn` [Apple MLX]）认可代码与公共 Review 质量后，按 `MAINTAINER.md` 流程向 `@merrymercy` 与 `@Ying1123` 提名授予 `Write` 权限。

### 1.2 范围边界与显式不做（Scope & Non-Goals）

为防止单人推进在社区杂项中失焦，明确以下收敛红线：

- **技术主干**：以 Diffusion（`multimodal_gen`）跨端低比特量化、流式加载（**Online Load Quantization**）、原生算子与图捕获为主干。
- **SRT 严格切口**：仅保留两个高杠杆切口——**Apple Metal Paged Decode Attention / 量化 KV Cache（R3.4–R3.5）** 与 **Ascend NPU MoE 分布式通信量化（R4.4）**，外加日常量化 `CODEOWNER` Review。
- **首发验证靶标模型**：视频主抓 **`Wan2.2`**，图像主抓 **`FLUX`、`Qwen-Image`（含 2.1）、`Z-Image`**；其余模型仅通过公共层自然受益，不单写特化补丁。
- **机器控制与 H20 机时红线**：按 [ADR-0002](adr/0002-machine-control-modes-and-evidence.md)，Mac M5 为 `Local Direct` 唯一编码源；RTX 5080 WSL2（`RoachDesktop-WSL`）为 `Controlled SSH Verifier`；Ascend NPU 与 H20 为 `Manual Remote`。所有 H20 目标改动须先经 Mac 单测与 5080 预验证，H20 单次冲刺控制在 2 小时以内。
- **显式不做（Non-Goals）**：
  - 通用调度器、Router 与非量化新 LLM 模型的 Day-0 适配；
  - 与 RFC-01 ~ RFC-04 主轴无关的散点修补（避免“打地鼠”式零散 PR）；
  - 缺少明确端到端净收益假设的性能扫参与微基准重复实验。

---

## 2. 全景演进依赖图

```mermaid
flowchart TD
    subgraph S0["Phase 0: 存量收口与权限破冰 (Week 1-2)"]
        P0_1["S0.1 收口既有在途 NPU/Diffusion PR 栈 (#2)"]
        P0_2["S0.2 常态化履行 3 个量化目录 CODEOWNER Review"]
        P0_3["S0.3 申请进入 CI_PERMISSIONS.json 解锁自助 run-ci"]
        P0_1 --> P0_3
        P0_2 --> P0_3
    end

    subgraph S1["RFC-01 (#9): Diffusion 流式零峰值加载与统一能力契约"]
        R1_1["R1.1 按逻辑权重完成度流式在线量化 (消除 BF16 加载 OOM)"]
        R1_2["R1.2 多组件独立在线量化与 Pinned CPU Offload 协同"]
        R1_3["R1.3 跨硬件 SM90/SM100/SM120/NPU/MPS Capability Contract 与提前校验"]
        R1_1 --> R1_2 --> R1_3
    end

    subgraph S2["RFC-02 (#10): RTX 5080 (SM120) & H20 (SM90) Diffusion 低比特全栈"]
        R2_1["R2.1 解耦 Flux3 专属逻辑, 泛化 DiT 在线/离线 NVFP4 与 MXFP4"]
        R2_2["R2.2 SM120 FP8/Sage Attention 自动路由与形状覆盖扩展"]
        R2_3["R2.3 Step-Precision Schedule x TeaCache/Cache-DiT 正交融合"]
        R2_4["R2.4 Wan2.2 / FLUX 接入 Breakable CUDA Graph"]
        R2_5["R2.5 H20 多卡 SP/FP8 压测与首批 rtx5080 / h20 认证 Cookbook"]
        R2_1 --> R2_2 --> R2_3 --> R2_4 --> R2_5
    end

    subgraph S3["RFC-03 (#11): MacBook Pro M5 (48GB) 原生生成与 Metal 算子引擎"]
        R3_1["R3.1 修复 MpsPlatform 真实显存统计与 Working Set Budget 上限"]
        R3_2["R3.2 Apple 统一内存零拷贝 Offload + 4/8-bit DiT 量化与 Cookbook"]
        R3_3["R3.3 sgl-kernel Metal 扩充 Fused RMSNorm / AdaLN-Modulate / SwiGLU"]
        R3_4["R3.4 Metal 原生 Paged Decode Attention 消除 MLX Python 逐请求拼接"]
        R3_5["R3.5 MlxAttentionKVPool 支持 8-bit/4-bit 量化 KV Cache"]
        R3_1 --> R3_2 --> R3_3 --> R3_4 --> R3_5
    end

    subgraph S4["RFC-04 (#12): Ascend NPU Diffusion 生产闭环与通信量化延伸"]
        R4_1["R4.1 Ascend Diffusion 接入 BreakableNPUGraph 分段图捕获"]
        R4_2["R4.2 Ulysses/Ring-SP All-to-All 低比特 Communication Quantization"]
        R4_3["R4.3 NPU MXFP8/MXFP4 x TeaCache/Cache-DiT x CFG-Parallel 闭环"]
        R4_4["R4.4 延伸至 SRT NPU MoE 机内/跨机 Dispatch-Combine 通信量化矩阵"]
        R4_1 --> R4_2 --> R4_3 --> R4_4
    end

    subgraph Goal["社区身份晋升节点"]
        G1["扩展跨端 CODEOWNERS (multimodal_gen loader / csrc metal)"]
        G2["核心 Merge Oncall 联合背书"]
        G3["提名晋升 sgl-project/sglang Write (Committer)"]
        G1 --> G2 --> G3
    end

    P0_3 --> R1_1
    P0_3 --> R3_1
    R1_1 --> R2_1
    R1_3 --> R4_1
    R2_5 --> G1
    R3_5 --> G1
    R4_4 --> G2
```

---

## 3. 四大核心专项总览矩阵

| 专项代号 | 专项名称（北极星目标） | 跟踪 Issue | 主力硬件 | 核心代码领地 | 解决的上游痛点 |
| --- | --- | --- | --- | --- | --- |
| **RFC-01** | **Diffusion 流式零峰值量化加载与统一能力契约** | [#9](https://github.com/TallMessiWu/sglang-forge/issues/9) | 5080 开发<br>NPU / Mac 联调 | `multimodal_gen/runtime/loader/`<br>`.../layers/quantization/` | `mxfp8_online.py` 等需全量加载 BF16 后再转换，14B+ DiT 在 16GB 卡加载期 OOM；各硬件能力校验割裂 |
| **RFC-02** | **Blackwell `SM120` & Hopper `H20` Diffusion 低比特全栈加速** | [#10](https://github.com/TallMessiWu/sglang-forge/issues/10) | **RTX 5080** 主力<br>**H20** 短时打榜 | `multimodal_gen/.../quantization/`<br>`.../attention/backends/`<br>`breakable_cuda_graph/`<br>`docs/cookbook/diffusion/` | `flux3_prims_ts.py` 与特定模型耦合；`SM120` 量化、Attention、Cache、BCG 未贯通；缺 `rtx5080` 与已验证 `h20` 配方 |
| **RFC-03** | **Apple Silicon (M5 48GB) 原生生成与 Metal 算子引擎** | [#11](https://github.com/TallMessiWu/sglang-forge/issues/11) | **MacBook Pro M5 48GB** | `multimodal_gen/.../mps.py`<br>`kernels/aot/csrc/metal/`<br>`srt/hardware_backend/mlx/` | Diffusion `mps.py` 显存统计返回 `0.0`、缺工作集上限；`csrc/metal/` 仅 1 个算子；MLX Decode 仍在 Python 循环拼接整段 KV |
| **RFC-04** | **Ascend NPU Diffusion 生产闭环与分布式通信量化** | [#12](https://github.com/TallMessiWu/sglang-forge/issues/12) | **Ascend NPU**（工作时间） | `multimodal_gen/.../npu.py`<br>`srt/.../npu/graph_runner/`<br>`srt/.../npu/moe/routing.py` | NPU Diffusion 缺 Breakable 图捕获、SP `all_to_all` 全走 BF16；SRT MoE 跨机 Dispatch 仍回退 BF16 |

---

## 4. 分专项技术规格与 PR 蓝图

### Phase 0：存量清零与 CI 权限破冰（Week 1–2）

- **S0.1 收敛现有在途 PR 栈**：按 [GitHub Issue #2](https://github.com/TallMessiWu/sglang-forge/issues/2) 收口既有 NPU/Diffusion PR，修绿门禁并合入，降低并发维护负担。
- **S0.2 常态化履行量化 `CODEOWNER` Review**：关注触及 `/python/sglang/multimodal_gen/runtime/layers/quantization/` 与 `/python/sglang/srt/layers/quantization` 的社区 PR，每周至少完成 3 次高质量跨硬件 Review（结合 5080 / Mac 实测或静态契约审查）。
- **S0.3 申请进入 `CI_PERMISSIONS.json`**：凭 3 个量化目录 Codeowner 身份及合入记录，在 Slack `#pull-request` / `#ci-cd-build-release` 联系维护者（如 `@Kangyan-Zhou` / `@Fridge003`）申请加入 `.github/CI_PERMISSIONS.json`，解锁自助 `run-ci` 与 `/tag-and-rerun-ci`。

---

### RFC-01：Diffusion 流式零峰值量化加载与统一能力契约（[#9](https://github.com/TallMessiWu/sglang-forge/issues/9)）

> **北极星目标**：12B–20B BF16 DiT（`Wan2.2` / `FLUX` / `Qwen-Image` / `Z-Image`）开启在线加载期流式量化时，加载显存峰值接近最终量化态体积，16GB 显卡不再加载期 OOM。

- **R1.1 流式逻辑权重完成度在线量化**
  - **规划标题**：`[Feat] diffusion/loader: :sparkles: Quantize online linear weights on logical parameter completion`
  - **锚点文件**：`python/sglang/multimodal_gen/runtime/loader/weight_load_plan.py`、`component_loaders/transformer_loader.py`、`layers/quantization/mxfp8_online.py`、`layers/quantization/fp8.py`
  - **验收标准（DoD）**：读取 safetensors 并在单层逻辑权重（含 `gate_up` / `qkv` 融合参数及 bias）集齐时立即触发量化并释放 BF16 源张量；16GB RTX 5080 上 14B 级 DiT 在线 FP8/MXFP8 加载显存峰值下降 **55% 以上** 且不 OOM，附 CPU/mock 释放生命周期回归测试。
- **R1.2 多组件独立在线量化与 Pin-Memory CPU Offload 协同**
  - **规划标题**：`[Feat] diffusion/loader: :sparkles: Coordinate per-component online quantization with pinned CPU offload`
  - **锚点文件**：`python/sglang/multimodal_gen/runtime/loader/component_loaders/component_loader.py`、`loader/host_spill.py`
  - **验收标准（DoD）**：支持双 Transformer（如 `Wan2.2` 高低噪双模）分阶段独立在线量化与 Text Encoder Pin-Memory Offload 协同，无跨组件驻留尖峰，附各阶段 allocator 峰值曲线。
- **R1.3 跨平台 Diffusion 量化能力描述与启动期提前校验**
  - **规划标题**：`[Refactor] diffusion/quantization: :recycle: Unify cross-platform quantization capability and early validation`
  - **锚点文件**：`python/sglang/multimodal_gen/runtime/layers/quantization/configs/base_config.py`、`runtime/platforms/interface.py`
  - **验收标准（DoD）**：在 `ServerArgs` 与模型配置解析阶段完成硬件能力（`SM90` / `SM100` / `SM120` / `NPU` / `MPS`）、通道对齐与 Attention 后端兼容性校验并给出明确拒绝信息；全平台 CPU 契约测试覆盖正反分支。

---

### RFC-02：RTX 5080 (`SM120`) & H20 (`SM90`) Diffusion 低比特全栈加速（[#10](https://github.com/TallMessiWu/sglang-forge/issues/10)）

> **北极星目标**：在 RTX 5080 打通消费级 Blackwell 低比特 DiT 全链路，并以最少 H20 机时（单次 ≤2 小时）交付多卡 FP8 高吞吐认证方案。

- **R2.1 泛化 DiT 在线/离线 NVFP4 与 MXFP4（解耦 Flux.3 专属实现）**
  - **规划标题**：`[Feat] [NVIDIA] diffusion/quantization: :sparkles: Generalize online/offline NVFP4 and MXFP4 linear across DiTs on SM100/SM120`
  - **锚点文件**：`layers/quantization/modelopt_quant.py`、抽离 `layers/quantization/flux3_prims_ts.py` 通用原语、`python/sglang/kernels/ops/diffusion/`
  - **验收标准（DoD）**：在 RTX 5080 (`SM120`) 上跑通 `Wan2.2`、`Qwen-Image-2.1`、`Z-Image` 等非 Flux.3 模型的 FP4 GEMM 与激活融合路径，附与 BF16 基线的 PSNR / LPIPS 对照。
- **R2.2 `SM120` FP8 / Sage Attention 自动选择与安全回退**
  - **规划标题**：`[Feat] [NVIDIA] diffusion/attention: :sparkles: Auto-select fp8_fa_sm120 and extend shape/mask routing on SM120`
  - **锚点文件**：`layers/attention/backends/fp8_fa_sm120_attn.py`、`layers/attention/selector.py`
  - **验收标准（DoD）**：在 `SM120` 低比特量化推理中自动路由 `fp8_fa_sm120` 或 `subblock_sparse` Sage FP8，超出 `head_dim`/mask 约束的调用平滑降级至 SDPA 无崩溃。
- **R2.3 Step-Precision Schedule 与 TeaCache / Cache-DiT 正交融合**
  - **规划标题**：`[Feat] diffusion/quantization: :zap: Orthogonalize step-precision switching with TeaCache and Cache-DiT`
  - **锚点文件**：`layers/quantization/modelopt_fp8_step_precision.py`、`runtime/cache/teacache.py`、`runtime/cache/cache_dit_integration.py`
  - **验收标准（DoD）**：打通首尾锚点步高精、中间步 FP4/FP8 量化与特征缓存跳步三者组合，在 RTX 5080 实现端到端提速 **2.0x 以上** 同时保持画质无明显劣化。
- **R2.4 量化 DiT 接入 Breakable CUDA Graph (BCG)**
  - **规划标题**：`[Perf] diffusion/bcg: :zap: Enable Breakable CUDA Graph for quantized Wan2.2 and FLUX on SM120/SM90`
  - **锚点文件**：`runtime/breakable_cuda_graph/model_padders/`、`runtime/breakable_cuda_graph/runner.py`
  - **验收标准（DoD）**：补齐主力靶标模型 padder 并验证在线 MXFP8 / NVFP4 / FP8 算子全程不产生非法断图，通过上游 BCG 数值一致性与性能门禁。
- **R2.5 RTX 5080 (16GB) 与 H20 多卡 FP8 认证 Cookbook 落地**
  - **规划标题**：`[Doc] cookbook/diffusion: :memo: Add verified RTX 5080 and H20 multi-GPU FP8 deployment recipes`
  - **锚点文件**：`docs/cookbook/diffusion/Wan/Wan2.2.mdx`、`FLUX/FLUX.mdx`、`Qwen-Image/Qwen-Image-2.1.mdx`、`Z-Image/Z-Image-Turbo.mdx` 及 `python/sglang/cli/_commands/`
  - **验收标准（DoD）**：集中 ≤2 小时 H20 机时完成 **FP8 + Ulysses/Ring-SP + Encoder Disaggregation** 多卡实测，联合 5080 单卡 16GB 数据补齐首批 `"hw": "rtx5080"` 与已验证 `"hw": "h20"` 配方。

---

### RFC-03：MacBook Pro M5 (48GB) 原生生成与 Metal 算子引擎（[#11](https://github.com/TallMessiWu/sglang-forge/issues/11)）

> **北极星目标**：从修平 MPS 内存治理破冰，一路打穿 `sgl-kernel` Metal 原生算子与 MLX Paged Attention，成为 Apple Silicon 生态核心共建者。

- **R3.1 修复 Diffusion `MpsPlatform` 真实显存统计与 Working Set Budget 保护**
  - **规划标题**：`[Fix] [Apple] diffusion/mps: :bug: Report real MPS allocated memory and cap budget by Metal recommendedMaxWorkingSetSize`
  - **锚点文件**：`python/sglang/multimodal_gen/runtime/platforms/mps.py`、`python/sglang/multimodal_gen/test/`
  - **验收标准（DoD）**：替换 `get_current_memory_usage()` 硬编码 `return 0.0` 为真实 `torch.mps.current_allocated_memory()`，按 Metal `recommendedMaxWorkingSetSize` 约束可用预算防止触发系统 swap 卡死，补齐 MPS 平台单元测试。
- **R3.2 Apple 统一内存零拷贝 Offload + DiT 量化与 48GB Mac Cookbook**
  - **规划标题**：`[Feat] [Apple] diffusion: :sparkles: Support unified-memory zero-copy offload and low-bit DiT quantization on MPS`
  - **锚点文件**：`runtime/platforms/mps.py`、`runtime/loader/`、`docs/docs/sglang-diffusion/installation.mdx`、`docs/cookbook/diffusion/`
  - **验收标准（DoD）**：消除统一内存架构下多余的 CPU 与 MPS 往返搬运开销，在 48GB M5 上跑通 `FLUX` / `Z-Image` / `Qwen-Image` / `Wan2.2` 低比特推理并产出可复现基准。
- **R3.3 扩充 `sgl-kernel` Metal AOT 融合算子库（DiT 与 LLM 共用）**
  - **规划标题**：`[Feat] [Apple] sgl-kernel/metal: :sparkles: Add fused RMSNorm and AdaLN-Modulate Metal AOT kernels`
  - **锚点文件**：`python/sglang/kernels/aot/csrc/metal/`、`python/sglang/kernels/aot/setup_metal.py`、`python/sglang/kernels/aot/python/sgl_kernel/metal.py`
  - **验收标准（DoD）**：在 `csrc/metal/` 新增高频归一化与 DiT 调制融合 Metal Shader 及 nanobind 封装，通过单测精度门禁并附 M5 算子级 A/B 提速数据，同时更新 `csrc/metal/README.md` 硬件矩阵。
- **R3.4 实现原生 Metal Paged Decode Attention（MLX 旗舰性能项）**
  - **规划标题**：`[Perf] [Apple] mlx: :zap: Implement native Metal paged decode attention over MlxAttentionKVPool`
  - **锚点文件**：`python/sglang/kernels/aot/csrc/metal/paged_decode_attn.metal`、`python/sglang/srt/hardware_backend/mlx/kv_cache/attention_wrapper.py`
  - **验收标准（DoD）**：直接按页读取 `MlxAttentionKVPool`，彻底移除 `attention_wrapper.py` Decode 路径中逐请求 Python 循环 `mx.zeros` 补零与 `mx.concatenate` 全历史 KV 拼接；在 Batch=4~16 与长上下文场景实测吞吐大幅跃升且数值对齐基线。
- **R3.5 `MlxAttentionKVPool` 支持 8-bit / 4-bit Group-Quantized KV Cache**
  - **规划标题**：`[Feat] [Apple] mlx/kv_cache: :sparkles: Support 8-bit and 4-bit group-quantized KV cache in MlxAttentionKVPool`
  - **锚点文件**：`python/sglang/srt/hardware_backend/mlx/kv_cache/attention_kv_pool.py`、`mlx/model_runner.py`
  - **验收标准（DoD）**：支持 48GB M5 运行 27B–35B 级别模型时开启 64K+ 长上下文而不触发统一内存 swap，附困惑度/Needle 精度验证。

---

### RFC-04：Ascend NPU Diffusion 生产闭环与分布式通信量化延伸（[#12](https://github.com/TallMessiWu/sglang-forge/issues/12)）

> **北极星目标**：将跨平台沉淀反哺 NPU 主阵地，完成 Ascend Diffusion 图捕获与 SP 通信量化，并向上补齐 SRT MoE 通信量化矩阵。

- **R4.1 Ascend Diffusion 接入 `BreakableNPUGraph` 分段图捕获**
  - **规划标题**：`[Perf] [NPU] diffusion: :zap: Wire BreakableNPUGraph runner for quantized DiT denoising loops`
  - **锚点文件**：`multimodal_gen/runtime/breakable_cuda_graph/`、`srt/hardware_backend/npu/graph_runner/breakable_npu_graph_backend.py`、`multimodal_gen/runtime/platforms/npu.py`
  - **验收标准（DoD）**：打通 `Wan2.2` / `Qwen-Image` 在线/离线 MXFP8 与 MXFP4 去噪主循环的 NPU 分段图捕获，降低 host 下发气泡，真机端到端耗时对比 eager 稳定下降。
- **R4.2 Diffusion Ulysses / Ring-SP `all_to_all` 低比特 Communication Quantization**
  - **规划标题**：`[Perf] [NPU] diffusion/sp: :zap: Support MXFP8/INT8 quantized All-to-All communication in Ulysses/Ring-SP`
  - **锚点文件**：`multimodal_gen/runtime/distributed/sp_shard_utils.py`、`multimodal_gen/runtime/layers/attention/backends/ascend_fa.py`（及按需 `sgl-kernel-npu` 融合打包）
  - **验收标准（DoD）**：多卡长视频序列并行中 `all_to_all` 通信载荷采用 8-bit 量化传输（通信量降约 50%），实测多卡扩展效率提升且视觉质量指标无损。
- **R4.3 NPU Diffusion 量化 × TeaCache / Cache-DiT × CFG-Parallel 闭环与文档**
  - **规划标题**：`[Feat] [NPU] diffusion: :sparkles: Enable TeaCache and Cache-DiT with MXFP quantization and CFG-parallel`
  - **锚点文件**：`multimodal_gen/runtime/cache/`、`docs/docs/hardware-platforms/ascend-npus/`
  - **验收标准（DoD）**：验证特征缓存加速、MXFP8/MXFP4 量化与多卡 CFG 并行正交无冲突，输出 Ascend 官方部署指南。
- **R4.4 补齐 SRT NPU MoE 机内/跨机通信量化矩阵**
  - **规划标题**：`[Feat] [NPU] moe/routing: :sparkles: Complete internode/intranode MXFP8, MXFP4 and HIF8 dispatch-combine communication`
  - **锚点文件**：`srt/hardware_backend/npu/moe/routing.py`、`srt/hardware_backend/npu/quantization/moe_methods.py`、`srt/layers/moe/token_dispatcher/ascend_ops.py`
  - **验收标准（DoD）**：打通 `routing.py` 预留的量化模式与跨机 normal dispatch 低比特路径（消除跨机回退 BF16 瓶颈），产出多卡 EP 吞吐提升与 GSM8K 精度基线。

---

## 5. 单人 12 周三端推进节奏与分支规范

### 5.1 12 周错峰执行节奏

| 周期 | 工作时间主线（Ascend NPU + 少量 H20） | 机动时间主线（RTX 5080 + Mac M5） | 社区治理动作（每周固定 ~2 小时） |
| --- | --- | --- | --- |
| **W1 – W2** | **S0.1**：收敛合入存量 NPU/Diffusion PR | **R3.1**：落地 Mac `mps.py` 显存统计与水位上限修复 | **S0.2 + S0.3**：申请进 `CI_PERMISSIONS.json`，开启每周 3+ 量化 PR Review |
| **W3 – W5** | **R1.3 + R4.1**：跨平台能力契约落地 NPU + Diffusion NPU 图调研 | **R1.1 + R1.2**：在 5080 攻克 Diffusion 流式零峰值加载与 Offload 协同 | 在社区 Slack `#diffusion` / `#quantization` 同步 RFC 规划对齐核心维护者 |
| **W6 – W8** | **R4.1 + R4.2**：NPU Diffusion 分段图 + SP 通信量化；**借 ≤2 小时 H20 跑 R2.5 多卡数据** | **R2.1 – R2.5**：在 5080 打穿 `SM120` NVFP4/MXFP8 + `fp8_fa_sm120` + Step-Precision + BCG + Cookbook | 遇 CI 维护模式主动认领修绿 1–2 个量化/Diffusion 测试用例 |
| **W9 – W10** | **R4.3**：NPU Diffusion 量化 × Cache × CFG 闭环与文档 | **R3.2 + R3.3**：48GB M5 Diffusion 零拷贝量化 + `sgl-kernel` Metal 融合算子库 | 提 PR 增补 `multimodal_gen/runtime/loader` 或 `csrc/metal` `CODEOWNERS` |
| **W11 – W12** | **R4.4**：SRT NPU MoE 机内/跨机通信量化补全 | **R3.4 + R3.5**：交付 Mac 旗舰级 **Metal Paged Decode Attention + 量化 KV Pool** | 汇总三端约 15 个体系化 PR 与 30+ 次 Codeowner Review，请合作 Merge Oncall 背书提名 `Write` |

### 5.2 本仓库操作约定提醒

- 本蓝图下所有新开 SGLang 修改分支，均按 [AGENTS.md](../AGENTS.md) 规则在 `sglang/` 直属目录建立独立 worktree（例如 `sglang/diff_online_quant_loader/`、`sglang/sm120_dit_nvfp4/`、`sglang/mps_mem_budget/`、`sglang/mlx_paged_attn/`），不在现有 worktree 内切换功能分支。
- 本仓库脚本按硬件子目录隔离：顶层 `llm/`、`diffusion/` 保留跨硬件通用评测、客户端工具与素材，Ascend NPU 专属启动与工具归入 `llm/npu/` 与 `diffusion/npu/`（未来对称扩展 `cuda/`、`mps/`、`mlx/`）。
