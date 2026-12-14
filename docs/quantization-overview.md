# Ascend MXFP 量化概览

本文维护格式、入口与源码定位；**实现存在不等于所有硬件/并行配置已验收**。当前 PR 与验收跟踪统一见 [GitHub Issue #2](https://github.com/TallMessiWu/sglang-forge/issues/2)，worktree 与归档约定见 [分支与归档](branches.md)。

## 格式与来源

| 路径 | 在线入口（原始 BF16/FP16） | 离线来源 | 关键区别 |
| --- | --- | --- | --- |
| SRT W8A8 MXFP8 | `--quantization mxfp8` | ModelSlim 描述自动选择 scheme | FP8 payload、UE8M0 block scale；partial-scale/TP 边界需处理 |
| SRT W4A8 MXFP | `--quantization mxfp_w4a8` | ModelSlim W4A8 MXFP4 | FP4 权重、动态 FP8 activation；不同于 INT4 W4A8 |
| SRT W4A4 MXFP | `--quantization mxfp4` | ModelSlim W4A4 MXFP4 | Dense 在线双级与 MoE 单级不能混为一种 scale 契约 |
| Diffusion MXFP8 | `--quantization mxfp8` | ModelSlim MXFP8 | Linear 与 MXFP8 attention 独立选择；attention 需实际日志确认 |
| Diffusion MXFP4 | `--quantization mxfp4_npu` | ModelSlim 导出描述 | 以具体 exporter 的单级/双级格式为准，不按位宽猜 scale |

- 在线权重在初始化期间准备：通常在 post-load；当前在线 W4A8（`#43739`）与在线 MoE W4A4（`#32602`）还在逻辑权重加载完成时立即量化、释放浮点 backing。**推理时动态量化的是 activation，不是重新量化 checkpoint。**
- 离线通常不必显式传 `--quantization modelslim`；由 `quant_model_description.json` 检测。packed FP4 为 `uint8 [out,in/2]`，不二次打包。
- Qwen3/Qwen3.5 复用底层 Linear/MoE 方法；专家、attention、共享 MLP、视觉塔的实际精度应按各自配置报告，不能简称“全模型 W4”。
- 具体 NPU API、CANN/torch_npu、kernel wheel/target 和 TP 后 shape 决定支持范围；不提供脱离版本的最低版本或整代际通用保证。

## 分层与源码入口

以下路径相对**选定 worktree 的 `python/sglang/`**。不同 PR 的新增文件不一定已在 main，先检查实际路径，不使用旧 `sglang/python/` 假设。

| 职责 | 入口 |
| --- | --- |
| CLI/config 与注册 | `srt/server_args.py`、`srt/layers/quantization/__init__.py` |
| 在线 W4A8 / W4A4 配置 | `srt/layers/quantization/npu_mxfp4.py`、`npu_mxfp4_w4a4.py` |
| NPU Linear/MoE 执行 | `srt/hardware_backend/npu/quantization/linear_method_npu.py`、`moe_methods.py` |
| 在线 MoE 与完成度 loader | 同目录 `online_moe_methods.py`、`online_weight_loader.py` |
| ModelSlim 检测、参数和 loader | `srt/layers/quantization/modelslim/modelslim.py`、`schemes/` |
| MoE dispatch / runner | `srt/layers/moe/token_dispatcher/ascend_ops.py`、`moe_runner/ascend.py`；具体分支可能仍有旧接口 |
| Diffusion configs / schemes | `multimodal_gen/runtime/layers/quantization/` 下 `mxfp8_online.py`、`mxfp4_npu.py`、`modelslim_mxfp*_scheme.py` |
| Diffusion attention | `multimodal_gen/runtime/layers/attention/`；解析 selector/resolver 及实际 backend |
| 代际契约 | 独立 kernel 构建期 provider；跨组件表示按需用 `srt/hardware_backend/npu/device_op.py` |

公共执行只消费 prepared tensors；在线量化与离线加载保留各自参数、metadata 和生命周期。不要为去重而合并不兼容的表示。G2 的公共执行与能力试点分别在发布 PR 中，不当作已合入 main 的功能。

## 必须核对的边界

1. MXFP8 block=32、pair=2；奇数 block 需 pad，TP scale 起点按全局 K offset 算。K=4304 的 135 个 block 不能直接 pair reshape。
2. 在线 W4A8 对齐失败的视觉 fc2 保留 BF16，不宣称全视觉 W4A8。
3. 异构 gate/up 的 Dense loader 与 MoE fused expert loader 是两种问题；不得只改 JSON 让描述匹配。
4. weight/scale transpose、ND/NZ、L0/L1、COUNT/CUMSUM 与输出 dtype 都属于 API 契约；不要从 rank 或方法名猜布局。
5. CPU importability、加载完成、真实 NPU 数值、graph replay 与 serving 性能分别验证。详见 [已知陷阱](known-pitfalls.md)。

## 上游架构 RFC 与路线图索引

以下为 `sgl-project/sglang` 量化与 Ascend 架构设计的核心上游 Issue（仅记录长期架构约定与职责边界，实时状态与在途 PR 以 GitHub 当前页面为准）：

| Issue | 标题 | 作者 | 核心架构约定与用途 |
| --- | --- | --- | --- |
| [`#14424`](https://github.com/sgl-project/sglang/issues/14424) | `[NPU] [Roadmap] NPU quantization 2026 Q2 Roadmap` | `@OrangeRedeng` | 早期 NPU 量化重构路线图：解耦权重加载/量化框架（ModelSlim 等）与推理 Kernel，确立 ModelSlim 自动配置检测。 |
| [`#21584`](https://github.com/sgl-project/sglang/issues/21584) | `[RFC][NPU] Ascend NPU A5 Support for MXFP8/MXFP4 Quantization` | `@YChange01` | Ascend A5 MXFP8/MXFP4 分阶段 RFC，定义 Diffusion / LLM（Dense & MoE）/ VLM 的 W8A8、W4A8、W4A4 覆盖蓝图。 |
| [`#31783`](https://github.com/sgl-project/sglang/issues/31783) | `[Roadmap] Quantization 2026 H2` | `@OrangeRedeng` | 社区统一量化分层 **`Config → Method → Scheme → Kernel`**（整合 `#14424`/`#21584`）；明确 `--quantization` 用于离线预量化、`--online-quantization` 用于运行时在线量化，统一 `process_weights_after_loading` 与 RL 权重更新契约。 |
| [`#34559`](https://github.com/sgl-project/sglang/issues/34559) | `[NPU][Tracking] Ascend A5 MXFP8/MXFP4 Capability and Model Coverage` | `@wangyao-i` | 沿用 `#31783` 与 `#35709`，明确**不新造 `AscendQuantOps` 框架、不新造第二套量化专用 `DeviceOperator`**；将 KV/Indexer 缓存与 Linear/MoE 量化解耦，要求新模型优先复用现有 Scheme/Kernel。 |
| [`#35709`](https://github.com/sgl-project/sglang/issues/35709) | `[RFC][NPU] Ascend Cross-Generation Device Adaptation` | `@wangyao-i` | Ascend 跨代际双层适配模型：单算子与 provider/ABI 差异收口在 `sgl-kernel-npu`（构建期 target wheel / 稳定 API，禁静默回退）；跨算子运行时 dtype/layout/metadata 契约规划归 SGLang `DeviceOperator`，禁止在业务代码写运行时代际分支。 |
| [`#50795`](https://github.com/sgl-project/sglang/issues/50795) | `[NPU] [Roadmap] Ascend MoE 2026 Roadmap` | `@OrangeRedeng` | Ascend MoE 演进路线图：沿用 `AscendRunnerCore`（routing / quant / matmul / activation / finalize 解耦）、per-projection 混合量化、格式无关 NPU EPLB（`#47574` / `#49701`）、共享专家与 MegaMoE/融合核验收口径。 |

## 参考来源

- LLM 优先对照 `vllm-ascend/vllm_ascend/quantization/`，Diffusion 优先 `MindIE-SD/mindiesd/`；CANN 底层算子实现与硬件约束（Attention、GMM、MoE、MC2 等）可对照 `ops-transformer/`。
- 离线格式以当前 `msmodelslim/` exporter 和真实 checkpoint 描述为准；历史量化描述样例已从工作区移除，按需从 Git 取回，不作为完整模型配置。
- [双级量化 API 摘录](npu-api/)用于理解 shape，不能替代安装版本的签名/硬件验证。
- 普通运行见 [LLM](../llm/README.md)、[Diffusion](../diffusion/README.md)；不要把旧诊断补丁作为启动前置。
