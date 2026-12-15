# SGLang Forge

跨硬件（Ascend NPU / NVIDIA GPU / Apple Silicon）SGLang 量化、Diffusion 与原生算子研发及评测工作台的统一领域词汇表。提案、Issue 与测试命名统一沿用下表术语（不漂移到 `_Avoid_` 同义词）；若方案与 `docs/adr/` 现有 ADR 冲突，须显式标出 `_Contradicts ADR-xxxx (...)_` 而非静默覆盖。

## Language

**Runtime Weight Quantization（运行时权重量化）**:
在服务启动或权重加载阶段于内存中将模型权重转换为低比特执行格式的过程，涵盖流式的 **Online Load Quantization** 与加载后整层转换。
_Avoid_: 笼统称“在线量化”、与 **Dynamic Activation Quantization** 混称

**Online Load Quantization（加载期流式量化）**:
从全精度权重加载时，在单层逻辑参数集齐瞬间转为低比特并释放源缓冲的过程，是 **Runtime Weight Quantization** 的流式形态。
_Avoid_: post-load 量化、笼统称“在线量化”

**Online Requantization（在线重转换）**:
在加载阶段将 **Offline Quantized Checkpoint** 重新量化为另一种低比特执行格式的 **Runtime Weight Quantization** 形态。
_Avoid_: 二次量化、隐式覆盖离线格式

**Dynamic Activation Quantization（推理期动态激活量化）**:
前向推理过程中按 token 或 block 实时量化激活张量的过程。
_Avoid_: 笼统称“在线量化”

**Offline Quantized Checkpoint（离线预量化权重）**:
磁盘上已按低比特与量化元数据序列化的模型产物，涵盖 ModelSlim、ModelOpt、GGUF、compressed-tensors 与 MLX 预量化等格式。
_Avoid_: 仅用“ModelSlim 权重”代指全部离线量化

**Step-Precision Schedule（步级混精调度）**:
Diffusion 去噪过程中按时间步切换不同计算精度的策略，通常在首尾锚点步保留高精度、中间步采用低比特。
_Avoid_: 动态量化

**Capability Contract（硬件能力契约）**:
在启动或配置解析期显式声明硬件与算子对格式、对齐与后端的合法组合，并提前拒绝非法配置的约束。
_Avoid_: 散装 `is_npu` / `is_sm120` 分支

**Working Set Budget（统一内存工作集预算）**:
Apple Silicon 统一内存架构下，Metal 推荐的安全 GPU 可驻留内存上限，而非系统物理 RAM 总量。
_Avoid_: 显存总量、系统总内存（用于 Apple Silicon）

**Communication Quantization（分布式通信量化）**:
在多卡集合通信（如序列并行 `all_to_all`、MoE Dispatch/Combine 或跨节点 KV 传输）前将通信载荷压缩为低比特以降低带宽开销的机制。
_Avoid_: 传输压缩

**Verification Tier（证据分级）**:
按静态/CPU Mock、单算子硬件探针、端到端功能、数值精度、端到端性能分层记录验证结论的准则，低级别证据不外推为高级别通过。
_Avoid_: 笼统写“测试通过”

**Machine Control Mode（机器控制模式）**:
按主机划分执行权限的三档边界：`Local Direct`（Mac M5 本机直编直跑）、`Controlled SSH Verifier`（RTX 5080 WSL2 受控只读与拉分支验证，不直接改源码）、`Manual Remote`（Ascend NPU 与 H20 由人工控机执行并回传日志）。
_Avoid_: 泛称“远端机器”
