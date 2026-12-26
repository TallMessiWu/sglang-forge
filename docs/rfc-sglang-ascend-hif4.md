# RFC v4 · SGLang 在 Ascend X 上的 HiFloat4 离线量化适配

> 2026-12-26 · 设计提案，尚未向上游提交。目标机型统一写作 **Ascend X**。本文记录设计取舍和接口约束，[Spec 与验收清单 #58](https://github.com/TallMessiWu/sglang-forge/issues/58) 跟踪实施进度。尚无 X 上的单算子、整模精度或吞吐结论。

首期要让 SGLang 能直接加载一份混合精度 ModelSlim checkpoint。以 DeepSeek-V4 系列为候选，主模型的路由专家使用 W4A4 HiF4，共享专家使用 W4A8 HiF4/MXFP8 Linear，DSpark 草稿模型可在同一份权重中使用不同的量化方案。具体层表由选定的 checkpoint 决定。

**v4 的关键变化**是把 scale 当作编码数据保存，W4A4 MoE 保留 K 轴打包的权重和配套转置视图，W4A8 Linear 优先验证专用预处理。Indexer C4 与权重量化分开交付。新增格式沿用 ModelSlim、`AscendRunnerCore` 和现有算子注册机制。

## 1. 支持范围

| 阶段 | 交付目标 | 验收边界 |
| --- | --- | --- |
| Phase 0 | 确认 X 的 wheel 构建、设备识别、算子注册、数据布局和数值 | 单项探针独立记录，未验证的组合不启用 |
| P0 | W4A4 Linear 和路由专家 MoE，W4A8 Linear 和共享专家，同 checkpoint 的 DSpark | 离线 ModelSlim，BF16 分发，专家内部量化，覆盖 SiLU 和模型要求的截断 |
| 独立并行 | DeepSeek-V4 Indexer C4，支持 HiF4 与 MXFP4 缓存选项 | 保留原默认缓存。权重路径可单独验收，四项公开能力全部对齐时还须通过 C4 验收 |
| P1 候选 | W4A8 路由专家 MoE、W4A16 Linear 和 MoE | 分别核对权重导出、算子绑定、布局与真机数值 |
| P2 候选 | BF16/FP16 权重加载期在线量化 | 等在线入口和共享内核稳定后独立设计，不向离线配置混入在线选项 |

### 1.1 公开实现能说明什么

下表固定本次阅读的代码版本。四个 PR 分别提交增量，后三项使用公共接口。公开实现提供探针起点，无法代替 X 上的验证。

| vLLM Ascend 参考 | 采用的设计 | 需要在 SGLang 单独处理的部分 |
| --- | --- | --- |
| [#28345](https://github.com/vllm-project/vllm-ascend/pull/28345) · `d5d9bbc5` | 延迟解析 HiF4 dtype、动态量化与 SwiGLU 再量化 | 在 `sgl-kernel-npu` 隔离交付包与 ABI，非 HiF4 路径不加载新依赖 |
| [#28346](https://github.com/vllm-project/vllm-ascend/pull/28346) · `828a171a` | W4A4 Linear、MoE 和 DSpark 的按层分组 | 逐投影准备权重，按 w2 选择激活输出格式，检查草稿模型权重映射 |
| [#28347](https://github.com/vllm-project/vllm-ascend/pull/28347) · `dcb2b179` | C4 的 Q/K 量化、scale 布局和 QLI 模式 | 复用 SGLang 分页池，核对计算与 metadata 的配套版本，保护有效槽 0 |
| [#28348](https://github.com/vllm-project/vllm-ascend/pull/28348) · `b7a5598e` | W4A8 Linear 的权重和 scale 成对预处理、前向转置视图 | 将共享专家留在 Linear 路径，单独验证 ACLGraph 与空批 |

### 1.2 ModelSlim 严格按层路由

沿用 `quant_model_description.json` 的自动识别，用户无需手动指定 `--quantization`。在 [ModelSlimConfig](https://github.com/sgl-project/sglang/blob/9d8a164d88e85f2a8052e956be6fa121bbd9713f/python/sglang/srt/layers/quantization/modelslim/modelslim.py#L829-L1010) 内分别维护 Linear 和 MoE 的映射。

| P0 方案 | 描述文件接受的名称 | Linear | 路由专家 MoE |
| --- | --- | --- | --- |
| W4A4 HiF4 | `W4A4_HIFP4`、`W4A4_HIF4` | 计划支持 | 计划支持 |
| W4A8 HiF4/MXFP8 | `W4A8_HIFP4_MXFP8`、`W4A8_HIF4_MXFP8`、`W4A8_HIF4` | 计划支持，含共享专家 | P0 明确拒绝 |

在比较合并投影、gate/up 和 w13 的方案前，将同义名称映射到相同的方案标识。保留原始描述和层名供错误定位。真实冲突必须报错。P0 不注册 W4A16 别名，不把已声明但不支持的 HiF4 权重当作未量化权重加载。保留原有 `FLOAT` 与无关层的行为。

## 2. HiF4 数据格式

### 2.1 区分位模式和倍率

HiF4 每字节存两个 E1M2 码，每 64 个元素共享一个 32 位 `hif4_scale` 编码字。PyTorch 侧用 `torch.uint8` 和 `torch.float32` 承载数据，算子通过 `hifloat4_x2` 和 `hifloat4_scale` 标签解释这些位。单个 scale 字包含三个层次的缩放信息。[Ascend C 数据类型与 MX 量化原理，表 14、16](https://asc.gitcode.com/guide/technical_appendix/floating_point_computation/ascendc_data_type_summary.html)

| 字段 | 位数 | 每个字段覆盖范围 |
| --- | --- | --- |
| E6M2 | 1 × 8 | 整个 64 元素块的基础倍率 |
| E1_8 | 8 × 1 | 每连续 8 个元素一位 |
| E1_16 | 16 × 1 | 每连续 4 个元素一位 |

按参考编码，块内位置 `i` 的实际倍率为 `decode(E6M2) × 2^(E1_8[i//8] + E1_16[i//4])`，其中 `0 ≤ i < 64`。参考反量化先还原每个位置的倍率和对应 E1M2 码，再以 FP32 做矩阵乘。

**可复现的反例。** 对 32 字节全为 `0x44` 的一组输入，scale 字 `0x000101C0` 让前 4 个元素解码为 4，随后 4 个为 2，剩余 56 个为 1。另一个编码字 `0x7FC000C0` 以 IEEE FP32 读取会显示 NaN，按 HiF4 解码后结果全部有限。该例用 [CANN QLI 参考解码逻辑](https://gitcode.com/cann/ops-transformer/blob/917da78b422c31fc2406ad435772e558891c74cd/attention/quant_lightning_indexer_v2/tests/pytest/quant_lightning_indexer_v2_golden.py#L4389-L4457) 在 CPU 上核对，实际 checkpoint 的编码及算子结果仍需交叉验证。

因此，加载、切分、复制和专家迁移需要逐位保存编码，通过整型视图比较。禁止经 BF16 转存、对原始载体做数值归一化、套用 `_decode_fp32_mxfp_scale` 或 `prepare_w4a8_mxfp_weight`。专用预处理可能改变物理布局，应按算子约定还原逻辑顺序后验证。有限性检查只作用于解码值和计算输出。

按数据和 scale 的净载荷计算，HiF4 为 `4 + 32/64 = 4.5` bit/weight，MXFP4 为 `4 + 8/32 = 4.25` bit/weight，差约 5.9%。实际占用还受格式填充、临时缓冲与分片影响，带宽和吞吐需要另外测量。

### 2.2 checkpoint 与分片

下文 `E` 为本地专家数，`M` 为 token 行数，`K`、`N` 分别为 TP 分片后逻辑输入和输出维度。权重沿 K 成对打包，低半字节存偶数位置，高半字节存奇数位置。

| 对象 | 原始 W，uint8 | 原始 S，float32 载体 | W4A4 算子看到的 W 和 S |
| --- | --- | --- | --- |
| Linear | `[N,K/2]` | `[N,K/64]` | `[K/2,N]` 与 `[K/64,N,1]` |
| MoE 的 w13 或 w2 | `[E,N,K/2]` | `[E,N,K/64]` | `[E,K/2,N]` 与 `[E,K/64,N,1]` |

P0 要求权重的局部 K 和分片起点按 64 对齐，避免两个 rank 共享未处理的尾块。该约束属于首期加载策略。即使某个算子可接受 `ceil(K/64)`，单独向上取整也不能保证分片起点正确。w13 按隐藏维检查 K，w2 按切分后的中间维检查 K。两者均须在创建参数时验证。

Linear 沿用 `ModelWeightParameter` 和 `GroupQuantScaleParameter`。MoE 使用现有的[分块加载约定](https://github.com/sgl-project/sglang/blob/9d8a164d88e85f2a8052e956be6fa121bbd9713f/python/sglang/srt/layers/quantization/modelslim/schemes/modelslim_w4a4_mxfp4_moe.py#L44-L79)，为 w13、w2 保留 `weight_loader` 等属性，并为分块 scale 设置 `quant_method=FusedMoeWeightScaleSupported.BLOCK.value`。只声明参数类型会在专家 loader 读取 `quant_method` 时失败。

## 3. 两个仓库的职责

沿用 [量化路线图 #31783](https://github.com/sgl-project/sglang/issues/31783) 的 `Config → Method → Scheme → Kernel` 分层，并遵循 [跨代适配 #35709](https://github.com/sgl-project/sglang/issues/35709)、[MXFP 能力跟踪 #34559](https://github.com/sgl-project/sglang/issues/34559) 和 [MoE 路线图 #50795](https://github.com/sgl-project/sglang/issues/50795)。单算子 provider 和 ABI 归 `sgl-kernel-npu`，跨算子的 dtype、布局、元数据和调度归 SGLang。复用现有设备抽象，不另建量化专用设备层。

| 归属 | 计划修改点 | 责任 |
| --- | --- | --- |
| `sgl-kernel-npu` | 构建入口、设备识别、注册表与依赖配置 | 能在 X 上构建和加载，按目标能力选择实现 |
| `sgl-kernel-npu` | `operators/quant`、`operators/activation`、权重预处理接口 | 封装动态量化、SwiGLU 再量化及所需预处理，隐藏版本差异 |
| SGLang | `layers/quantization/modelslim/modelslim.py` 和 `schemes/modelslim_hif4*.py` | 别名、层型路由、参数和分片约束。Linear 与 MoE 各自复用同一套创建逻辑 |
| SGLang | `hardware_backend/npu/quantization/hif4_linear.py` 和 `hif4_moe.py` | 权重准备、空批、矩阵乘与 GMM 调用 |
| SGLang | `hardware_backend/npu/moe`、`layers/moe/moe_runner/ascend.py` | 输入量化、激活与 scale 传递、分发精度及融合选择 |

### 3.1 设备与算子依赖

首先核对 X 的架构识别、[根目录构建入口](https://github.com/sgl-project/sgl-kernel-npu/blob/faa2b86ed221366f5fcc837f951253b370178683/setup.py#L23-L38) 的 `--arch-version`、target provider、第三方构建配置和运行时 `Generation` 注册。注册表在导入时识别硬件。现有 [dynamic_mx_quant](https://github.com/sgl-project/sgl-kernel-npu/blob/faa2b86ed221366f5fcc837f951253b370178683/python/sgl_kernel_npu/sgl_kernel_npu/operators/quant/dynamic_mx_quant.py#L12-L35) 有代际限制，复用前必须在 X 上查到可用实现。若缺少目标支持，先补齐构建与注册，再交付依赖它的算子。

- 以匹配 CANN 9.3.0 的交付栈为探针起点，核对 `torch_npu`、op-plugin、`cann_ops_nn` 和 wheel 的具体版本。记录实际 schema、返回个数、shape、stride 及 dtype。版本号或同名符号存在都不足以证明支持。
- W4A4 依赖 `torch.ops.cann_ops_nn.dynamic_hi_f4_quant`。融合激活候选使用 `torch.ops.cann_ops_nn.swiglu_hi_f4_quant`，单独核对 `scale_alg` 等签名。缺少匹配的交付接口时停止对应路径，不调用 ABI 未确认的替代接口。
- SGLang 侧延迟解析 dtype 和 NPU 依赖。无 NPU 的导入、非 HiF4 配置解析和旧格式推理不应访问这些符号。加载时验证所选路径，错误须指出层、方案与缺少的能力。在图捕获前完成初始化。

## 4. P0 执行路径

### 4.1 两类 Linear 与 W4A4 MoE 的参数差异

两类 Linear 接收原始 `[M,K]` 或 `[B,S,K]` 浮点激活。展平前导维后在本层动态量化，输出分别恢复为 `[M,N]`、`[B,S,N]`，保留输入浮点 dtype。空批按逻辑 N 返回，避免从物理打包维推断宽度。

| 路径 | 激活和激活 scale | 矩阵算子接口 | bias |
| --- | --- | --- | --- |
| W4A4 Linear | HiF4 打包数据和 `[M,K/64,1]` 编码字 | `npu_quant_matmul`，传 `pertoken_scale`、`pertoken_scale_dtype` 和 `group_sizes=[1,1,64]` | 单独验证无 bias 和 FP32 bias |
| W4A4 MoE | 本地 HiF4 量化，scale 末维为 1 | `npu_grouped_matmul`，传 `scale=[...]`、`per_token_scale=[...]`、`scale_dtype`、`per_token_scale_dtype`、`group_list` 和 `group_list_type`，省略 `group_sizes` | 拒绝 |
| W4A8 Linear | MXFP8 E4M3，E8M0 scale 每 32 个元素一个 | `npu_quant_matmul`，传 `pertoken_scale` 和 E8M0 的 `pertoken_scale_dtype`，省略 `group_sizes` | 只接受 `bias=None` |

权重侧都使用 HiF4 数据和 scale 标签。W4A4 的激活侧也使用这两个标签。Linear 与 GMM 使用不同的关键字，SGLang 的 [GroupedMatmul](https://github.com/sgl-project/sglang/blob/9d8a164d88e85f2a8052e956be6fa121bbd9713f/python/sglang/srt/hardware_backend/npu/moe/matmul.py#L23-L50) 会直接透传额外参数。对照[公开 op-plugin 签名](https://gitcode.com/Ascend/op-plugin/blob/14affb1bd39e43902f7d480f1282bd3d2076f993/op_plugin/config/op_plugin_functions.yaml#L6448)和现场的 `torch.ops.npu.npu_grouped_matmul.default._schema`，避免把 Linear 参数带入 GMM。

### 4.2 W4A4 的权重与激活

1. **转置视图。** Linear 和 MoE 都保留 checkpoint 的 K 轴打包数据，同时转置 W 与 S，给 S 增加尾维 1。MoE 采用 `W.transpose(1,2)` 和 `S.transpose(1,2).unsqueeze(-1)`，向 `GroupedMatmul` 传 `transposed=True`，避免二次转置。验证两者 stride，不调用会重新分配的连续化操作。
2. **分发与 GMM1。** 输入投影 w13 设置 BF16 分发，w2 不覆盖该设置。检查收到的 token 无通信量化 scale，按分发器给出的专家分组，在本地动态量化并执行 gate/up 投影。沿用输入的计数或前缀和语义。空专家、零接收 rank 和图填充行都须覆盖，零接收 rank 仍参与必要的集合通信。
3. **SiLU 与再量化。** 用浮点 SwiGLU 后动态量化作对照，验证交付的 `swiglu_hi_f4_quant`。融合范围仅含激活与再量化，GMM1 独立执行。用超限输入区分 SiLU 前后截断，核验 gate/up 顺序、`swiglu_mode`、`swiglu_limit` 关闭和正值两种情况、舍入及 scale。两条路径分别验收，不能假定模式编号就能证明数值等价。
4. **GMM2 与 combine。** [AscendRunnerCore](https://github.com/sgl-project/sglang/blob/9d8a164d88e85f2a8052e956be6fa121bbd9713f/python/sglang/srt/layers/moe/moe_runner/ascend.py#L381-L438) 将激活与配套 scale 一起传给 w2。浮点路径在进入 GMM2 前量化一次，融合路径直接消费已量化结果。按原始计算精度输出，检查 combine 未启用低比特压缩。

K 轴打包的转置视图无需 K→N 重排或通用的偶数 N 限制。[GMM 的转置与非转置 N=63 对照用例](https://gitcode.com/cann/ops-transformer/blob/b015b7b397db54d2a4c66367a359a5c85acb2576/gmm/grouped_matmul/tests/ut/op_api/test_aclnn_grouped_matmul.csv#L394-L397) 可用于设计探针。如特定版本需要 N 轴打包，必须单独验证配套 scale 排列和反量化后的输出。仅做半字节重排往返无法证明正确。SiTU、GELU 和自定义激活参数在单独验证前拒绝。

### 4.3 W4A8 Linear 和共享专家

优先验证 `npu_weight_quant_preprocess(..., k_group_size=-1)`。加载时传入成对的 `[K/2,N]` 权重和 `[K/64,N,1]` scale 视图。这里的 `-1` 是预处理接口的参数，checkpoint 中 HiF4 权重仍按 64 分组。按返回布局保存连续参数，逐层记录 `x2_trans`，在前向中按需同时恢复两组转置视图。激活调用 `dynamic_mx_quant`，核对所选 scale 算法。

[公开 op-plugin 的预处理实现](https://gitcode.com/Ascend/op-plugin/blob/14affb1bd39e43902f7d480f1282bd3d2076f993/op_plugin/ops/opapi/WeightQuantPreprocessKernelNpuOpApi.cpp#L581-L698) 中尚未列出该组合，需在目标交付包上实际调用。普通 `format_cast` 只作对照。仅观察到 `FRACTAL_NZ` 不能证明权重和 scale 已正确预处理。若禁用了必要的 NZ 格式或当前 provider 无法处理该组合，加载时拒绝并给出原因，禁止静默退回 ND。

共享专家和路由专家若使用不同方案，建层前关闭不兼容的共享专家融合。显式强制融合时应报告冲突。避免把 W4A8 共享专家作为 W4A4 或 MXFP4 路由专家的附加槽加载。

### 4.4 混合投影与通信保护

层间混合精度和同一 MoE 中的混合投影分别验收。对每对 w13/w2 核对生产者输出与消费者输入，未验证的组合在建层时拒绝。

| 组合 | 风险与处理 |
| --- | --- |
| w13 使用 MX，w2 使用 HiF4 | 禁用会直接产出 MX 激活的 GMM1 融合，改用匹配 HiF4 的激活与再量化 |
| w13 使用 HiF4，w2 使用 MXFP8 | 现有 [MXFP8 kernel](https://github.com/sgl-project/sglang/blob/9d8a164d88e85f2a8052e956be6fa121bbd9713f/python/sglang/srt/hardware_backend/npu/quantization/moe_methods.py#L1520-L1547) 仅为 w13 自动补量化。普通 SiLU 产生浮点数据和空 scale 时，必须先提供 MXFP8 数据和 scale 才能交给 w2 |

对 HiF4 MoE，须在首次分发前拒绝 `ascend_fuseep`、`ascend_ops` 的 `fused_op` 及强制非 BF16 的 DeepEP 分发。原因是 [FuseEP](https://github.com/sgl-project/sglang/blob/9d8a164d88e85f2a8052e956be6fa121bbd9713f/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L2011-L2021) 和 [MegaMoE](https://github.com/sgl-project/sglang/blob/9d8a164d88e85f2a8052e956be6fa121bbd9713f/python/sglang/srt/layers/moe/moe_runner/ascend.py#L356-L360) 可能绕过常规投影，单在 `kernel.apply()` 检查无法拦截。

### 4.5 DSpark 与权重生命周期

复用 [ModelSlim 的草稿键映射](https://github.com/sgl-project/sglang/blob/9d8a164d88e85f2a8052e956be6fa121bbd9713f/python/sglang/srt/layers/quantization/modelslim/modelslim.py#L257-L275)。按 `mtp.*` 到 `stages.*` 核对描述、实际权重和 scale，明确词嵌入与输出头由哪个模型提供。显式的逐层配置优先。对顶层 `group_size` 为 32、64 和缺失三种情况，都要保持 HiF4 权重块 64、MX 权重块 32，草稿加载不得改写主模型配置。

ModelSlim 依次准备 w13 和 w2。按投影记录是否完成转换，每组仅变换一次。保持 `Parameter` 和 `weight_loader` 身份，并在 ACLGraph 捕获前完成所有会分配存储的操作。仅保持对象身份无法保证底层地址不变，重放时另查 `data_ptr()`。对 [EPLB](https://github.com/sgl-project/sglang/blob/9d8a164d88e85f2a8052e956be6fa121bbd9713f/python/sglang/srt/hardware_backend/npu/eplb.py#L238-L309) 检查专家轴在最外层、专家内部致密、`storage_offset()==0` 和物理字节数，按专家编号验证迁移前后的位模式。

## 5. DeepSeek-V4 Indexer C4 独立适配

由显式缓存选项决定格式，保持现有默认行为和主 Attention KV 缓存。配置必须贯穿 [NPU 缓存布局](https://github.com/sgl-project/sglang/blob/9d8a164d88e85f2a8052e956be6fa121bbd9713f/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_kv_layout.py#L137-L152)、分页预算、K 和 scale 写入、Q 量化、metadata、top-k 与跨节点传输。即使在 forward 上下文外构造 metadata，计算和存储也必须选择相同格式。

| 格式 | Quant Lightning Indexer V2 模式 | D=128 时每行数据 | 每行 scale | 合计 |
| --- | --- | --- | --- | --- |
| HiF4 | 6 | 64 B | 两个 32 位编码字 | 72 B |
| MXFP4 | 5 | 64 B | 四个 E8M0 字节 | 68 B |

**先确认实际打包的算子。** 所查 [CANN 9.3.0 构建配置](https://github.com/sgl-project/sgl-kernel-npu/blob/faa2b86ed221366f5fcc837f951253b370178683/third_party/profiles/cann-9.3.0/ops_transformer_dsv4.json#L1-L18) 仍固定旧快照。该快照的 [QLI 计算](https://gitcode.com/cann/ops-transformer/blob/3baf8ac0eba25fa464260a43bab8d5bac1fefb8a/attention/quant_lightning_indexer_v2/op_host/checkers/qliv2_variant_checker.cpp#L40-L46) 和 [metadata](https://gitcode.com/cann/ops-transformer/blob/3baf8ac0eba25fa464260a43bab8d5bac1fefb8a/attention/quant_lightning_indexer_v2_metadata/op_host/quant_lightning_indexer_v2_metadata_check.h#L224-L234) 都拒绝 mode 6。须成对选择兼容的实现，检查 metadata 长度、签名、返回数量及实际 top-k 结果。若使用 `IndexerQuantCache`，HiF4 写入模式是 4。V4.1 的 DSL 也有独立编号，逐接口核验。

**保护有效槽 0。** SGLang 的 [target verify 路径](https://github.com/sgl-project/sglang/blob/9d8a164d88e85f2a8052e956be6fa121bbd9713f/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L800-L845) 中，部分场景以 `-1` 标识 PAD，槽 0 可以存放真实数据。设备端跳过负槽或写专用空槽。用 `[-1,-1]`、`[-1,3]`、`[0,-1]` 分别检查无有效写入、仅更新槽 3 和仅更新槽 0。回归空批、图重放、跨页、分步写入、默认缓存和多节点传输。

## 6. 验证与交付顺序

### 6.1 复核证据和待验证项

以下仅为设计复核的 CPU 与模拟结果，不代表已实现 HiF4 推理。

- 使用三组 `(E,N,K)`，分别为 `(1,96,64)`、`(3,128,192)`、`(2,127,128)`。转置视图保持原始地址，通过 EPLB 的内维致密性与专家步长检查。模拟的 GMM 收到了配对视图。实际硬件还需检查算子接受范围、格式与跨卡迁移。
- 抽取现有专家加载函数，在模拟环境中复现了缺少分块属性时的错误。设置该属性后，TP=2、rank=1 的 w1、w3 和 w2 测试分片逐位保持 scale。正式用例应从 `ModelSlimConfig` 驱动实际 loader，覆盖每个 rank 和分片复原。
- 按参考 scatter 规则模拟首行 PAD 或全 PAD，重定向到 0 会覆盖预填数据。正式硬件用例应在 ACLGraph 重放后逐位比对所有有效行。

### 6.2 验收矩阵

| 层次 | 最小检查集 |
| --- | --- |
| 主机单测 | 别名与真实冲突、双向混合投影、分片和编码字、拒绝路径、空批、2D/3D、图捕获前的幂等准备、既有 MX 与浮点路径 |
| X 单算子 | 固定软件版本和实际 schema。K=256 时每行 4 个 HiF4 scale 字。分别验证 W4A4 Linear、GMM1、激活、GMM2 和 W4A8 Linear。用 K=192 及不同 `x2_trans` 状态检查 NZ 和空批 |
| X 服务 | 固定真实分层量化表，覆盖加载、预热、prefill、多轮 decode、eager 和 ACLGraph。标准分发采用 TP≥2、EP=1。专家分片用 EP≥2，分别测试 DeepEP 与非融合 `ascend_ops` |
| X 草稿与多卡 | DSpark 开关前后贪心输出一致，记录接受率及回退。EPLB 迁移前后与关闭迁移的同配置比较 |
| X 缓存 | 两种 C4 格式独立和默认缓存对照。对比解码参考 top-k，检查分页开销、有效槽及跨节点传输 |

拟定门槛为解码值与计算输出全部有限，矩阵乘对独立解码后的 FP32 参考余弦相似度 ≥0.99，BF16 eager 与 ACLGraph 最大绝对差 ≤0.01。服务贪心序列保持一致，任务准确率相对同模型 BF16 基线下降 ≤1.0 个百分点。具体 checkpoint、GSM8K 或 MMLU 等评测集、样本规模与最终容差需在正式验收前确定。精度、吞吐和显存分别报告，缺少同环境测量时不推断性能收益。

### 6.3 交付依赖与回退

1. Phase 0 先核对平台与交付栈。分别报告通过、失败或未验证，按实际依赖决定可启用的路径。
2. P0 优先打通 W4A4 Linear 与 MoE，再接入 W4A8 Linear 和同 checkpoint 的 DSpark。两仓分别交付各自的算子和运行时改动。已有内核与注册满足要求的部分可独立推进。
3. C4 并行推进，先解决 QLI 配套依赖，再集成可选缓存。关闭 C4 后恢复原默认路径。若 wheel 缺少某条路径所需接口，只阻止依赖该能力的配置，禁止静默降级。
4. P1 再评估 W4A8 路由专家与 W4A16 Linear/MoE。MoE 验证转置 NZ 权重、HiF4 `antiquant_scale` 标签及 A8 四维、A16 三维 scale。N、K 对齐规则随版本而变，按目标绑定核对，支持逐专家计数时不额外做前缀和。不要向 GMM 传入未声明的 `antiquant_scale_dtype` 或 `antiquant_group_size`。W4A16 Linear 单独验证 `weight_quant_batchmatmul`。
5. P2 在在线量化入口可用后复用已验证的内核，独立评估加载峰值和未对齐层策略。通信量化、RL 热重载、Diffusion、主 Attention 低比特 KV 缓存和通用量化框架改造均不在首期范围内。
