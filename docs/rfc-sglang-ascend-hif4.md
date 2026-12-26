# RFC v4.1 · SGLang 在 Ascend X 上的 HiFloat4 离线量化适配

> 2026-12-26 · 设计提案，尚未向上游提交。目标机型统一写作 **Ascend X**。本文记录设计取舍和接口约束，[Spec 与验收清单 #58](https://github.com/TallMessiWu/sglang-forge/issues/58) 跟踪实施进度。尚无 X 上的单算子、整模精度或吞吐结论。

首期要让 SGLang 能直接加载一份混合精度 ModelSlim checkpoint。以 DeepSeek-V4 系列为候选，主模型的路由专家使用 W4A4 HiF4，共享专家使用 W4A8 HiF4/MXFP8 Linear，DSpark 草稿模型可在同一份权重中使用不同的量化方案。具体层表由选定的 checkpoint 决定。

**v4.1 修订重点**　从模型识别到实际权重加载使用同一份逐层配置，校验每组专家和 DSpark 草稿参数，在首次通信前统一校验分发方式与 bias。验收同时检查数值方向与幅值，并把 C4 的缓存布局、算子视图及图回放分别列出。

## 1. 支持范围

| 阶段 | 交付目标 | 验收边界 |
| --- | --- | --- |
| Phase 0 | 确认 X 的 wheel 构建、设备识别、算子注册、数据布局和数值 | 单项探针独立记录，未验证的组合不启用 |
| P0 | W4A4 Linear 和路由专家 MoE，W4A8 Linear 和共享专家，同 checkpoint 的 DSpark | 离线 ModelSlim，BF16 分发，专家内部量化，覆盖 SiLU 和模型要求的截断 |
| 独立并行 | DeepSeek-V4 Indexer C4，支持 HiF4 与 MXFP4 缓存选项 | 保留原默认缓存。权重路径可单独验收，四项公开能力全部对齐时还须通过 C4 验收 |
| P1 候选 | W4A8 路由专家 MoE、W4A16 Linear 和 MoE | 分别核对权重导出、算子绑定、布局与真机数值 |
| P2 候选 | BF16/FP16 权重加载期在线量化 | 等在线入口和共享内核稳定后独立设计，不向离线配置混入在线选项 |

### 1.1 vLLM Ascend 的四个参考 PR

四个公开 PR 提供代码和测试参考，后三项共用第一项的接口。适配时需要区分参考实现的输入限制、SGLang 自身的接入条件和本提案的验收要求。下表最后一列是 SGLang 要完成的工作。

| 参考 PR | 采用的设计 | 需要在 SGLang 单独处理的部分 |
| --- | --- | --- |
| [HiF4 公共接口 #28345](https://github.com/vllm-project/vllm-ascend/pull/28345) | 延迟解析 HiF4 dtype，封装动态量化与 SwiGLU 再量化 | 在 `sgl-kernel-npu` 隔离交付包与 ABI，非 HiF4 路径不加载新依赖 |
| [W4A4 与 DSpark #28346](https://github.com/vllm-project/vllm-ascend/pull/28346) | W4A4 Linear、MoE 和 DSpark 的按层分组 | 校验每个专家的分片，按 w2 选择激活输出，确认草稿的方案、截断和词表 |
| [Indexer C4 #28347](https://github.com/vllm-project/vllm-ascend/pull/28347) | C4 的 Q/K 量化、scale 布局和 QLI 模式 | 按实际分页池保护有效槽 0，区分写入、缓存和 QLI 读取格式 |
| [W4A8 Linear #28348](https://github.com/vllm-project/vllm-ascend/pull/28348) | W4A8 Linear 的权重和 scale 成对预处理、前向转置视图 | 保留独立共享专家，所有 TP rank 在前向前检查 bias，验证 MXFP8 激活 scale |

### 1.2 ModelSlim 严格按层路由

用户给出带有 `quant_model_description.json` 的本地 ModelSlim checkpoint 目录时，无需指定 `--quantization`。自动识别、构造 `ModelSlimConfig` 和实际建层须读取同一份有效层表。

| P0 方案 | 描述文件接受的名称 | Linear | 路由专家 MoE |
| --- | --- | --- | --- |
| W4A4 HiF4 | `W4A4_HIFP4`、`W4A4_HIF4` | 计划支持 | 计划支持 |
| W4A8 HiF4/MXFP8 | `W4A8_HIFP4_MXFP8`、`W4A8_HIF4_MXFP8`、`W4A8_HIF4` | 计划支持，含共享专家 | P0 明确拒绝 |

在比较合并投影、gate/up 和 w13 的方案前，先按层型归并同义名称，再检查冲突。保留原始描述和层名供错误定位。上表综合了 [公共解析器 #28345](https://github.com/vllm-project/vllm-ascend/pull/28345/files) 和 [Linear 注册 #28348](https://github.com/vllm-project/vllm-ascend/pull/28348/files)。成员检查（`name in mapping`）和非 HiF4 条目查询均不得触发 HiF4 dtype 解析。加载实际选中的 HiF4 条目时再检查依赖。

P0 不注册 W4A16 别名，不把已声明但不支持的 HiF4 权重当作未量化权重加载。保留原有 `FLOAT` 与无关层的行为。

### 1.3 配置来源与冲突处理

SGLang 的模型识别和权重加载分两步执行。[ModelSlim 加载逻辑 #52723](https://github.com/sgl-project/sglang/pull/52723/files) 在 HF 内联配置仅含 `quant_method` 时继续读取独立描述文件。若再加一个全局 `group_size`，加载器可能提前采用内联配置，丢掉主模型与 `mtp.*` 的逐层条目。v4.1 要求从目录入口验证以下规则。

| 配置来源 | 解析与失败行为 |
| --- | --- |
| 只有独立描述文件，或 HF 只提供后端名、全局分组等元数据 | 读取完整的逐层描述。全局字段不能遮蔽单独的描述文件，也不能覆盖格式规定的块大小 |
| 两处均有逐层条目 | 按模型键映射、投影和别名归一后比对。相同条目合并，互补条目保留。后端声明或同一层格式冲突时明确报出来源和键名 |
| 只有完整的 HF 逐层配置 | 保留已有受支持的内联加载路径。只有全局字段时不得声称已加载 HiF4 层表 |
| 同一 checkpoint 的 DSpark | 在独立配置副本上解析草稿命名空间，显式草稿条目优先。独立 checkpoint 或显式未量化的草稿不得隐式继承主模型 HiF4 设置。若未量化声明与已打包草稿冲突，启动时拒绝 |

验收必须覆盖实际传入 `from_config` 的层表、建出的 Scheme 和加载后的权重及 scale。仅断言最终选择了 `modelslim` 后端无法判断各层是否正确。

## 2. HiF4 数据格式

### 2.1 区分位模式和倍率

HiF4 每字节存两个 E1M2 码，每 64 个元素共享一个 32 位 `hif4_scale` 编码字。PyTorch 侧用 `torch.uint8` 和 `torch.float32` 承载数据，算子通过 `hifloat4_x2` 和 `hifloat4_scale` 标签解释这些位。单个 scale 字包含三个层次的缩放信息。[Ascend C 数据类型与 MX 量化原理，表 14、16](https://asc.gitcode.com/guide/technical_appendix/floating_point_computation/ascendc_data_type_summary.html)

| 字段 | 位数 | 每个字段覆盖范围 |
| --- | --- | --- |
| E6M2 | 1 × 8 | 整个 64 元素块的基础倍率 |
| E1_8 | 8 × 1 | 每连续 8 个元素一位 |
| E1_16 | 16 × 1 | 每连续 4 个元素一位 |

按参考编码，块内位置 `i` 的实际倍率为 `decode(E6M2) × 2^(E1_8[i//8] + E1_16[i//4])`，其中 `0 ≤ i < 64`。参考反量化先还原每个位置的倍率和对应 E1M2 码，再以 FP32 做矩阵乘。

**可复现的反例。** 对 32 字节全为 `0x44` 的一组输入，scale 字 `0x000101C0` 让前 4 个元素解码为 4，随后 4 个为 2，剩余 56 个为 1。另一个编码字 `0x7FC000C0` 以 IEEE FP32 读取会显示 NaN，按 HiF4 解码后结果全部有限。该例用 [CANN QLI 参考解码逻辑 !14313](https://gitcode.com/cann/ops-transformer/pull/14313) 在 CPU 上核对，实际 checkpoint 的编码及算子结果仍需交叉验证。

另用非对称载荷检查半字节顺序。32 字节全为 `0xC4`、scale 字为 `0x000101C0` 时，前十个值应为 `[4,-4,4,-4,2,-2,2,-2,1,-1]`。交换为 `0x4C` 后符号相反。原有 `0x44` 仅能区分倍率，不能检查位序。

因此，加载、切分、复制和专家迁移需要逐位保存编码，通过整型视图比较。禁止经 BF16 转存、对原始载体做数值归一化、套用 `_decode_fp32_mxfp_scale` 或 `prepare_w4a8_mxfp_weight`。专用预处理可能改变物理布局，应按算子约定还原逻辑顺序后验证。有限性检查只作用于解码值和计算输出。

按数据和 scale 的净载荷计算，HiF4 为 `4 + 32/64 = 4.5` bit/weight，MXFP4 为 `4 + 8/32 = 4.25` bit/weight，差约 5.9%。实际占用还受格式填充、临时缓冲与分片影响，带宽和吞吐需要另外测量。

### 2.2 checkpoint 与分片

下文 `E` 为本地专家数，`M` 为 token 行数，`K`、`N` 分别为 TP 分片后逻辑输入和输出维度。权重沿 K 成对打包，低半字节存偶数位置，高半字节存奇数位置。

| 对象 | 原始 W，uint8 | 原始 S，float32 载体 | W4A4 算子看到的 W 和 S |
| --- | --- | --- | --- |
| Linear | `[N,K/2]` | `[N,K/64]` | `[K/2,N]` 与 `[K/64,N,1]` |
| MoE 的 w13 或 w2 | `[E,N,K/2]` | `[E,N,K/64]` | `[E,K/2,N]` 与 `[E,K/64,N,1]` |

P0 要求权重的局部 K 和分片起点按 64 对齐，避免两个 rank 共享未处理的尾块。该约束属于首期加载策略。即使某个算子可接受 `ceil(K/64)`，单独向上取整也不能保证分片起点正确。w13 按隐藏维检查 K，w2 按切分后的中间维检查 K。两者均须在创建参数时验证。

Linear 沿用 `ModelWeightParameter` 和 `GroupQuantScaleParameter`。MoE 使用现有的[ModelSlim 分块加载约定 #30319](https://github.com/sgl-project/sglang/pull/30319)，为 w13、w2 保留 `weight_loader` 等属性，并为分块 scale 设置 `quant_method=FusedMoeWeightScaleSupported.BLOCK.value`。只声明参数类型会在专家 loader 读取 `quant_method` 时失败。

### 2.3 专家组与分片完整性

每个 MoE 层为 w13 和 w2 各选一个 Scheme。现有 `get_moe_scheme` 和 `_is_moe_layer_skipped` 主要检查 expert 0，可能漏掉其他专家的异构声明。**在决定跳过整层量化之前**，区分两种导出方式。

- **逐专家描述**必须覆盖声明范围中的各专家。分别核对 gate、up、down 或等价的合并投影，拒绝缺失、重复与冲突。一个组内的显式专家必须具有一致的方案、分块和打包方式，w13 与 w2 之间则应用 §4.4 的规则。
- **模板描述**只在已确认导出约定允许时展开。不能因恰好只有 expert 0 就假定是模板。模板无法证明实际分片齐全，加载后仍按 rank 核对。

从层表和并行布局推导本 rank 应收到的逻辑专家、投影、分片和 scale，和实际加载记录逐项比对。w1、w3 即使合并到同一个参数也要分开记账。排除其他 EP rank 的合法分片，按映射处理冗余专家。若声明不符或必要分片缺失，报出层、逻辑专家、投影、rank 和键名，在后处理及图捕获前失败。

## 3. 两个仓库的职责

沿用 [量化路线图 #31783](https://github.com/sgl-project/sglang/issues/31783) 的 `Config → Method → Scheme → Kernel` 分层，并遵循 [跨代适配 #35709](https://github.com/sgl-project/sglang/issues/35709)、[MXFP 能力跟踪 #34559](https://github.com/sgl-project/sglang/issues/34559) 和 [MoE 路线图 #50795](https://github.com/sgl-project/sglang/issues/50795)。单算子 provider 和 ABI 归 `sgl-kernel-npu`，跨算子的 dtype、布局、元数据和调度归 SGLang。复用现有设备抽象，不另建量化专用设备层。

| 归属 | 计划修改点 | 责任 |
| --- | --- | --- |
| `sgl-kernel-npu` | 构建入口、设备识别、注册表与依赖配置 | 能在 X 上构建和加载，按目标能力选择实现 |
| `sgl-kernel-npu` | `operators/quant`、`operators/activation`、权重预处理接口 | 封装动态量化、SwiGLU 再量化及所需预处理，隐藏版本差异 |
| SGLang | `configs/model_config.py`、`model_loader/weight_utils.py` | 对齐模型识别与加载的配置来源，隔离 target 和 draft |
| SGLang | `layers/quantization/modelslim/modelslim.py` 和 `schemes/modelslim_hif4*.py` | 别名、层型路由、参数和分片约束，校验专家组与加载完整性 |
| SGLang | `hardware_backend/npu/quantization/hif4_linear.py` 和 `hif4_moe.py` | 权重准备、空批、矩阵乘与 GMM 调用 |
| SGLang | `hardware_backend/npu/moe`、`layers/moe/moe_runner/ascend.py` | 输入量化、激活与 scale 传递、分发精度及融合选择 |
| SGLang | `models/deepseek_v4_dspark.py`、`layers/moe/token_dispatcher` | 核对草稿参数归属，检查实际通信格式和专家行数语义 |
| SGLang | Indexer 配置、`hardware_backend/npu/dsv4`、`ascend_dsv4_backend.py` | 统一解析可选缓存格式，衔接缓冲区、写入、metadata 与读取 |

### 3.1 设备与算子依赖

首先核对 X 的架构识别、[kernel 构建入口 #880](https://github.com/sgl-project/sgl-kernel-npu/pull/880) 的 `--arch-version`、target provider、第三方构建配置和运行时 `Generation` 注册。注册表在导入时识别硬件。[统一算子接口 #1061](https://github.com/sgl-project/sgl-kernel-npu/pull/1061) 中的 `dynamic_mx_quant` 有代际限制，复用前必须在 X 上查到可用实现。若缺少目标支持，先补齐构建与注册，再交付依赖它的算子。

- 以匹配 CANN 9.3.0 的交付栈为探针起点，核对 `torch_npu`、op-plugin、`cann_ops_nn` 和 wheel 的具体版本。记录实际 schema、返回个数、shape、stride 及 dtype。版本号或同名符号存在都不足以证明支持。
- 参照 [HiF4 公共接口 #28345](https://github.com/vllm-project/vllm-ascend/pull/28345)，W4A4 依赖 `torch.ops.cann_ops_nn.dynamic_hi_f4_quant`。融合激活候选使用 `torch.ops.cann_ops_nn.swiglu_hi_f4_quant`，单独核对 `scale_alg` 等签名。缺少匹配的交付接口时停止对应路径，不调用 ABI 未确认的替代接口。
- SGLang 侧延迟解析 dtype 和 NPU 依赖。无 NPU 的导入、非 HiF4 配置解析和旧格式推理不应访问这些符号。加载时验证所选路径，错误须指出层、方案与缺少的能力。在图捕获前完成初始化。

## 4. P0 执行路径

### 4.1 两类 Linear 与 W4A4 MoE 的参数差异

两类 Linear 接收原始 `[M,K]` 或 `[B,S,K]` 浮点激活。保留输入浮点 dtype，输出分别为 `[M,N]`、`[B,S,N]`。[W4A4 #28346](https://github.com/vllm-project/vllm-ascend/pull/28346/files) 和 [W4A8 #28348](https://github.com/vllm-project/vllm-ascend/pull/28348/files) 中的 `.view(-1,K)` 可能无法展平非连续激活，`.view(*leading,-1)` 也无法从零元素推断 N。使用能处理步长的 `reshape(-1,K)` 和显式的 `reshape(*leading,N)`。空批直接返回正确形状，跳过不接受零行的量化与矩阵算子。仅在必要时整理激活，保留权重与 scale 的配对视图。

| 路径 | 激活和激活 scale | 矩阵算子接口 | bias |
| --- | --- | --- | --- |
| W4A4 Linear | HiF4 打包数据和 `[M,K/64,1]` 编码字 | `npu_quant_matmul`，传 `pertoken_scale`、`pertoken_scale_dtype` 和 `group_sizes=[1,1,64]` | 单独验证无 bias 和 FP32 bias |
| W4A4 MoE | 本地 HiF4 量化，scale 末维为 1 | `npu_grouped_matmul`，传 `scale=[...]`、`per_token_scale=[...]`、`scale_dtype`、`per_token_scale_dtype`、`group_list` 和 `group_list_type`，省略 `group_sizes` | 拒绝 |
| W4A8 Linear | MXFP8 E4M3，每 32 个元素一个 E8M0 scale，两个一组 | `npu_quant_matmul`，传 `pertoken_scale` 和 E8M0 的 `pertoken_scale_dtype`，省略 `group_sizes` | 层本身无 bias，调用仅接受 `bias=None` |

权重侧都使用 HiF4 数据和 scale 标签。W4A4 的激活侧也使用这两个标签。Linear 与 GMM 使用不同的关键字，SGLang 的 [GroupedMatmul #25663](https://github.com/sgl-project/sglang/pull/25663) 会直接透传额外参数。对照 [W4A4 实现 #28346](https://github.com/vllm-project/vllm-ascend/pull/28346) 和目标环境的 `torch.ops.npu.npu_grouped_matmul.default._schema`，避免把 Linear 参数带入 GMM。

### 4.2 W4A4 的权重与激活

1. **转置视图。** Linear 和 MoE 都保留 checkpoint 的 K 轴打包数据，同时转置 W 与 S，给 S 增加尾维 1。MoE 采用 `W.transpose(1,2)` 和 `S.transpose(1,2).unsqueeze(-1)`，向 `GroupedMatmul` 传 `transposed=True`，避免二次转置。验证两者 stride，不调用会重新分配的连续化操作。
2. **分发与 GMM1。** 输入投影 w13 设置 BF16 分发，w2 不覆盖该设置。检查收到的 token 无通信量化 scale，按分发器给出的专家分组，在本地动态量化并执行 gate/up 投影。按 §4.4 核实分组语义后传入 GMM。空专家、零接收 rank 和图填充行都须覆盖，零接收 rank 仍参与必要的集合通信。
3. **SiLU 与再量化。** 独立的浮点 SwiGLU 后动态量化作为对照。融合候选 `swiglu_hi_f4_quant` 只合并激活与再量化，GMM1 独立执行。分别核验 gate/up 顺序、`swiglu_mode`、截断、舍入及 scale，不能从模式编号推断数值等价。
4. **GMM2 与 combine。** [AscendRunnerCore #25663](https://github.com/sgl-project/sglang/pull/25663) 将激活与配套 scale 一起传给 w2。浮点路径在进入 GMM2 前量化一次，融合路径直接消费已量化结果。按原始计算精度输出，检查 combine 未启用低比特压缩。

K 轴打包的转置视图无需 K→N 重排或通用的偶数 N 限制。[GMM 转置检查修复 !18247](https://gitcode.com/cann/ops-transformer/pull/18247) 中的 N=63 对照用例可用于设计探针。如特定版本需要 N 轴打包，必须单独验证配套 scale 排列和反量化后的输出。仅做半字节重排往返无法证明正确。SiTU、GELU 和自定义激活参数在单独验证前拒绝。

**固定激活基准。** 对采用 [DeepSeek-V4-Flash 参考语义](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/model.py#L598-L627) 的模型，路由专家与共享专家均按 `SiLU(min(gate,L)) × clamp(up,-L,L)` 验证正截断值 L。gate 仅截上界，up 双侧截断。`None` 与 0 均表示不截断，适配层负责转换为算子可接受的参数。用 gate=9、up=8、L=2 区分时序，先截断再做 SiLU 得 BF16 3.515625，先做 SiLU 再截断得 4。补测负 gate、负 up 和正负边界。

参考模型在 w2 前可施加路由系数，SGLang 常规路径在 combine 加权。动态量化可能使这两种顺序产生不同结果。用非二次幂路由系数核对权重仅应用一次，分别记录 GMM2 输入和最终加权输出与模型参考的误差。

### 4.3 W4A8 Linear 和共享专家

优先验证 `npu_weight_quant_preprocess(..., k_group_size=-1)`。加载时传入成对的 `[K/2,N]` 权重和 `[K/64,N,1]` scale 视图。这里的 `-1` 是预处理接口的参数，checkpoint 中 HiF4 权重仍按 64 分组。按返回布局保存连续参数，逐层记录 `x2_trans`，在前向中按需同时恢复两组转置视图。激活调用 `dynamic_mx_quant`，核对所选 scale 算法。

**两侧 scale 不可混用。** 对齐的 K 下，激活的 E8M0 成对视图为 `[M,K/64,2]`。K=192 时每行 6 个字节，形状为 `[M,3,2]`。HiF4 权重每输出通道为 3 个 32 位编码字，预处理前的转置视图为 `[3,N,1]`。逐侧记录物理 dtype、算子标签、步长和字节数。参考 PR 的 mock 仅验证调用，不能把其简化的浮点 scale 当成真实 MXFP8 布局。

[W4A8 Linear #28348](https://github.com/vllm-project/vllm-ascend/pull/28348) 使用了这组预处理参数。目标环境的 op-plugin 即使提供同名接口，也需实测该 dtype 组合。普通 `format_cast` 只作对照。仅观察到 `FRACTAL_NZ` 不能证明权重和 scale 已正确预处理。若禁用了必要的 NZ 格式或当前 provider 无法处理该组合，加载时拒绝并给出原因，禁止静默退回 ND。

**在所有 TP rank 上统一拒绝带 bias 的层。** `RowParallelLinear` 可能只把 bias 传给 rank 0，`skip_bias_add` 或延迟加法还可能让所有 rank 的算子都收到 None。若照搬参考 PR 在 `apply` 内才拒绝的做法，部分 rank 可能已经进入规约。P0 在创建参数时检查 `with_bias`，或在加载完成时检查 `layer.bias`，所有 rank 都要在第一次前向前得到相同结论。算子入口保留防御检查。

共享专家和路由专家若使用不同方案，建层前关闭不兼容的共享专家融合。显式强制融合时应报告冲突。避免把 W4A8 共享专家作为 W4A4 或 MXFP4 路由专家的附加槽加载。

### 4.4 混合投影与通信保护

层间混合精度和同一 MoE 中的混合投影分别验收。对每对 w13/w2 核对生产者输出与消费者输入，未验证的组合在建层时拒绝。

| 组合 | 风险与处理 |
| --- | --- |
| w13 使用 MX，w2 使用 HiF4 | 禁用会直接产出 MX 激活的 GMM1 融合，改用匹配 HiF4 的激活与再量化 |
| w13 使用 HiF4，w2 使用 MXFP8 | 现有 [MXFP8 MoE #30768](https://github.com/sgl-project/sglang/pull/30768) 仅为 w13 自动补量化。普通 SiLU 产生浮点数据和空 scale 时，必须先提供 MXFP8 数据和 scale 才能交给 w2 |

对 HiF4 MoE，须在首次分发前拒绝 `ascend_fuseep`、`ascend_ops` 的 `fused_op` 及强制非 BF16 的 DeepEP 分发。原因是 [FuseEP #25678](https://github.com/sgl-project/sglang/pull/25678) 和 [MegaMoE #50691](https://github.com/sgl-project/sglang/pull/50691) 可能绕过常规投影，单在 `kernel.apply()` 检查无法拦截。

**检查最终分发格式。** 结合后端、CLI 和环境变量，在首次通信前解析实际使用的格式。按 [DeepEP normal 分发 #792](https://github.com/sgl-project/sgl-kernel-npu/pull/792/files)，在相关量化标志全关时，`DEEP_NORMAL_MODE_USE_INT8_QUANT=1` 仍可能选择 INT8。若有效配置与 P0 BF16 冲突，则统一拒绝。该回退仅针对 normal 路径。收到意外的低比特载荷或通信 scale 时，禁止当作浮点输入再次量化。

**专家行数的生产者和消费者须一致。** [DeepEP 低延迟 ops 路径 #540](https://github.com/sgl-project/sgl-kernel-npu/pull/540/files) 在 `DEEP_USE_MODE=ops` 下可按 `MOE_EXPERT_TOKEN_NUMS_TYPE` 输出计数（1）或前缀和（0）。当前 SGLang 的 `pre_permute_deepep_ll_to_ascend` 将 `masked_m` 标成计数。计数 `[2,0,1]` 对应前缀和 `[2,2,3]`，后者若按计数求和会把 3 行解释为 7 行。由适配层按已确认的生产者约定传递 `group_list_type`，必要时只转换一次，无法确认时拒绝。不要按数列是否递增推断语义。验收按有效行核对专家归属，排除图填充容量。

### 4.5 DSpark 与权重生命周期

复用 [ModelSlim 的草稿键映射 #47211](https://github.com/sgl-project/sglang/pull/47211)。按 `mtp.*` 到 `stages.*` 核对描述、实际权重和 scale，明确词嵌入与输出头由哪个模型提供。显式的逐层配置优先。对顶层 `group_size` 为 32、64 和缺失三种情况，都要保持 HiF4 权重块 64、MX 权重块 32，草稿加载不得改写主模型配置。

**明确草稿实际使用的方案。** 逐层列出 `W4A4_MXFP4`、`W4A8_MXFP`、`W8A8_MXFP8` 与截断设置。[SGLang #32602](https://github.com/sgl-project/sglang/pull/32602/files) 中的 MXFP4 W4A4 路径遇到正 `swiglu_limit` 会拒绝执行，草稿 stage 又可能继承主模型的值。若候选草稿依赖此组合，须先补齐截断与 MXFP4 再量化并验数值，或在建层时明确拒绝。不得通过清零截断绕过，也不能把该限制外推到 HiF4 或其他 MX 方案。

**核对真实加载记录。** 建模前确定词嵌入和输出头是与主模型共享，还是从草稿单独加载。按 stage、专家和分片校验必要的参数、后缀及 scale，缺失或错名时不得只告警继续。固定输入对照关闭和开启 DSpark 的最终贪心 token，同时检查独立草稿参考的 logits、候选 token、接受率与回退统计。即使主模型拒绝全部草稿，最终序列仍可能正确。

ModelSlim 依次准备 w13 和 w2。按投影记录是否完成转换，每组仅变换一次。保持 `Parameter` 和 `weight_loader` 身份，并在 ACLGraph 捕获前完成所有会分配存储的操作。仅保持对象身份无法保证底层地址不变，重放时另查 `data_ptr()`。对 [EPLB #49701](https://github.com/sgl-project/sglang/pull/49701) 检查专家轴在最外层、专家内部致密、`storage_offset()==0` 和物理字节数，按专家编号验证迁移前后的位模式。

## 5. DeepSeek-V4 Indexer C4 独立适配

建议沿用 SGLang 的 `--indexer-kv-cache-dtype`，保留 `fp4_e2m1` 表示 MXFP4，新增 `hif4` 作为 HiF4 选项。这是接口提案，尚不能据此启用 HiF4。未指定时保持原默认行为，主 Attention KV 缓存不变。V4 在初始化时按目标能力校验组合，不支持时拒绝。不得再由旧的 `li_kv_dtype` 初始化覆盖显式选择，或在找不到对应分支时退到浮点实现。

配置必须贯穿 [NPU 缓存布局 #53221](https://github.com/sgl-project/sglang/pull/53221)、分页预算、K 和 scale 写入、Q 量化、metadata、top-k 与跨节点传输。即使在 forward 上下文外构造 metadata，计算和存储也必须选择相同格式。

| 格式 | 融合写入字符串 / 内部枚举 | QLI V2 读模式 | D=128 的数据与 scale | 每行净载荷 |
| --- | --- | --- | --- | --- |
| HiF4 | `hifloat4` / 4 | 6 | 64 B 数据 + 2 个 32 位编码字 | 72 B |
| MXFP4 | `mxfp4` / 3 | 5 | 64 B 数据 + 4 个 E8M0 字节 | 68 B |

**先确认实际打包的算子。** [CANN 9.3.0 支持 #1151](https://github.com/sgl-project/sgl-kernel-npu/pull/1151) 中的 `ops_transformer_dsv4.json` 沿用了旧版 QLI，计算和 metadata 的参数校验均不接受 [Indexer C4 #28347](https://github.com/vllm-project/vllm-ascend/pull/28347) 所需的 HiF4 mode 6。须成对选择兼容的实现，检查 metadata 长度、签名、返回数量及实际 top-k 结果。V4.1 的 DSL 也有独立编号，逐接口核验。

**区分入口。** [#28347 的实现](https://github.com/vllm-project/vllm-ascend/pull/28347/files) 使用动态量化与 scatter。SGLang 若选用融合写入 `IndexerQuantCache`，Python 入口传上表字符串，内部枚举与 QLI 模式分别映射。对每种写入实现单列 eager、ACLGraph 流捕获和 GE 图转换证据。所查 GE 转换器拒绝 HiF4 写入，ACLGraph 流捕获仍需单测。

**区分缓存和算子视图。** 两种模式均以 FP32 传入 QLI 的评分权重，不随 Q scale 的 dtype 转换。D 为 head 维，K 的单头轴必须保留。

- HiF4 去掉动态量化 scale 的尾维 1，Q/K scale 的块维为 `D/64`。D=128 时，分页 K scale 为 `[pages,rows,1,2]`，每项一个 32 位编码字。
- MXFP4 在缓存中按字节视图写入 `[...,D/32]`，调用 QLI 时恢复 E8M0 的 `[...,D/64,2]` 成对布局。D=128 时，分页 K scale 从 `[pages,rows,1,4]` 恢复为 `[pages,rows,1,2,2]`。

**保护有效槽 0。** [Indexer C4 #28347](https://github.com/vllm-project/vllm-ascend/pull/28347) 的 PAD 写入依赖 vLLM 保留空页。SGLang 的 `ascend_dsv4_backend.py` 在部分 target verify 场景中以 `-1` 标识 PAD，槽 0 可以存放真实数据。设备端跳过负槽或写专用空槽。用 `[-1,-1]`、`[-1,3]`、`[0,-1]` 分别检查无有效写入、仅更新槽 3 和仅更新槽 0。回归空批、图重放、跨页、分步写入、默认缓存和多节点传输。

**不要用浮点乘法掩蔽编码字。** 本机 CPU 将 `0x7F8000C0` 作为 FP32 乘以 1 后得到 `0x7FC000C0`，64 个解码值中有 4 个变化。即使是有效行也会有丢位风险。在量化前处理浮点输入，或在量化后按整数位模式选取有效行。

**固定 top-k 参考。** 按所选 provider 约定验证 ReLU、逐头累积精度、因果有效集合、并列顺序和无效尾部 `-1`。例如两头对两列的 QK 得分为 `[[128,128.5],[1.75,1]]`、头权重为 `[1,0.5]` 时，直接 FP32 累加选第二列，参考实现逐头按 BF16 舍入后选第一列。对压缩比 4 测长度 3、4、5，在同一张图中改变长度和页表，检查有效行位模式及检索结果。

## 6. 验证与交付顺序

### 6.1 复核证据和待验证项

以下仅为设计复核的 CPU 与模拟结果，不代表已实现 HiF4 推理。

- 使用三组 `(E,N,K)`，分别为 `(1,96,64)`、`(3,128,192)`、`(2,127,128)`。转置视图保持原始地址，通过 EPLB 的内维致密性与专家步长检查。模拟的 GMM 收到了配对视图。实际硬件还需检查算子接受范围、格式与跨卡迁移。
- 抽取现有专家加载函数，在模拟环境中复现了缺少分块属性时的错误。设置该属性后，TP=2、rank=1 的 w1、w3 和 w2 测试分片逐位保持 scale。正式用例应从 `ModelSlimConfig` 驱动实际 loader，覆盖每个 rank 和分片复原。
- 按参考 scatter 规则模拟首行 PAD 或全 PAD，重定向到 0 会覆盖预填数据。正式硬件用例应在 ACLGraph 重放后逐位比对所有有效行。
- 配置解析模拟中，HF 内联配置只含 `quant_method=modelslim` 时，独立描述文件中的主模型和草稿层表均传给量化类。再加 `group_size=64` 时两条描述均缺失。另测 expert 0 用 MXFP4、expert 1 用 HiF4，当前选择逻辑仍按 expert 0 给整组分配 MXFP4。这两项用于验证 §1.3 和 §2.3 的修复。

### 6.2 验收矩阵

| 层次 | 最小检查集 |
| --- | --- |
| 主机单测 | 从目录到实际分片的加载、冲突与拒绝路径、双向混合投影。覆盖转置后的非连续 `[3,2,192]`、`[0,4,K]`、`[2,0,K]` 与二维空批，回归既有 MX 和浮点路径 |
| X 单算子 | 固定软件版本和实际 schema。K=256 时每行 4 个 HiF4 scale 字。分别验证 W4A4 Linear、GMM1、激活、GMM2 和 W4A8 Linear。用 K=192 及不同 `x2_trans` 状态检查 NZ 和空批 |
| X 标准分发 | TP≥2、EP=1，验证加载、预热、prefill、多轮 decode、空批和 bias 拒绝的一致性 |
| X 专家分片 | EP≥2。分别测试 DeepEP normal 与低延迟路径的 BF16、行数语义和零接收 rank。按实际支持情况分列 eager、prefill 图与 decode 图 |
| X 非融合 `ascend_ops` | eager prefill 验 `alltoallv`。[分段 prefill 图 #49481](https://github.com/sgl-project/sglang/pull/49481/files) 要求 `allgather`，使用 TP=EP 且专家均匀连续分布。decode 单验 `low_latency` 的 eager 和图回放。主模型与草稿均核查实际后端 |
| X 草稿与多卡 | 按 §4.5 独立验草稿和最终输出。EPLB 迁移前后按专家核对权重、scale 和输出，并与关闭迁移的同配置比较 |
| X 缓存 | 两种 C4 格式独立验收，关闭后回归默认缓存。按 §5 逐项验证读写、图路径、分页实际开销及跨节点传输 |

### 6.3 拟定数值判据

- **编码与计算分开检查。** 原始载体做逐位比较。解码值和有效输出必须有限。用独立解码后的输入和权重构造 FP32 矩阵乘参考。
- **同时检查方向和幅值。** 非零参考行按有效行、专家计算余弦相似度，拟定下限 0.99。同时逐元素要求 `abs(y-ref) ≤ atol + rtol × abs(ref)`。零参考行只看绝对误差，空批和 PAD 不参与余弦统计。反例为全 `0x44` 载荷分别配 `0xC0` 和 `0xC4`，与全 1 向量点积为 64 和 128，余弦仍为 1。
- **图回放另验。** BF16 eager 和 ACLGraph 的最大绝对差暂定 ≤0.01，作为数值容差。2.0 向上一个 BF16 相邻值之差为 0.015625，需结合实际量级校准。原始字节与离散索引按其各自契约检查。
- **服务验收。** 固定贪心参数要求序列一致，任务准确率相对同模型 BF16 基线下降暂定 ≤1.0 个百分点。正式验收前确定 checkpoint、评测集（如 GSM8K 或 MMLU）、样本规模、各算子的 `atol` / `rtol` 和图回放容差。未确定门槛的项目只记录测量值。精度、吞吐和显存分别报告。

### 6.4 交付依赖与回退

1. Phase 0 先核对平台与交付栈。分别报告通过、失败或未验证，按实际依赖决定可启用的路径。
2. P0 优先打通 W4A4 Linear 与 MoE，再接入 W4A8 Linear 和同 checkpoint 的 DSpark。两仓分别交付各自的算子和运行时改动。已有内核与注册满足要求的部分可独立推进。
3. C4 并行推进，先解决 QLI 配套依赖，再集成可选缓存。关闭 C4 后恢复原默认路径。若 wheel 缺少某条路径所需接口，只阻止依赖该能力的配置，禁止静默降级。
4. P1 再评估 W4A8 路由专家与 W4A16 Linear/MoE。MoE 验证转置 NZ 权重、HiF4 `antiquant_scale` 标签及 A8 四维、A16 三维 scale。N、K 对齐规则随版本而变，按目标绑定核对，支持逐专家计数时不额外做前缀和。不要向 GMM 传入未声明的 `antiquant_scale_dtype` 或 `antiquant_group_size`。W4A16 Linear 单独验证 `weight_quant_batchmatmul`。
5. P2 在在线量化入口可用后复用已验证的内核，独立评估加载峰值和未对齐层策略。通信量化、RL 热重载、Diffusion、主 Attention 低比特 KV 缓存和通用量化框架改造均不在首期范围内。
