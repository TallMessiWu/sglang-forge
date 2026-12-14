# 量化 CLI 双轴分离：`--quantization` 与 `--online-quantization`（Dual-Axis Quantization CLI Separation）

- Status: accepted

为落实上游 `sgl-project/sglang#31783` 中“离线预量化权重与运行时量化接口分离”的目标，我们决定将 SGLang 的量化 CLI 与配置模型拆为两条正交意图轴：**`--quantization`** 仅声明或覆盖磁盘上 **Offline Quantized Checkpoint** 的加载格式（常规自动探测，含 `unquant` 显式关闭探测），**`--online-quantization`** 仅声明 **Runtime Weight Quantization**（含显式允许的 **Online Requantization**）目标；Speculative Draft 与外部平台插件分别对称提供 `--speculative-draft-model-online-quantization` 与 `add_online_quantization_method_choices`。首期聚焦 LLM `sglang.srt`（PR 1 核心架构 + PR 2 文档与测试迁移），Diffusion `sglang.multimodal_gen` 作为复用同一契约的 Phase 2 独立跟进。

- **Considered Options**:
  - **两份参数取值完全互斥（为双模格式强制加 `*_online` 后缀）**：已拒绝。`fp8`、`mxfp8`、`mxfp4`、`bitsandbytes`、`mlx_q4`、`mlx_q8` 同时具备离线与运行时两种模式，参数名本身已区分意图，强加 `_online` 会产生 `--online-quantization fp8_online` 类冗余命名；既有 `nvfp4_online` 同步收敛为规范名 `--online-quantization nvfp4` 并保留旧名过渡兼容。
  - **仅在 CLI 层做薄壳路由、内部合回单一 `ModelConfig.quantization` 字段**：已拒绝。单一字符串会在 **Online Requantization** 场景下覆盖磁盘源格式，并迫使加载器持续堆叠按方法名硬编码的 `if/elif` 分支。
  - **第一天硬拒绝旧 `--quantization <online_method>`**：已拒绝。存量社区脚本与 CI 广泛依赖旧入口，直接硬断会造成大面积升级破坏。

- **Consequences**:
  - 过渡期内旧 `--quantization <online_method>`（及 draft 对应参数）打印废弃告警并自动路由到 `--online-quantization`，但**所有新增运行时量化方法只允许注册到 `--online-quantization`**。
  - 离线预量化权重与 `--online-quantization` 共存（或同时传入两个参数）默认 Fail-Fast，仅对显式声明的 `(source_checkpoint_format, target_online_method)` **Online Requantization** 白名单放行。
  - `ModelConfig` 保留 `quantization` 作为最终生效执行格式（避免下游 `model_runner`、`kv_cache`、`cuda_graph` 等上百处读取点回归），同时新增 `checkpoint_quantization` 与 `online_quantization` 两个来源字段（满足 `quantization = online_quantization or checkpoint_quantization`）。
  - 量化注册表维持单一 `QuantizationConfig` 类映射以兼容外部平台插件接口，通过显式模式能力元数据（衔接 **Capability Contract**）与统一在线构造入口 `from_online_config(...)` 收口加载器中的硬编码特判。
