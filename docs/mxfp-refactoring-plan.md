# Ascend MXFP 目标与验收

更新于 2026-11-19。PR 状态按本次 GitHub 核对结果记录，验收证据保留各自的日期、版本和配置。分支与恢复点见[分支表](branches.md)，格式契约和故障机制见[量化概览](quantization-overview.md)与[已知陷阱](known-pitfalls.md)。

范围：SGLang Ascend 的 SRT Dense/MoE 与 Diffusion，在线 BF16/FP16 量化及离线 ModelSlim。相同执行契约复用 kernel；加载、量化准备与推理分开。Dense 双级 FP4 与 MoE/ModelSlim 单级格式不强行合并，模型名不成为复制量化实现的理由。

<a id="refactoring-status"></a>

## 目标

| 目标 | 当前结论 | 剩余工作 |
| --- | --- | --- |
| G1：格式与边界正确性 | MXFP8 partial-scale / TP 对齐已随 #32745 合入；在线 MoE W4A8 已随 #43739 合入；#32602 按评审重新基于 #43739 接入 W4A4 | Diffusion partial-scale 与各 TP/EP、dtype、backend 分别验证；不从单配置推断全覆盖 |
| G2.1：Dense W4A8 公共执行 | #44363；ModelSlim gate/up 混精另列 #44364。原验收版本在线/离线功能通过 | 新发布 head 的真机结果与原验收版本分开记录；数值等价未测 |
| G2.2：Diffusion MXFP8 公共执行 | #44365；原验收版本 I2V 输出正常 | 当前 PR 的 CI 失败归因与 review；新 head 真机未验收 |
| G2.3：局部能力描述和提前拒绝 | #44366，依赖 #44365；原版本 I2V 功能通过 | Draft；17 条描述不等于全部硬件组合通过 |
| G3：权重生命周期 | #43739 提供完成度 loader，#32602 已复用；W4A8 / W4A4 各自已有用户回传的指定版本加载 allocator 峰值对照 | 逐源缓冲 NPU 释放追踪及整次启动/整卡 HBM 峰值未测；加载窗口不等于完整推理验收 |
| G4：代际差异归属 | Gemma 构建期 provider（kernel #638）与 SGLang #32745 已合入 | 部署核对 target wheel；仅跨组件表示契约按需进入 DeviceOperator |
| G5：硬件与精度证据 | 已有下述用户功能反馈、GSM8K 对照和标准测试结果 | 静态、CPU/mock、NPU kernel、模型功能、精度、性能分别记录 |
| G6：W4A8 serving 性能 | **归档、暂停；与已合入的 #43739 功能改动分开，恢复后另行评审** | 用户恢复任务后再开展；没有稳定端到端收益，不继续扫参或要求重复整机测试 |

<a id="pr-merge-status"></a>

## 活跃 PR

11-19 已逐项核对 GitHub。原表 10 个 PR 中有 2 个已合入，下面 8 个仍开放，均以 `main` 为目标。GitHub 对这 8 个 PR 均显示仍需正式 review，head 的检查汇总均为 `FAILURE`。汇总包含门禁和测试，具体原因须查对应运行。模型与硬件验收按下文的版本、日期和配置单独记录。

| PR | 职责 | 状态与下一步（未标日期沿用 11-19） |
| --- | --- | --- |
| [#32602](https://github.com/sgl-project/sglang/pull/32602) | 在线 MoE W4A4 / 融合 GMM | 11-26 已普通合入 `main` 并发布。11-27 用户回报应用 [GDN kernel 封装修复](https://github.com/TallMessiWu/sgl-kernel-npu/commit/489731a) 后，`curl.sh` 能正常返回，未再观察到乱码。#32602 修复 NPU 采样的布尔输入错误后，用户回报 GSM8K 最新一轮 **95.98%**，已更新到 [PR 验证记录](https://github.com/sgl-project/sglang/pull/32602#november-27-online-w4a4-validation-user-reported)。前置 #43739 已合入，仍需正式审批及 `run-ci`。 |
| [#43740](https://github.com/sgl-project/sglang/pull/43740) | Ascend 950 FIA mixed split | Draft，缺 `run-ci`。旧版有 77 项 attention、10 项 batch/TBO 隔离回归记录，当前 head 真机结果待补。 |
| [#40419](https://github.com/sgl-project/sglang/pull/40419) | speculative verify 的 BF16 SSM/intermediate state | 配套 kernel #808 已合入，待 review，缺 `run-ci`。 |
| [#44363](https://github.com/sgl-project/sglang/pull/44363) | Dense W4A8 公共执行 | 待 review，缺 `run-ci`。此前有 6 项 CPU/mock 通过。 |
| [#44364](https://github.com/sgl-project/sglang/pull/44364) | Qwen3.5 Dense ModelSlim gate/up 混精 | 待 review，缺 `run-ci`。 |
| [#44365](https://github.com/sgl-project/sglang/pull/44365) | Diffusion MXFP8 委托公共 kernel | 已有 `run-ci`，待核对失败检查。本地对应 worktree 与 PR head 不同，复现时先选对版本。 |
| [#44366](https://github.com/sgl-project/sglang/pull/44366) | MXFP 能力描述与提前检查 | Draft，缺 `run-ci`，等待 #44365。此前有 15 项能力和 3 项 adapter CPU/mock 通过。 |
| [#47856](https://github.com/sgl-project/sglang/pull/47856) | NPU profiler 兼容、停止采集与后台解析 | 已有 `run-ci`，待正式审批。11-17 本地测试和 11-11 单 rank 真机结果见下文；当前 PR 版本的 Diffusion、LLM 真机结果待核实。 |

**本轮已合入的两项**

- [#45550](https://github.com/sgl-project/sglang/pull/45550) 于 **11-05** 合入，提供 Diffusion MXFP8 自动选择 FA。此前有 10 项隔离 CPU 回归通过。11-11 的自动 FA 加 I2V 真机日志来自 profiler 评审分支的单 rank 配置，见下文 NPU profiling。
- [#43739](https://github.com/sgl-project/sglang/pull/43739) 于 **11-08** 合入，提供在线 MoE W4A8 和按逻辑权重完成度加载。10-30 的加载峰值和用户回报的 GSM8K 对照见下文在线 W4A8；各项证据仍归属各自的测量版本。

**历史 CI 证据。** 10-30，#43739 和 #32602 当时运行的 NPU gate 均报缺少 `run-ci`，两次 suite 均被跳过。[W4A8 gate](https://github.com/sgl-project/sglang/actions/runs/40997985727/job/123875580008) · [W4A4 gate](https://github.com/sgl-project/sglang/actions/runs/40998260885/job/123876442842)

10-22，#44365 的失败日志涉及 NPU z-image TextEncodingStage 超阈值、CPU 缺 `sgl_kernel.shm_group_initialize`、AMD 子测试无 GPU 和 offload/encoder 测试失败。当时未完成全量归因或同 main 对照。

<a id="merge-dependencies"></a>

### 依赖

- 尚待合入的前置为 **#44365 → #44366**。#32602 复用 #43739 的完成度 loader；#43739 已于 11-08 合入，#32602 可直接对 `main` 评审。
- 已合入前置：SGLang #32745，kernel #638/#808/#824。源码合入不代表部署 wheel 已包含修复。
- #45550 延续已关闭 #32041 的自动路由增量；核心 MXFP8 attention 已由 #39438 合入，不重复实现。
- #47856 直接基于 main，仅修复 profiler，无未合入功能依赖；11-17 在正式 PR 分支追加评审重构，历史 review 分支不再作为本次部署入口。已继承上游自动 FA；旧 NPU CI 和真机结果不代替新 head 的验证。
- #36426 只放独立组合验证分支，不混入正式功能栈。基础分支更新时同轮同步组合分支。
- 后续更新用普通 merge/追加提交；10-30 的 #32602 rebase/限定 lease 强推为当次明确授权，不构成其他历史改写许可。先查实际 diff，去掉已合入重复代码；新 PR 只在用户点名后创建。

## 验收证据与边界

### 在线 W4A8（G1/G3/G5）

- 加载峰值入口 `llm/record_w4a8_load_memory.sh` 复用 W4A4 的采集器，显式使用 `mxfp_w4a8`，不改原有启动器或 SGLang。修改前取完成度 loader 引入前的历史提交，修改后取正式 PR head，不用 #36426 组合分支；版本见 [分支表](branches.md#43739-加载峰值对照基线)，命令见 [LLM 说明](../llm/README.md#w4a8-load-memory)。采集器已验证启动参数、错误退出与控制流，用户已回传下述 NPU 前后对照。
- **用户加载内存对照**：`493372ce8fee` → `c0e0fab8e6a0`，两条 TP rank 0 / logical device 0 / target 记录均为 `ok`（完整 `load_model` 窗口）。peak allocated **65.964 → 20.603 GiB**，减少 **45.361 GiB（约 68.77%）**；peak reserved **66.129 → 20.869 GiB**，减少 **45.260 GiB（约 68.44%）**；end allocated **19.495 → 19.494 GiB**，end reserved **20.156 → 19.869 GiB**。按汇总显示精度计算，结束 allocated 基本不变。原始目录为 `w4a8_before-20261030-152508-0JfWaU` / `w4a8_after-20261030-154247-hrJEEq`；完整配置、软件及物理卡映射未在汇总中展示，保留 JSON/server.log 供复核。
- 这是用户报告的加载阶段 allocator 数据，不是本机 NPU 执行；包含构造、权重加载和 post-load，不含后续 KV/graph/warmup 或整卡总 HBM。版本间还有主干同步、权重策略和其他修复，不能作 loader 单因素或逐源缓冲追踪结论，也不代表推理显存、精度或吞吐。W4A8/W4A4 的 A8/A4 不规定加载阶段峰值的大小顺序。
- 10-30 将 #32602 中适用于 W4A8 的通用修复归入 #43739：按已绑定 TP group 检查本地 K；runner 初始化/执行都以 W13 判断融合；W4A8 kernel 新增 keyword-only `weight_prefix`，保留旧 `dynamic_quant_kwargs` 位置参数。在线、ModelSlim、compressed-tensors、DeepSeek FP4、FP8-config 的 FP4 专家入口均显式绑定前缀，W2 不创建融合组件。没有带入 W4A4 功能或修改权重/激活量化策略。
- 正式与 #36426 组合分支各 **48 项隔离 CPU/mock 通过、7 项 CUDA 跳过**；本地 K、runner 决策、W2 组件、在线前缀 4 类故障注入被捕获。组合仍只多原 #36426 补丁。#32602 通过普通 merge 继承，未 rebase/强推。标准入口仍因本机缺 `orjson` 阻断；新 head 未做 NPU e2e 或性能验收。

- 10-29 按授权回退至 `3cdd018` 并合并上游，性能实验移出；随后精简到 12 个文件。新增测试合为量化契约、加载生命周期两份，post-load/EPLB 回归留在已有文件。正式与组合分支各 **42 项隔离 CPU 通过、7 项 CUDA 跳过**；6 类故障注入覆盖策略、bias、源释放、重复 shard、提前量化和离线二次量化。
- 用户同日回传标准 pytest：**42 passed、7 skipped、17 warnings，14.90 s**（Python 3.11.10 / pytest 8.3.2）。完整导入与收集成功，CUDA 跳过和 pytest-asyncio/JIT/SWIG 告警未导致失败；未附执行 SHA。这是标准入口 CPU/mock 证据，不是实际 NPU 算子或启动峰值验收。
- 用户报告 **BF16 / 在线 W4A8 GSM8K 均 96.13**。未附逐次 server SHA、原始报告及 shot/prompt/采样配置，不能继承为回退合并后新 head 的精度结果。
- 权重采用 `round_mode="rint", scale_alg=2, dst_type_max=7.25`，不改激活策略、离线 packed 权重或 W4A4。此前用户 Ascend 950 权重 probe 的 40/40 样本重建误差改善、汇总 NMSE 相对下降约 5.69%；这不是整模型准确率提升。
- 10-30 实时查询：[权重策略评审](https://github.com/sgl-project/sglang/pull/43739#discussion_r4410300363)与[加载评审](https://github.com/sgl-project/sglang/pull/43739#discussion_r4410300039)线程均已 resolved。W4A8 加载峰值表已补入 PR body，并在原显存线程[回复了结果位置与范围](https://github.com/sgl-project/sglang/pull/43739#discussion_r4421531975)；本轮未改变 resolved 状态。逐源缓冲释放仍未做 NPU 生命周期追踪，线程状态不等于完整硬件验收。

### 在线 W4A4 评审修复（2026-10-30）

- 已基于 #43739 重排并发布，版本及远端恢复 tag 见 [分支表](branches.md)。保留本地已有 main 同步；后续通用本地 K/W13/W2 修复已归入 #43739 并同步组合分支，#32602 通过普通 merge 继承。#43739 合入前，#32602 对 main 的 diff 仍包含前置改动，不再宣称独立。
- 对应 [10-27 评审](https://github.com/sgl-project/sglang/pull/32602#pullrequestreview-5667827652)：共享在线 MXFP4 基类复用原 loader，保留 meta/完成即量化/源释放/重载；共享显式 FP4 权重策略与融合调用；在线融合 opt-in 且检查 bias/激活/无 A2A，离线保持非融合；W2 不构造融合组件，初始化与执行统一按 W13 判断；W4A8/W4A4 检查 TP 后本地 K。惰性 op 直接继承前置，没有第二份补丁。
- 意见 3 已整理为公共 `prepare_mxfp4_moe_weight`：W4A4 显式保留 packed-byte cast，W4A8 保留原 FP4 unpack/cast 参数及兼容入口，共享 scale 校验与转置；不改生产默认布局，也不将所有 FP4 GMM 泛化为必须 NZ。评审线程未自行关闭。
- **用户真机证据**：Ascend950DT_9582、torch `2.10.0+cpu`、torch_npu `2.10.0.post7`，online，E=2/H=128/I=256、每专家 4 token。默认 current 的 W13/W2 实测 format=29（NZ）；跳过 cast 的 ND 对照为 format=2，权重仍是 packed `uint8`。两次融合/非融合链均执行成功、输出有限；两份报告的 relative L2 与 max_abs 全部相同：非融合/浮点参考 `0.2666974664 / 0.6075800657`，融合/浮点参考 `0.2657815814 / 0.5879714489`，融合/非融合 `0.0169498660 / 0.046875`。这是相同汇总指标，不证明跨运行逐元素一致，也不是模型精度或性能结论。这两份小算子报告未附源码 SHA；后续指定版本的加载窗口证据见下，不等于重新跑过融合/非融合 GMM 数值对照。
- rebase 后、修复前：**61 项隔离 CPU/mock 通过、7 项 CUDA 跳过**；合入父分支通用修复后：**82 通过、7 跳过**。新增回归检查 W4A4/W4A8 的 cast 参数、共享入口、scale 校验及转置视图，错误套用 W4A8 cast 的故障注入被捕获；此前 7 类故障注入被捕获，覆盖权重策略、源释放、重复 shard、融合 bias/opt-in、本地 K 和离线二次量化。原生 shard loader、W4A4 准备逻辑和 runner 被执行，NPU 算子及无关 serving 导入仍隔离；标准 unittest 入口在 `orjson` 缺失处阻断，不能写成标准环境测试通过。语法、Ruff、isort、codespell、注册测试检查和 diff 检查通过。
- 加载峰值采集已有独立入口 `llm/record_w4a4_load_memory.sh`，旧/新 checkout 使用同一个脚本，原有启动脚本和 SGLang 源码不变。按 worker 记录 `ModelRunner.load_model` 窗口的 NPU allocator allocated/reserved 峰值、结束占用和实际源码版本；不含后续 KV/graph/warmup，不冒充整卡 HBM 或整次启动峰值。共用工具的 12 项 CPU/mock（含实际 spawn 控制流及 W4A8 启动参数）回归通过，主仓 LLM 全部 116 项测试通过；NPU 采集结果见下述用户回传。命令和完整性边界见 [LLM 说明](../llm/README.md#w4a4-加载峰值记录)。
- **用户加载内存对照**：同一采集工具汇总的 TP rank 0 / logical device 0 / target 两条记录均为 `ok`（完整加载窗口）。修改前 `745da0dccd45`：peak allocated/reserved **65.964 / 66.139 GiB**，end allocated/reserved **19.505 / 20.166 GiB**；修改后 `831438498f89`：**22.541 / 22.904 GiB**、**19.499 / 20.129 GiB**。按显示精度，allocated 峰值减少 **43.423 GiB（约 65.83%）**，reserved 峰值减少 **43.235 GiB（约 65.37%）**，结束 allocated 基本不变。记录来源为用户输出 `before-20261030-143224-tAgZ0O` / `after-20261030-142337-S79Fwq`，不是本机执行；汇总未展示完整配置/物理设备映射，仍需保留原始 JSON 与 server.log 作为复核依据。
- 10-30 对照支持该组修改降低加载期临时占用的结论。逐个源缓冲的释放、完整启动峰值及模型推理各需独立证据。作者后来[汇总八条行内意见和正式 review 的第九项，并补充 GSM8K](https://github.com/sgl-project/sglang/pull/32602#issuecomment-6516855371)：部署用户回报在线 W4A4 为 95.60%，引用 #43739 的 BF16 对照为 96.13%。逐次服务版本、原始评测配置和日志未附，11-19 PR head 的精度仍待核实。
- 11-27 用户回报在线 W4A4 的最新一轮 GSM8K 真机结果为 **95.98%**，已补入 PR 验证记录。
- `llm/diagnostics/probe_w4a4_layout.py` 提供单次真实算子检查：每次只选一个 layout/source，输出 format/dtype/shape/stride 和数值差异至 `llm/logs/`；离线输入为合成 packed uint8，不是 ModelSlim checkpoint 验收。当前已收到 current/ND 两份报告，不继续扫 cast 参数。探针冷导入顺序错误已在主仓 `508e14d` 修复，2 项 CPU 导入契约回归通过；NPU 执行证据来自用户，不是本机执行。

### 其他已报告功能

| 场景 | 证据 | 不包含 |
| --- | --- | --- |
| Qwen3.5 Dense 离线 W8A8 TP2 | 10-16 用户运行普通脚本正常，主观输出质量正常；未附 SHA | TP4/all、数值等价、性能 |
| G2.1 在线/离线 Dense W4A8 | 10-14 用户确认启动/请求正常；原共享实现 `24e100f1e8`，离线载体 `2ef4c276be`；在线 27 个视觉 fc2 的 K=4304 保留 BF16 回退 | 全视觉 W4A8、新发布 head、数值等价与性能 |
| G2.2 Wan2.2 I2V 离线 MXFP8 | 10-14 用户反馈成功生成且观感正常；原实现 `6eb8e1dd1c`；已有日志为 1280×704、SDPA、CPU offload | 后续尺寸、MXFP8 attention、新发布 head、独立 warmup/数值/性能 |
| G2.3 局部能力试点 | 10-14 用户反馈同一 I2V 场景输出正常；原实现 `d6a46f90d9` | 全部 17 条能力、MoE/TP/EP/非法配置分支、新组合 head |

原 G2 版本已转为远端归档 tag，见 [分支表](branches.md#g2-runtime-record)。已跳过的数值对照不再作为部署前置。曾出现的 graph/乱码问题在停止并重启服务后正常，根因未证实，不保留禁 graph 作为通用处方。

<a id="g23-handoff"></a>

### 现成入口

- LLM 命令在 `llm/` 执行：`bash ./qwen3.5_dense_online_w4a8.sh 0` 或 `bash ./qwen3.5_dense_offline_w4a8.sh 0`。离线默认权重 `/mnt/share/weight/Qwen3.6-27B_mxfp-w4a8-0821`；在线默认模型不同，对照须选同模型版本。
- Diffusion 在 `diffusion/` 执行：`bash ./i2v_offline_mxfp8.sh 0`。现成权重 `/mnt/share/weight/Wan2.2-I2V-A14B-Diffusers-MXFP8-G2`，无需重新下载/repack。
- 当前 I2V 脚本面向 #45550 自动 FA 验证，设置 MXFP8 attention 开关，不强制 backend；请求 1024×720、81 帧、40 步。必须看到 `Using MXFP8 quantized Ascend Flash Attention.` 并生成视频；fallback 成功不能算自动 MXFP8 FA 通过，旧 G2 结果不覆盖此配置。
- 服务器分支/安装由用户手动选择，脚本不切分支或改 PYTHONPATH。普通运行不追加性能或数值验收框架。

### NPU profiling（#47856）

- **11-17 评审重构与验证**：共享 `NPUTraceHandler.apply_patches()`、`get_on_trace_ready()`、`stop_capture()`；daemon 决策、同步/停止错误协调与解析提交集中到 helper。Diffusion 保留幂等和 rank 导出行为，`stop_on_error()` 隐藏异常清理的 NPU 差异；两个 SRT 入口保留原有 barrier 和非 daemon 原生解析。原独立 parser、状态文件、输出路径不变。Mac / Python 3.12 / torch 2.14.1 下，隔离无关 serving/model 导入后 **28 passed / 24 subtests passed / 4 Linux-only skipped**；4 项真实两 rank Gloo 最初被沙箱回环地址限制阻断，沙箱外绑定 `lo0` 后 **4 passed**。完整 pytest 因本机缺 Triton 在收集阶段阻断，不宣称标准服务器环境已通过。Ruff、isort、codespell、AST、注册测试和导入规则检查通过；Mintlify 构建通过，3 个警告来自未修改页面；链接检查仅报告 HEAD 中已有的 `cookbook/omni/intro.mdx` → `S2-Pro.mdx` 失效链接。日志在 PR worktree `.cache/pr47856/` 与 `docs/.cache/pr47856/`。
- **本次用户验收顺序**：先在已安装正式 PR 分支的 SGLang checkout 运行下面六份单测，再按 [Diffusion 采集命令](../diffusion/README.md#i2v-profiling)、[LLM 采集命令](../llm/README.md#llm-profiling-功能验证) 执行。NPU capture/parser 在本机测试中仍为替身，新版本 NPU 事件完整性、多卡、LLM 功能、精度和性能尚未验收。

```bash
python3 -m pytest -q \
  test/registered/unit/utils/test_torch_npu_patch_utils.py \
  test/registered/unit/observability/test_profile_analysis_npu.py \
  test/registered/unit/observability/test_npu_trace_handler.py \
  python/sglang/multimodal_gen/test/unit/profiling/test_diffusion_profiler.py \
  python/sglang/multimodal_gen/test/unit/profiling/test_diffusion_profiler_context.py \
  python/sglang/multimodal_gen/test/unit/profiling/test_diffusion_profiler_distributed.py
```

- **11-11 用户真机反馈与误报定位**：用户报告在 `junlin/diffusion-npu-profiler-review` 测试，回传 `mxfp8-20261111-161942-spS92f` 的生成日志及状态/解析日志；服务器未另附实际 HEAD、torch_npu/CANN 版本，本地发布候选定位见分支表。MXFP8、单 rank、1024×720 / 81 帧、2 步预热 + 2 步正式生成、全阶段采集，日志出现 `Using MXFP8 quantized Ascend Flash Attention.`。16:24:28 提交解析，16:24:29 保存视频，16:24:30 worker 退出；独立解析日志于 16:26:09 完成，`sglang_analysis.json` 为 `succeeded`、`error: null`，对应 `localhost.localdomain_209805_20261111162246645_ascend_pt/ASCEND_PROFILER_OUTPUT/trace_view.json` 的用户 `ls` 输出约 1.6 GB。结论仅为该场景生成完成及后台自动解析跨 worker 退出产出非空 trace，不是本机 NPU 执行；`RECORD` 警告仍存在，事件覆盖/完整性、多卡 NPU、LLM 真机、精度与性能未验收。
- **11-11 发布与本地回归**：旧版主仓脚本在生成返回时立即检查 trace，本地用已有异步两 rank fixture 复现与用户完全相同的报错；主仓 `632ab4a` 已提交推送 `wait_npu_profile.py`，只读等待状态，不重启解析，现有采集无需重跑。确认真机结果后，在原 PR worktree 普通快进并推送评审候选，保留 review 分支。相关 6 份 SGLang 测试本轮合计 **42 passed / 41 subtests passed**：39 项及子测试在沙箱内通过，3 项真实两 rank Gloo 最初在初始化时因回环地址解析失败，沙箱外绑定 `GLOO_SOCKET_IFNAME=lo` 后 **3 passed**；NPU capture/parser 仍为替身。另有等待脚本/进程生命周期 **10 passed / 2 subtests passed**。日志在主仓 `.cache/pr47856-review/publish-20261111-*.log`；不将历史 CUDA/NPU 验证扩写为本轮执行。

<a id="g6-performance-archive"></a>

## G6：性能研究归档

**2026-10-29 按用户要求暂停，后续独立 PR。** 当前 #43739 不含 TP 路由融合/阈值、GDN 输入复用或相应实验环境变量。旧工具已退出主仓，恢复点见 [归档版本](branches.md#performance-archive)；不要拿当前正式分支直接运行旧入口。

保留影响下一步判断的结论：

1. 缩 Mamba 池 `1582 → 872`、固定 KV `2828544` 后，ShareGPT 吞吐 `645.69 → 636.55 tok/s`，未显示端到端收益。不再推荐扫池容量；单轮也不证明显著回退。
2. 旧 Ascend950DT_9574 / CANN 9.1 / torch_npu 2.10.0.post4 的单 rank eager 合成 MoE，在 M=2048/7240 偏向拆分路由；新 9582 / CANN 9.2 / post7 则融合比拆分快约 **7–14%**。不能把旧阈值 2048 当通用优化，也不能单独归因于某个组件升级。
3. 新栈原始 token 先量化再路由候选只在大 M 比融合快约 **1–2%**，不足以接入服务。融合/拆分合成输出 relative L2 约 **0.0364–0.0367**（旧栈为 0）；预量化/拆分为 0。这不是模型准确率或 graph 等价结论。
4. 换机后用户报告明显卡顿消失；预热后 BF16 **1020.71**、阈值版 W4A8 **974.76**、W4A8 复测 **966.85 tok/s**。模型 token 总量相同，但完整服务 SHA/缓存对等性未独立证实；不能据此归因阈值，也没有稳定 serving 收益。`Critical` 在用户环境属正常现象，不作为测试门禁或停顿根因。
5. 旧 profile 的矩阵计算节省被路由/状态清零成本抵消；跨 rank/重叠算子累计时间不是 wall time。ITL 可能按 token 平摊，不是独立停顿次数；缺时间线无法证明共同 stall。

恢复时先固定同机同栈、实际服务 SHA、权重、TP、池容量和缓存/预热策略，再定位完整关键路径。候选需 serving 吞吐/延迟与精度/内存边界共同支持；无净收益就停止。当前不再安排新的 benchmark 或移植候选。

## 暂缓与维护

- Qwen-VL 预处理整理仍暂缓；已合入 #43309 的 resize 修复不重复提交。
- 更新只保留日期、来源/版本、结论、未测范围、下一步。原始日志用于当次诊断，长期结论不依赖可清理的 `.pi/` 路径。
- 接手先读 [AGENTS](../AGENTS.md)、本页和 [branches.md](branches.md)，不要从历史命令自动恢复实验。
