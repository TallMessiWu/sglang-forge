# SGLang 与 sgl-kernel-npu 上游贡献统计

**贡献者：[@TallMessiWu](https://github.com/TallMessiWu) · 统计期：2026-03-19 至 2026-12-25**

主要贡献方向是 Ascend NPU 的 LLM 与 Diffusion 量化，覆盖权重加载、推理执行和底层算子。两仓共提交 **51 个 PR，已合入 27 个**。目前担任三个量化目录的 CODEOWNER，正式评审过 **43 位作者提交的 50 个 PR**。

本文是截至统计日的快照。最新在途状态见 [上游 PR 全景跟踪 #41](https://github.com/TallMessiWu/sglang-forge/issues/41)。

## 贡献规模

| 上游仓库 | 自提 PR | 已合入 | Open 非 Draft | Open Draft | 关闭未合入 | 已合入新增 / 删除行 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [sglang](https://github.com/sgl-project/sglang/pulls?q=is%3Apr+author%3ATallMessiWu) | 46 | 24 | 6 | 6 | 10 | +10,848 / −921 |
| [sgl-kernel-npu](https://github.com/sgl-project/sgl-kernel-npu/pulls?q=is%3Apr+author%3ATallMessiWu) | 5 | 3 | 1 | 0 | 1 | +1,508 / −144 |
| **合计** | **51** | **27** | **7** | **6** | **11** | **+12,356 / −1,065** |

| PR 状态 | 数量 | 新增行 | 删除行 | 改动行（新增 + 删除） |
| --- | ---: | ---: | ---: | ---: |
| 已合入 | 27 | 12,356 | 1,065 | 13,421 |
| 开放中（含 Draft） | 13 | 28,285 | 1,491 | 29,776 |
| 关闭未合入 | 11 | 7,626 | 343 | 7,969 |
| **累计** | **51** | **48,267** | **2,899** | **51,166** |

按 GitHub 各 PR 的 diff 汇总，包含测试、文档、注释和配置。堆叠 PR 可能包含前置改动，替代 PR 也可能复用旧提交。**51,166 行是未去重的累计改动量**，不代表合入主干的代码量。27 个合入项中，21 个为功能、修复或重构，4 个为文档或注释，2 个为 CODEOWNERS 和 CI 权限变更。

## 已合入的主要工作

- **Ascend LLM 量化**：从 Qwen3 Dense 的 W8A8、W4A8、W4A4 扩展至 MoE，支持加载时将浮点权重转为 [W4A8](https://github.com/sgl-project/sglang/pull/43739) 或 [W4A4](https://github.com/sgl-project/sglang/pull/32602)。随后[统一在线与离线 W4A8 执行逻辑](https://github.com/sgl-project/sglang/pull/44363)，并支持 [Qwen3.5 ModelSlim gate/up 混合精度](https://github.com/sgl-project/sglang/pull/44364)。
- **Ascend Diffusion**：为 Wan2.2 增加 [MXFP8](https://github.com/sgl-project/sglang/pull/20922) 和 [MXFP4](https://github.com/sgl-project/sglang/pull/22338) 支持及使用文档，补齐 [MXFP8 Attention 的 Flash Attention 自动选择](https://github.com/sgl-project/sglang/pull/45550)，接入 [BreakableNPUGraph 分段图捕获](https://github.com/sgl-project/sglang/pull/54569)。
- **内核与框架协同**：在 sgl-kernel-npu 提供[可移植的 Gemma RMSNorm 接口](https://github.com/sgl-project/sgl-kernel-npu/pull/638)，支持 [Ascend 950 recurrent GDN](https://github.com/sgl-project/sgl-kernel-npu/pull/808)，修复 [cache_loc 输出视图大小](https://github.com/sgl-project/sgl-kernel-npu/pull/824)。框架侧修复了 [Qwen3.5 Dense 推理](https://github.com/sgl-project/sglang/pull/32745)、[GDN 在投机解码验证阶段的 BF16 SSM 状态类型](https://github.com/sgl-project/sglang/pull/40419)和 [NPU Profiler 的 trace 解析](https://github.com/sgl-project/sglang/pull/47856)。
- **Apple Silicon**：修复 [Diffusion MPS 内存统计](https://github.com/sgl-project/sglang/pull/53984)，使运行时能报告实际内存占用。

## 代码检视与社区维护

上游 [CODEOWNERS](https://github.com/sgl-project/sglang/blob/main/.github/CODEOWNERS) 列出了以下三个责任目录。[CI 权限配置](https://github.com/sgl-project/sglang/blob/main/.github/CI_PERMISSIONS.json) 允许触发 CI 及重跑失败任务。

- `python/sglang/srt/layers/quantization`
- `python/sglang/srt/hardware_backend/npu/quantization`
- `python/sglang/multimodal_gen/runtime/layers/quantization/`

| 统计项 | 数量 | 口径 |
| --- | ---: | --- |
| 参与他人的 PR | 52 | 50 个正式评审，另有 2 个仅参与会话讨论 |
| 正式 Review | 90 次 | 53 次 Approved、13 次 Changes requested、24 次 Commented |
| 行内检视意见 | 88 条 | 属于上述 Review，不与提交次数相加 |
| PR 会话区留言 | 99 条 | 其中 61 条为 CI 操作指令，涉及 29 个 PR |

按仓库和 PR 编号去重，排除自提 PR 下的互动。同一 PR 多轮复审分别计次。统计期内正式评审均来自 [SGLang](https://github.com/sgl-project/sglang/pulls?q=is%3Apr+reviewed-by%3ATallMessiWu+-author%3ATallMessiWu)，[sgl-kernel-npu](https://github.com/sgl-project/sgl-kernel-npu/pulls?q=is%3Apr+reviewed-by%3ATallMessiWu+-author%3ATallMessiWu) 未检索到正式评审。

### 代表性检视与跟进

| 检视原文 | 发现的问题 | 跟进结果 |
| --- | --- | --- |
| [#53727 · 融合 GMM](https://github.com/sgl-project/sglang/pull/53727#discussion_r4797283211) | 对照 Ascend C 内核发现 W4A8 的 K 对齐检查过宽，另涉及架构限制、MSD 补偿和静态检查位置。 | 作者将总 K 和每组 K 都限制为 64 的倍数，验证了执行与回退路径。4 个线程均已解决，PR 已合入。 |
| [#56385 · 融合算子配置](https://github.com/sgl-project/sglang/pull/56385#discussion_r4852811924) | 在首次执行时才检查配置冲突，可能等到权重加载后才报错。 | 作者确认将两项检查移至初始化，PR 已合入。 |
| [#56550 · 权重热更新](https://github.com/sgl-project/sglang/pull/56550#discussion_r4885113047) | 更换权重存储地址可能影响已捕获的图，且部分测试没有调用真实实现。 | 共 8 条行内意见，两轮要求修改后复审通过，PR 后续关闭，未合入。 |
| [#55174 · 可选算子依赖](https://github.com/sgl-project/sglang/pull/55174#discussion_r4796575239) | 缺少外部算子包时，RoPE 和 RMSNorm 回退路径可能改变计算行为；测试也可能误用本机 wheel。 | 作者逐项回复并修改，复审通过，PR 仍开放。该问题促成下文的 Optional Ops 提案。 |
| [#58891 · PagedMoE 专家卸载](https://github.com/sgl-project/sglang/pull/58891#discussion_r4959396748) | 分片加载器在权重就绪前就向设备复制数据，常驻缓存可能读到未初始化的权重。[重载路径](https://github.com/sgl-project/sglang/pull/58891#discussion_r4959396799)还会把全部专家权重暂存到设备上。 | 作者在 [`c2ff45f`](https://github.com/sgl-project/sglang/commit/c2ff45f5017f4356ff7b1546f1831325489a73ca) 将首次复制推迟到执行时，并让重载遵守卸载配置。[复审通过](https://github.com/sgl-project/sglang/pull/58891#pullrequestreview-6502985709)，两个线程仍未标记为已解决，PR 仍开放。 |
| [#56876 · Ideogram 量化与图像处理](https://github.com/sgl-project/sglang/pull/56876#discussion_r4959153523) | MXFP8 优化可能改变其他模型首尾块的 BF16 精度。[掩码改动](https://github.com/sgl-project/sglang/pull/56876#discussion_r4959153563)还使 `quality="exact"` 在 256×256 测试中产生了 120 个像素的差异。 | 要求将精度调整限定在 Ideogram，并保留精确模式原有的膨胀操作。两个线程均已解决，PR 仍开放。 |

## 在途工作与待重开项

13 个开放 PR 中，4 个面向 Ascend NPU，3 个涉及公共量化框架，6 个面向 Apple Silicon。7 个已提交评审，6 个仍为 Draft。

- 公共量化与 Apple Silicon 的 4 个 Draft 按前置 PR 合入顺序推进。依赖关系为 #58327 → #58334、#55912 → #55913、#55909 → #57338 → #57339。
- Ascend 的 2 个 Draft 中，[#60811](https://github.com/sgl-project/sglang/pull/60811) 接替已关闭的 #43740，继续核查混合批次 FIA 拆分的[热态输出差异](https://github.com/TallMessiWu/sglang-forge/issues/15)。[#60535](https://github.com/sgl-project/sglang/pull/60535) 在 #57029 关闭后改为按需启用 MindIE-SD 的 MXFP8 通信，待 [MindIE-SD !1227](https://gitcode.com/Ascend/MindIE-SD/pull/1227) 合入并[复验](https://github.com/TallMessiWu/sglang-forge/issues/57)。

11 个关闭未合入的 PR 中，仅 [#44366](https://github.com/sgl-project/sglang/pull/44366)（MXFP 能力预检）计划重开。[跟踪单 #14](https://github.com/TallMessiWu/sglang-forge/issues/14) 等待 [#44365](https://github.com/sgl-project/sglang/pull/44365) 合入后再推进。

## 后续计划

**Ascend NPU 是主要投入方向。** 将 NPU 开发和检视中暴露的共性问题提炼为公共框架改进。NVIDIA GPU 与 Apple Silicon 作为业余项目，重点改善 SGLang 在不同显存预算和硬件环境下的可用性。以下 RFC 编号来自[本仓研发计划 #13](https://github.com/TallMessiWu/sglang-forge/issues/13)，不代表上游已接受的提案。

### Ascend NPU：量化与推理优化

- **[HiFloat4（HiF4）RFC v4.1](rfc-sglang-ascend-hif4.md)** 的首期目标是支持 ModelSlim 离线 W4A4 Linear 与路由专家、W4A8 Linear 与共享专家，以及同一份权重的 DSpark。Indexer C4 单独验收。详见 [Spec #58](https://github.com/TallMessiWu/sglang-forge/issues/58)。提案尚未提交上游。
- **[MXFP 重构 #2](https://github.com/TallMessiWu/sglang-forge/issues/2)**：继续复用公共执行逻辑，完善权重生命周期管理、硬件能力预检与跨代适配，分别验证精度、显存和性能。
- **[RFC-04 · Diffusion 与通信量化](https://github.com/TallMessiWu/sglang-forge/issues/12)**：推进 Ulysses 和 Ring-SP 低比特通信，验证与 TeaCache、Cache-DiT、CFG Parallel 的组合，后续扩展到 SRT MoE 机内与跨机通信。

### 公共框架：减少跨平台重复实现

- **[在线量化重构 #33](https://github.com/TallMessiWu/sglang-forge/issues/33)**：对齐[上游量化路线图](https://github.com/sgl-project/sglang/issues/31783)，分离 `--online-quantization` 与 `--quantization`，统一主模型与投机解码草稿模型的配置规则，再迁移测试、文档和 Diffusion 入口。
- **[Optional Ops 提案 #22](https://github.com/TallMessiWu/sglang-forge/issues/22)**：计划发起上游架构讨论。统一可选算子包的导入规则：根包缺失时，有等价实现的算子可回退，必需算子在调用时明确报错；已安装但损坏的包不能被误判为未安装。先在 NPU 验证，再评估 CUDA、ROCm、XPU 等平台复用。
- **[RFC-01 · Diffusion 流式量化](https://github.com/TallMessiWu/sglang-forge/issues/9)**：按逻辑权重的加载进度及时量化，降低峰值显存，支持多组件独立量化、CPU Offload 和启动期能力检查。

### 其他平台：提升 SGLang 的跨硬件竞争力

- **[RFC-02 · NVIDIA GPU](https://github.com/TallMessiWu/sglang-forge/issues/10)**：在 RTX 5080 与 H20 上探索 DiT 的 NVFP4、MXFP4、FP8 推理，验证注意力后端选择、动态精度、缓存及 CUDA Graph 对显存和吞吐的影响。
- **[RFC-03 · Apple Silicon](https://github.com/TallMessiWu/sglang-forge/issues/11)**：完善 MPS 统一内存管理和低比特加载，推进 Metal Paged Decode Attention、MLX 单拷贝 KV 池及 8/4-bit KV Cache，降低长上下文推理的内存需求。

社区维护方面，持续承担 NPU 和量化相关的方案讨论、代码检视、CI 跟进与回归排查，并在获得相应权限后参与符合合入条件的 PR 的合并工作。

## 自提 PR 明细

### 已合入

| PR | 创建日期（UTC） | 新增 | 删除 | 标题 |
| --- | --- | ---: | ---: | --- |
| [sglang#54569](https://github.com/sgl-project/sglang/pull/54569) | 2026-12-02 | 998 | 43 | [Feat] [Ascend] diffusion: Support BreakableNPUGraph on Ascend NPU |
| [sglang#54558](https://github.com/sgl-project/sglang/pull/54558) | 2026-12-02 | 6 | 0 | [Chore] ci: Grant TallMessiWu CI permissions |
| [sglang#53984](https://github.com/sgl-project/sglang/pull/53984) | 2026-11-30 | 2 | 1 | [Fix] [Apple] diffusion/mps: Report real MPS current memory usage |
| [sglang#47856](https://github.com/sgl-project/sglang/pull/47856) | 2026-11-02 | 1658 | 66 | [Fix] [NPU] profiler: Fix patches and daemon trace parsing |
| [sglang#45550](https://github.com/sgl-project/sglang/pull/45550) | 2026-10-21 | 180 | 1 | [Fix] [NPU] diffusion: Auto-select FA for MXFP8 attention |
| [sglang#44364](https://github.com/sgl-project/sglang/pull/44364) | 2026-10-15 | 513 | 9 | [Fix] [NPU] qwen3.5: Support ModelSlim mixed gate/up precision |
| [sglang#44363](https://github.com/sgl-project/sglang/pull/44363) | 2026-10-15 | 367 | 87 | [Refactor] [NPU] quantization: Share online/offline W4A8 execution |
| [sglang#43739](https://github.com/sgl-project/sglang/pull/43739) | 2026-10-12 | 1456 | 136 | [Feat] [Ascend] quantization: Support online W4A8 MoE |
| [sgl-kernel-npu#824](https://github.com/sgl-project/sgl-kernel-npu/pull/824) | 2026-09-23 | 107 | 5 | [NPU] Size the cache_loc kernel's out_cache_loc view from the tensor |
| [sglang#40419](https://github.com/sgl-project/sglang/pull/40419) | 2026-09-20 | 351 | 5 | [Fix] [NPU] gdn: Resolve BF16 SSM state dtype for speculative verify |
| [sgl-kernel-npu#808](https://github.com/sgl-project/sgl-kernel-npu/pull/808) | 2026-09-17 | 583 | 19 | [NPU] Support recurrent_gated_delta_rule on Ascend 950 |
| [sglang#36768](https://github.com/sgl-project/sglang/pull/36768) | 2026-08-28 | 34 | 45 | [NPU] Use vendor-neutral wording in quantization comments |
| [sglang#34829](https://github.com/sgl-project/sglang/pull/34829) | 2026-08-14 | 16 | 19 | [NPU] Clean up quantization comments |
| [sgl-kernel-npu#638](https://github.com/sgl-project/sgl-kernel-npu/pull/638) | 2026-07-30 | 818 | 120 | [NPU] Add portable Gemma RMSNorm API |
| [sglang#32745](https://github.com/sgl-project/sglang/pull/32745) | 2026-07-29 | 501 | 29 | [Fix] [NPU] qwen3.5: Fix dense serving on Ascend 950 |
| [sglang#32602](https://github.com/sgl-project/sglang/pull/32602) | 2026-07-28 | 1247 | 113 | [Feat] [NPU] quantization: Support online W4A4 MoE |
| [sglang#32013](https://github.com/sgl-project/sglang/pull/32013) | 2026-07-22 | 23 | 29 | [llm][npu][quant] Fix ModelSlim MXFP4 packed weight loading |
| [sglang#31917](https://github.com/sgl-project/sglang/pull/31917) | 2026-07-21 | 3 | 2 | chore(codeowners): Update codeowners for NPU quantization |
| [sglang#30768](https://github.com/sgl-project/sglang/pull/30768) | 2026-07-10 | 627 | 42 | [llm][npu][quant] Add W8A8 MXFP8 quantization for Qwen3 MoE on Ascend NPU |
| [sglang#28505](https://github.com/sgl-project/sglang/pull/28505) | 2026-06-17 | 79 | 113 | [llm][npu][quant] Delegate MXFP8 dense scheme to kernel and use torch.ops.npu |
| [sglang#25904](https://github.com/sgl-project/sglang/pull/25904) | 2026-05-20 | 54 | 1 | docs(diffusion): add MXFP4 quantization docs |
| [sglang#24918](https://github.com/sgl-project/sglang/pull/24918) | 2026-05-11 | 41 | 8 | docs(diffusion): add MXFP8 quantization docs for Wan2.2 on Ascend NPU |
| [sglang#23795](https://github.com/sgl-project/sglang/pull/23795) | 2026-04-27 | 553 | 2 | [llm][npu][quant] Add W4A4 MXFP4 quantization support for Qwen3 Dense on Ascend NPU |
| [sglang#23650](https://github.com/sgl-project/sglang/pull/23650) | 2026-04-24 | 613 | 5 | [llm][npu][quant] Add W4A8 MXFP quantization support for Qwen3 Dense on Ascend NPU |
| [sglang#22352](https://github.com/sgl-project/sglang/pull/22352) | 2026-04-08 | 376 | 11 | [llm][npu][quant] Add W8A8 MXFP8 quantization support for Qwen3 Dense on Ascend NPU |
| [sglang#22338](https://github.com/sgl-project/sglang/pull/22338) | 2026-04-08 | 444 | 10 | [diffusion][npu][quant] Add MXFP4 quantization support for Wan2.2 Diffusion on Ascend NPU |
| [sglang#20922](https://github.com/sgl-project/sglang/pull/20922) | 2026-03-19 | 706 | 144 | [diffusion][npu][quant] Add MXFP8 quantization support for Wan2.2 Diffusion on Ascend NPU |

### 开放中

| PR | 创建日期（UTC） | 新增 | 删除 | 标题 |
| --- | --- | ---: | ---: | --- |
| [sglang#60811](https://github.com/sgl-project/sglang/pull/60811) · Draft | 2026-12-23 | 172 | 8 | [Perf] [NPU] attention: Opt in to split FIA for mixed batches on Ascend 950 |
| [sglang#60535](https://github.com/sgl-project/sglang/pull/60535) · Draft | 2026-12-22 | 411 | 4 | [Feat] [Ascend] diffusion: Opt into MindIE-SD MXFP8 Ulysses exchange |
| [sglang#58334](https://github.com/sgl-project/sglang/pull/58334) · Draft | 2026-12-15 | 4462 | 297 | [Feat] quantization: Add --online-quantization CLI and speculative draft symmetry |
| [sglang#58327](https://github.com/sgl-project/sglang/pull/58327) | 2026-12-15 | 1512 | 176 | [Refactor] quantization: Unify online quantization capabilities and config contract |
| [sglang#57339](https://github.com/sgl-project/sglang/pull/57339) · Draft | 2026-12-11 | 7351 | 259 | [Feat] [Apple] mlx/kv_cache: Support 8-bit and 4-bit group-quantized KV cache with Metal paged decode |
| [sglang#57338](https://github.com/sgl-project/sglang/pull/57338) · Draft | 2026-12-11 | 3812 | 119 | [Perf] [Apple] mlx/kv_cache: Enable single-copy pool-direct KV lifecycle for paged decode |
| [sglang#55913](https://github.com/sgl-project/sglang/pull/55913) · Draft | 2026-12-07 | 4685 | 380 | [Feat] [Apple] diffusion/quantization: Support online int8_wo and int4_wo weight-only quantization |
| [sglang#55912](https://github.com/sgl-project/sglang/pull/55912) | 2026-12-07 | 923 | 62 | [Feat] diffusion/loader: Quantize online weights on logical parameter completion |
| [sglang#55909](https://github.com/sgl-project/sglang/pull/55909) | 2026-12-07 | 2651 | 73 | [Perf] [Apple] mlx: Implement native Metal paged decode attention over MlxAttentionKVPool |
| [sglang#54063](https://github.com/sgl-project/sglang/pull/54063) | 2026-11-30 | 432 | 21 | [Feat] [Apple] diffusion/mps: Integrate MPS into unified-memory shared-pool management |
| [sglang#53785](https://github.com/sgl-project/sglang/pull/53785) | 2026-11-28 | 1549 | 29 | [Feat] [Apple] diffusion/gguf: Support GGUF offline quantized checkpoints on MPS |
| [sgl-kernel-npu#1111](https://github.com/sgl-project/sgl-kernel-npu/pull/1111) | 2026-11-27 | 127 | 7 | [Fix] [NPU] gdn: Align chunk_gated_delta_rule keyword-only schema and forwarding |
| [sglang#44365](https://github.com/sgl-project/sglang/pull/44365) | 2026-10-15 | 198 | 56 | [Refactor] [NPU] diffusion: Reuse shared MXFP8 linear execution |

### 关闭未合入

| PR | 创建日期（UTC） | 新增 | 删除 | 标题 |
| --- | --- | ---: | ---: | --- |
| [sglang#57029](https://github.com/sgl-project/sglang/pull/57029) | 2026-12-10 | 1467 | 22 | [Perf] [Ascend] diffusion: Support zero-dequant MXFP8 Ulysses QKV exchange on Ascend 950 |
| [sglang#53714](https://github.com/sgl-project/sglang/pull/53714) | 2026-11-28 | 199 | 6 | [Fix] [Apple] diffusion/mps: Report real MPS allocated memory and cap budget by Metal recommendedMaxWorkingSetSize |
| [sglang#44366](https://github.com/sgl-project/sglang/pull/44366) | 2026-10-15 | 1408 | 100 | [Feat] [NPU] quantization: Add MXFP capability preflight |
| [sglang#43740](https://github.com/sgl-project/sglang/pull/43740) | 2026-10-12 | 863 | 20 | [Perf] [NPU] attention: Split mixed chunked-prefill FIA into prefill/decode calls on Ascend 950 |
| [sgl-kernel-npu#823](https://github.com/sgl-project/sgl-kernel-npu/pull/823) | 2026-09-23 | 19 | 19 | [NPU] Build recurrent_gated_delta_rule on Ascend 950 (registration only) |
| [sglang#34387](https://github.com/sgl-project/sglang/pull/34387) | 2026-08-11 | 1087 | 34 | [WIP][llm][npu] Split mixed chunked-prefill FIA into prefill/decode calls on Ascend 950 |
| [sglang#32908](https://github.com/sgl-project/sglang/pull/32908) | 2026-07-30 | 497 | 8 | [NPU] Add capability-based Gemma RMSNorm dispatch |
| [sglang#32776](https://github.com/sgl-project/sglang/pull/32776) | 2026-07-29 | 143 | 0 | [Platform] Add typed device feature capabilities |
| [sglang#32601](https://github.com/sgl-project/sglang/pull/32601) | 2026-07-28 | 562 | 59 | [WIP][llm][npu][quant] Add W4A8 MXFP quantization support for Qwen3.5 MoE on Ascend NPU |
| [sglang#32266](https://github.com/sgl-project/sglang/pull/32266) | 2026-07-24 | 499 | 24 | [WIP][llm][npu][quant] Fix offline W8A8 MXFP8 quantization for Qwen3.5 on Ascend NPU |
| [sglang#32155](https://github.com/sgl-project/sglang/pull/32155) | 2026-07-23 | 882 | 51 | [WIP][llm][npu][quant] Add W8A8 MXFP8 quantization support for Qwen3.5 on Ascend NPU |
