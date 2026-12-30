# Wan2.2 量化、特征缓存与 CFG 并行验收

本页对应 [R4.3a](https://github.com/TallMessiWu/sglang-forge/issues/59)、[R4.3b](https://github.com/TallMessiWu/sglang-forge/issues/60)、[R4.3c](https://github.com/TallMessiWu/sglang-forge/issues/61) 和 [R4.3d](https://github.com/TallMessiWu/sglang-forge/issues/62)。**以下组合均待 Ascend 950DT 真机验收。** 计划、CPU 模拟和历史 USP 结果都不能作为部署推荐依据。

## TI2V 原生 TeaCache 与共享参数复验

使用 [SGLang TI2V 分支](https://github.com/TallMessiWu/sglang/tree/junlin/wan22-ti2v-teacache)，核实实际导入路径，按下方要求设置 `SGLANG_REV`、`CANN_VERSION` 和原始权重目录。无需离线权重或外部校准文件。以下命令在 `diffusion/` 下运行，设备号用已分配的物理卡号替换。使用新的输出目录。

```bash
python3 ./npu/wan22_tea_eval.py plan --devices "$FIRST" "$SECOND"
python3 ./npu/wan22_tea_eval.py run outputs_tea_eval --devices "$FIRST" "$SECOND"
python3 ./npu/wan22_tea_eval.py report outputs_tea_eval > outputs_tea_eval/report.json
```

默认 6 个全新提示词和 seed，单卡串行与双卡并行 CFG 各运行 BF16、运行时 MXFP8 和 MXFP4，共加载 6 次、生成 96 次，编码前 RGB 约 19.6 GiB。可用 `--precision mxfp8` 或 `--precision mxfp4` 分组，每组保留自己的 BF16 对照。并发组使用不同目录、设备和互不重叠的 `--port-base` 至其后 3 个端口。

每条输入先关缓存，再仅打开 TeaCache 开关。量化组另测显式传入 BF16 参数。汇总在同一版本环境执行，核对各 rank 实际参数和残差来源。比较 `vs_off`、`vs_bf16`，重点检查共享组的 `same_steps` 和 `vs_native`。时间嵌入仅由时间步决定，相同步表可能得到相同决策。即使共享与原生输出一致，也要逐提示词检查相对关缓存的运动和细节变化。这里只做带探针的画质验证，不用耗时作加速结论。

## 先确认范围

在 Forge 的 `diffusion/` 目录运行。预览只需 Python，无需设备或权重。默认仅测 TI2V-5B 的 Cache-DiT。传入 `--profiles` 才加入独立的 TeaCache 对照。

```bash
python3 ./npu/wan22_cache.py plan --precision mxfp8
python3 ./npu/wan22_cache.py plan --calibration
python3 ./npu/wan22_cache.py plan --tasks t2v i2v --devices 0 1 2 3 4 5 6 7
```

| 任务 | DiT 权重来源 | 输入与引导强度 | 可验收的缓存策略 |
| --- | --- | --- | --- |
| `ti2v`，TI2V-5B | BF16，MXFP8 和 MXFP4 各测运行时权重量化与离线预量化权重 | 纯文本，704×1280，5.0 | 关闭、Cache-DiT、单独校准的 TeaCache |
| `t2v`，T2V-A14B | BF16，运行时 MXFP8 | 纯文本，720×1280，高噪声 4.0、低噪声 3.0 | 关闭、Cache-DiT |
| `i2v`，I2V-A14B | BF16，离线 MXFP8 | 固定图片，720×1280，高低噪声均为 3.5 | 关闭、Cache-DiT |

尺寸按高×宽列出。正式请求固定 81 帧、40 步、seed 42。TI2V 在首卡串行执行 CFG，再用两卡分别计算正负分支，SP=1。A14B 八卡方案见下节。固定 BF16 注意力、TP=1、eager 执行，关闭分段图捕获以免 Cache-DiT 被禁用。两种缓存分开测。A14B 的 TeaCache 未校准，MXFP4 也不在这轮 A14B 矩阵内。

## 权重与环境

在同一台机器上使用已分配的空闲 Ascend 950DT，TI2V 用两张，A14B 用八张。示例卡号为 0、1，按实际分配替换。脚本不清卡。运行环境需安装相互匹配的 CANN、PyTorch、torch_npu、sgl-kernel-npu 和带 Diffusion 依赖的 SGLang。当前 [NPU 依赖配置](https://github.com/sgl-project/sglang/blob/5c7b970d928116796985ff1ef37cc28f38b93e22/python/pyproject_npu.toml) 指定 cache-dit 1.3.5 和 scikit-image 0.25.2。图像处理与拟合需 Pillow 和 NumPy。

在当前终端设置 `SGLANG_REV` 为实际安装的 SGLang 提交号，`CANN_VERSION` 为实际运行版本。两者缺失会导致报告无法确认环境。记录每个模型的权重版本，校准与验收期间保持模型目录和内容不变。运行时量化与 BF16 共用原始权重，离线权重需带 ModelSlim 的 `quant_model_description.json`。

| 路径覆盖变量 | 默认目录名，均位于 `/mnt/share/weight/` |
| --- | --- |
| `TI2V_MODEL_PATH` | `Wan2.2-TI2V-5B-Diffusers` |
| `TI2V_MXFP8_MODEL_PATH` | `Wan2.2-TI2V-5B-Diffusers-mxfp8` |
| `TI2V_MXFP4_MODEL_PATH` | `Wan2.2-TI2V-5B-Diffusers-mxfp4` |
| `T2V_MODEL_PATH` | `Wan2.2-T2V-A14B-Diffusers` |
| `I2V_MODEL_PATH` | `Wan2.2-I2V-A14B-Diffusers` |
| `I2V_MXFP8_MODEL_PATH` | `Wan2.2-I2V-A14B-Diffusers-MXFP8-G2` |

## A14B 八卡验收

明确传入八个互不重复的物理卡号，只选择 t2v 或 i2v。每个模型独占八卡，依次运行，等待上一组释放设备后再启动下一组。旧的一卡和两卡入口仍会从单卡开始，A14B 验收请勿沿用。

```bash
python3 ./npu/wan22_cache.py run outputs_t2v_8p --tasks t2v --devices 0 1 2 3 4 5 6 7
python3 ./npu/wan22_cache_report.py outputs_t2v_8p > outputs_t2v_8p/report.json
python3 ./npu/wan22_cache.py run outputs_i2v_8p --tasks i2v --devices 0 1 2 3 4 5 6 7
python3 ./npu/wan22_cache_report.py outputs_i2v_8p > outputs_i2v_8p/report.json
```

每个模型加载 4 次，每次预热 4 步，正式生成共 18 次。仅运行 SP4 × CFG2。按传入顺序，前四张和后四张各为一个 Ulysses 组，分别计算正、负分支。报告检查八个 rank 的分组、双专家驻留策略及组内执行一致性，每个分支每一步只计一次。40 步共 80 次逻辑前向。

SP 只分摊序列计算。BF16 对两个 DiT 使用组件级 CPU 卸载，MXFP8 的 DiT 常驻设备，两者都启用编码器和 VAE 卸载。关闭 FSDP 和逐层卸载。启动前检查主机可用内存和容器上限，八个进程各自可能持有权重副本。以实际加载、专家切换和解码峰值判断能否运行。跨精度计时包含卸载开销差异，缓存收益只比较同精度的开关结果。本矩阵无法单独衡量 CFG 并行收益。

### 分精度执行与预热诊断

若 BF16 卸载阻塞了后续请求，按以下方式拆开执行。每个命令独占八卡，使用新目录。I2V 将示例中的 `t2v` 全部换成 `i2v`。同模型两次运行须保持权重版本、软件栈、输入、采样和物理卡顺序一致。

```bash
python3 ./npu/wan22_cache.py run t2v_mx --tasks t2v --only mxfp8 --devices 0 1 2 3 4 5 6 7
python3 ./npu/wan22_cache_report.py t2v_mx > t2v_mx/report.json
python3 ./npu/wan22_cache.py run t2v_bf --tasks t2v --only bf16 --devices 0 1 2 3 4 5 6 7
python3 ./npu/wan22_cache_report.py t2v_bf > t2v_bf/report.json
python3 ./npu/wan22_cache_report.py t2v_mx --bf16-root t2v_bf > t2v_paired.json
```

每个精度独立加载两次，生成 9 次。单精度报告的 `complete` 仅表示所选范围的证据完整，`paired_complete` 为假。独立 MXFP8 报告保留同精度 `vs_off`，`vs_bf16` 为空。两组均有结果后通过 `--bf16-root` 离线复核，不重复生成。I2V 分别验证两份固定图片。配对完成也需要另行判断画质和收益。

八卡每个进程的 `warmup/rank-*.jsonl` 按事件写入分组、驻留模式、步号、选中的专家、组件操作及内存采样。检查 `first_copy` 和 `copy_failed` 的源设备、目标设备、`non_blocking` 和单个张量字节数。只有实际观察到跨设备复制时才有这些字段。缺少复制记录时结合原始日志排查，不据此推断同步策略。主机指标按 Linux 可读取的 RSS、PSS 和 MemAvailable 记录，单位 KiB。预热记录不进入正式统计，`request_returned` 只表示工作进程返回，仍须检查请求结果与退出码。

## TI2V 从单模型到全矩阵

先用一个新的结果目录核对 TI2V 的 MXFP8 路径。只传 `--devices 0` 可缩小到串行 CFG，`--source online` 可仅测原始权重和运行时量化。缩小范围后报告仅代表选中的组合。

```bash
python3 ./npu/wan22_cache.py run outputs_cache_mxfp8 --precision mxfp8 --devices 0 1
python3 ./npu/wan22_cache_report.py outputs_cache_mxfp8
```

然后采集 TI2V 的无缓存轨迹并拟合。5 种权重各用 6 组独立的提示词和 seed，单卡串行记录正负分支的相邻步相对 L1 距离。按精度和权重来源分别拟合四次多项式。默认以索引 5 至 38 的跳步窗口内约 25% 跳步为回放目标，首 5 步和最后一步完整计算。此目标仅供初筛，不能直接推断画质和提速。更改 `--target-skip` 时另存一份参数供对照。

```bash
python3 ./npu/wan22_cache.py calibrate outputs_cache_cal --devices 0
python3 ./npu/wan22_teacache.py fit outputs_cache_cal --output outputs_cache_cal/profiles.json
```

确认校准结果有效后，另起新目录运行 TI2V 验收。校准 30 次，正式生成 140 次，分别加载模型 5 次和 20 次。每次加载后先做一次 4 步预热。

```bash
python3 ./npu/wan22_cache.py run outputs_cache_all --tasks ti2v \
  --profiles outputs_cache_cal/profiles.json --devices 0 1
python3 ./npu/wan22_cache_report.py outputs_cache_all > outputs_cache_all/report.json
```

单独复核 TeaCache 时只指定 `ti2v`，在 `--profiles` 外加 `--tea-only`。默认 Cache-DiT 残差阈值为 0.24，调整 `--rdt` 后保留新旧两批结果。每个进程默认超时 3600 秒，必要时用 `--timeout` 调整。遇到超时或失败请保留原目录并查看对应的 `run.log`，重新运行使用新目录。

## 复核证据和部署边界

1. 保留 `plan.json`、每个进程的 `job.json`、`run.log`、逐请求的 `rank-*.json`、`result.json` 和 `frames.npy`。I2V 将 [固定素材](assets/gyro.jpg) 等比缩放、补黑边为结果目录内的 `input.png`。迁移时保留该文件，汇总会重建参考图并逐像素核对。若不一致，先核对原素材和 Pillow 环境。
2. `probe` 进程在同一模型实例上依次关闭、开启、再关闭缓存。核对正负分支逐步执行及合并、实际量化方法、跳过的计算、关缓存前后输出。A14B 的 `experts` 应同时出现高噪声 `transformer` 和低噪声 `transformer_2`，分别审查首步、跳步和方法。缺少分支、回退、零命中和跨请求污染需单列。
3. `timing` 进程单独计时，默认每种模式交错运行 3 次。报告的去噪耗时取各卡去噪阶段首尾 NPU 事件时长的最大值，端到端耗时取 SGLang 请求计时，显存取各卡分配峰值中的最大值。保留原始主机计时供排查异步下发。比较中位数和最小至最大区间，单轮速度变化或区间重叠不足以认定稳定加速。
4. 只在同模型、同输入和同 CFG 方式内比较。先看同精度关缓存的 `vs_off`，再看 BF16 关缓存的 `vs_bf16`。结合编码前 RGB 的 PSNR、SSIM、相邻帧变化误差 `temporal_mae`、单色帧和冻结帧检查画质，并人工复核运动、细节和时序。缓存与基线间允许有损差异。
5. `complete=true` 表示计划内证据校验完成。部署结论另按组合记录，只有画质达标且多轮端到端耗时稳定下降的组合可推荐。零命中、实测画质问题、回退或无净收益的组合列为受限并注明原因，明确拒绝的配置列为不支持。缺证、未校准或未实测的组合保留为未验证。

## 八卡卸载策略对照

用 [SGLang 1fab828f](https://github.com/TallMessiWu/sglang/commit/1fab828f01dfc7609934ceddec05911211140b66) 和上述环境。先核对实际导入路径及 `SGLANG_REV`、`CANN_VERSION`。该版本公开的 `snapshot-offload` 选项仅允许独立显存 CUDA。Forge 只在隔离的实验进程里给两个 DiT 选择底层 `SnapshotOffloadStrategy`，不额外申请锁页预算。此实验不能作为 Ascend 已支持该部署选项的证据。

在 `diffusion/` 目录运行。八卡独占，固定物理卡顺序。将 OUT 设为项目 tmp 下尚不存在的短路径。默认 T2V，另测 I2V 时换新目录并将全部命令改成 `--task i2v`。

```bash
args=(--task t2v --devices 0 1 2 3 4 5 6 7)
python3 npu/wan22_offload.py plan "${args[@]}"
python3 npu/wan22_offload.py micro "$OUT" "${args[@]}"
# 检查 micro.json、进程退出码、主机内存和设备释放后再执行模型
python3 npu/wan22_offload.py model "$OUT" "${args[@]}"
python3 npu/wan22_offload.py report "$OUT" "${args[@]}"
```

- 组件对照每种策略新启八个进程，各进程只看一张卡。每卡使用单个 BF16 权重张量，从 64、256 到 1024 MiB 逐级测试。每档预热一轮、正式五轮，每轮分别做单独释放、释放完成后计算、提交释放后在另一条流计算三次往返。每次都校验设备和 CPU 数据。独立计算为 8 次 4096 阶 BF16 矩阵乘。重叠收益只反映这段合成负载。禁止把异步对照放大到完整专家。
- 每轮取八卡最慢值再汇总中位数与范围。`submit_ms` 到主机调用返回，`release_ms` 等到设备同步完成。`gib_s` 按单卡权重字节数除以完成耗时计算。快照恢复 CPU 存储，不计算 D2H 带宽。`load_ms` 包含准备快照与 H2D。Linux `rss_peak_kib` 为进程启动以来的高水位，各大小共享进程。同步记录主机 MemAvailable、容器内存和设备 HBM，不能直接把各进程 RSS 加总当作实际主机占用。
- 整模型固定 BF16、SP4 × CFG2、关闭特征缓存。按同步、快照、快照、同步加载四次，每次预热 4 步后生成两次 40 步视频。首尾两组分别与相邻快照组的同序号请求配对。检查八个 rank 实际卸载两个专家，快照路径核对首个参数的 CPU 存储恢复，所有编码前 RGB 必须与首个同步结果逐像素一致。`e2e` 和 `denoise` 单位为毫秒，`peak_mb` 单位为 MiB。保留相同目录和权重路径以重算报告。
- 组件实验和每次模型加载前，分别要求主机与 cgroup 可用内存至少 32 和 1024 GiB（扣除可回收文件缓存的影响）。这是针对上一轮机器的保守实验门槛，不保证没有 OOM。出现 207001、系统异常、数据不一致或进程残留时停止，保留原目录。完整模型只比较同步与快照，不能据此断言同步相对异步的端到端损益。
