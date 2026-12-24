# MindIE-SD 完整 USP 多卡对照

## 送审分支的 parallel 探针

见[四卡复验](wan22_usp_batch.md#四卡复验)。使用 `probe --parallel` 时，`MINDIESD_SRC` 或 `--sdk-root` 指向单个 MindIE-SD Git 仓库，脚本以固定提交核对已加载的关键文件。无需旧版 SDK 目录。S 和 B 分别复用自己的 `ParallelState`，通过 `distributed_mxfp8_attention` 交错测原精度通信和打包通信。默认预热 3 轮、正式 12 轮，`--repeat` 要求正偶数。每两轮的顺序为 SB、BS。

先逐卡对照全局 `quant_attention` 的 FIA 载荷、有效缩放字节和输出。S 要求四次原精度 All-to-All。B 要求一次定长打包交换和一次原精度输出交换，仅在存在跨卡 V 块时允许一次 FP32 MAX 归约。任一卡不满足复用条件时停止。

单批次精度检查还会比较合并后的 FIA 输出与反向 All-to-All 发送张量的起始地址。若输出连续却额外拷贝，检查失败。每个 rank 记录 `output_contiguous` 和 `output_send_shared`，摘要显示各组复用存储的 rank 数。该检查不覆盖通信库内部拷贝，正式计时不安装这些钩子。性能数据取每轮最慢 rank，分段计时单独采集。`--mock` 仅验证 CPU/Gloo 流程。

## 历史三版本对照

[第一层验收 #51](https://github.com/TallMessiWu/sglang-forge/issues/51) 使用公开的 `usp_attention`，独立比较基线、同步 V 块最大值的 B 和原精度边界的 A。本页只测注意力，Wan2.2 端到端选型另见 [#55](https://github.com/TallMessiWu/sglang-forge/issues/55)。

## 单次启动探针

只想测一个形状时，从 Forge 的 `diffusion/` 运行 `probe`。一次启动一个进程组，每卡一个进程。无需模型权重、SGLang 服务或视频生成。计划预览无需安装 Torch 或 SDK。

```bash
python3 ./npu/mindie_usp.py probe --dry-run
# 激活下表的 B 环境，SD_ROOT 指向三份源码的共同父目录。按实际分配填写卡号。
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python3 -m torch.distributed.run --standalone \
  --nproc-per-node=4 ./npu/mindie_usp.py probe --sdk-root "$SD_ROOT"
```

- `SD_ROOT` 下的 `baseline/`、`B/`、`A/` 分别指向下表三个可信源码根目录，每个目录中都有 `mindiesd/layers/usp.py`。可用目录软链接。B 提供共享原生插件、量化与 FIA 算子及 MAX 辅助函数。探针在隔离的 Python 命名空间中加载三个版本的 USP，检查公共 FIA 文件、B 的安装内容和候选标识。启动前自行核对源码提交，报告的 `expected_builds` 是预期值。
- 默认 T2V 四卡主尺寸为每卡 `[1,18480,40,128]`，BF16 输入、在线旋转、每次 FIA 最多 4 个头。实际卡数由 torchrun 决定，支持 2/4/8 卡。`--task ti2v|t2v|i2v` 只选几何形状，两种 A14B 的形状相同。`--aligned` 选对齐尺寸。`--rotation online|offline|disabled` 控制是否在计时内旋转、预先旋转或跳过旋转。
- 用同一份分片先对照普通全局序列 `quant_attention`。参考字节仅暂存在主机内存，A14B 主尺寸全机约 1.8 GiB，另留张量和运行时空间。任一卡路径、载荷、有效缩放或输出错误均停止计时。通信或算子异常直接退出。
- 每组预热 3 次，默认交错计时 12 轮，每轮 S/B/A 各一次，六种排列轮换。`--repeat` 为 6 的正整数倍。单独再跑 6 轮阶段诊断。各轮完整 USP 取最慢卡，配对胜次数 `paired_wins` 和中位节省毫秒 `paired_saved_ms` 按同轮 S 减候选计算。`saved_pct` 比较两者中位数，`gap_ms` 为 S 最小值减候选最大值。正值表示候选更快。
- 每次在 `outputs_usp_probe/` 下新建目录，`result.json` 保留各卡明细，成功时另写 `summary.md`。可用 `--root` 指定父目录。`--mock` 只测缩小输入的 Gloo 通信及模拟算子，输出显式标为 mock。探针共用同一运行时，只用于定位开销，不能替代下方三套独立构建验收或端到端选型。

### 分开测量 B 的两步优化

用 `probe --b-steps` 在同一进程组内交错比较四个版本。仍激活原始 B 的安装环境，共用它的原生插件。无需重装 SDK 或加载模型。按提交导出以下源码到新的 `SD_ROOT`，每个子目录直接包含 `mindiesd/`。

| 标签 | 子目录 | MindIE-SD 提交 | 用途 |
| --- | --- | --- | --- |
| S | `baseline` | `161f821` | 原精度交换基线 |
| B0 | `B` | `44aaa89` | 原始 B，同步跨卡 V 最大值 |
| B1 | `B1` | `bef33d0` | 在 B0 上缩短临时张量生命周期，跳过零长度的 V 缩放补齐 |
| B2 | `B2` | `5faa90e` | 在 B1 上按 FIA 头分块直接恢复 Q/K 载荷及缩放 |

从 `diffusion/` 执行，示例使用八卡 T2V 主尺寸。启动前核实四份源码的提交、已安装的 B0 和卡序。`expected_builds` 记录预期提交，脚本还会检查共享文件和各版本实现特征。

```bash
WORLD_SIZE=8 python3 ./npu/mindie_usp.py probe --b-steps --dry-run
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 -m torch.distributed.run --standalone \
  --nproc-per-node=8 ./npu/mindie_usp.py probe --b-steps --sdk-root "$SD_ROOT"
```

- 每组默认预热 3 次、正式计时 12 轮，另做 6 轮阶段诊断。`--repeat` 为 4 的正整数倍。每 4 轮中各版本在每个位置各出现一次，轮内每对相邻版本的先后顺序均衡。默认前后各 6 轮各自不完全平衡，分段配对结果只用于观察波动。
- 八卡每组每卡核对 240979200 字节，按 4+1 个头调用两次 FIA。S 执行 4 次 All-to-All。三个 B 版本的两次 All-to-All 输入依次为 146362880 和 94617600 字节，另有一次 122880 字节的 MAX。任一版本未通过逐位与路径检查时，所有版本一起跳过计时。
- 比较 B1 对 B0 可观察第一步的影响，B2 对 B1 衡量直接分块恢复的影响，B2 对 B0 衡量两步总效果。对 S 的比较反映相对原精度通信的收益。配对节省为同轮对照耗时减候选耗时，正数表示候选更快。报告保留每轮最慢 rank，显存增量按同一卡同一次调用的分配峰值减调用前分配量计算。
- 此对照仅用于定位开销。保留原 `probe`、`run`、`compare` 的三组构建，不能用 B1 或 B2 替换原验收记录。

### 五组对照，单独测量 Q/K 分块恢复

用 `probe --b-factorial` 检查两个改动分别带来的收益。复用上节的四份源码和原始 B0 安装环境，增加 `$SD_ROOT/B3/mindiesd/`。B3 来自个人 GitCode fork 的 `junlin/mindie-mxfp8-usp-b3`，父提交必须是 B0。五组模式与 `--b-steps` 互斥。S 仍为原精度通信基线。

| 临时张量生命周期 | 先恢复完整 Q/K | 直接按 FIA 头分块恢复 Q/K（M2） |
| --- | --- | --- |
| 原始 | B0 · `44aaa89` | B3 · `9d8b269` |
| 缩短生命周期并跳过零长度缩放补齐（M1） | B1 · `bef33d0` | B2 · `5faa90e` |

从 `diffusion/` 运行。示例只启动一次八卡 T2V 主尺寸探针。

```bash
WORLD_SIZE=8 python3 ./npu/mindie_usp.py probe --b-factorial --dry-run
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 -m torch.distributed.run --standalone \
  --nproc-per-node=8 ./npu/mindie_usp.py probe --b-factorial --sdk-root "$SD_ROOT"
```

- 默认每组预热 3 次、正式交错 20 轮、独立阶段诊断 10 轮。`--repeat` 须为 10 的正整数倍。每 10 轮中五个版本在每个位置各出现两次，轮内每种有方向的相邻组合也各出现两次。默认前后半段各有一个完整周期。
- 八卡共 40 份逐位与路径检查。四个 B 版本必须与 B0 的通信记录一致。准确性、通信字节、分头及显存统计口径同上节。用同轮最慢卡耗时计算差值，正值表示节省。B3 对 S 看实际净收益，B3 对 B0 看单独应用 M2 的效果，B2 对 B1 看已有 M1 时 M2 的效果，B2 对 B3 看已有 M2 时 M1 的效果。
- 交互项 `interaction_ms` 先逐轮计算 `(B1 − B2) − (B0 − B3)`，再取中位数。正值表示开启 M1 后 M2 节省的时间更多。该数值只描述本批次的差异，不能单独证明原因或端到端收益。

## 输入与构建

以下命令从 Forge 的 `diffusion/` 执行。`python3 ./npu/mindie_usp.py plan` 可直接查看全部 18 组 BSND 形状，无需安装加速库。

| Wan2.2 任务 | 704×1280 全局 token | 512×1024 对齐 token | 头数 | 头维 |
| --- | ---: | ---: | ---: | ---: |
| ti2v · TI2V-5B | 18480 | 10752 | 24 | 128 |
| t2v · T2V-A14B | 73920 | 43008 | 40 | 128 |
| i2v · I2V-A14B | 73920 | 43008 | 40 | 128 |

81 帧压缩为 21 个时间位置，含 patch 的空间步幅分别为 32、16、16。每卡取 `[1, 全局 token / U, 头数, 128]`，U 取 2、4、8。这里按模型结构构造输入，真实生成的形状还须核对 SGLang 日志。两种 A14B 的主样例在 2 卡时每卡 36960 个 token，可整除 32，不能整除 64，因此 B 无需归约。

主矩阵固定 BF16、非因果 MHA、`precision=mxfp8`、原生 TND 6/6/8、E8M0、默认 softmax 缩放。本地 QKV 用 CPU 生成器按 `42 + rank` 产生。与 SGLang 在线路径一样，用 seed 42 生成 QR 旋转，交换后每次处理最多 4 个本地头。所有构建保持相同设备顺序、软件栈与参数。

| 运行标签 | 个人 GitCode fork 构建 | 请求与预期路径 |
| --- | --- | --- |
| baseline | [161f821](https://gitcode.com/TallMessiWu/MindIE-SD/commit/161f8212b1c7ddc3f13b3c05ed605aab40d75135) | 原精度交换 Q/K/V 和输出，4 次 All-to-All |
| B | [44aaa89](https://gitcode.com/TallMessiWu/MindIE-SD/commit/44aaa89fa50a3259a04efddc9dcbdc1109d5f135) | 1 次打包输入、1 次原精度输出。有跨卡 32-token V 块时另做 1 次 FP32 MAX |
| A | [8d76770](https://gitcode.com/TallMessiWu/MindIE-SD/commit/8d7677030680c5404ede82c338b4e0d80edb5ccb) | 1 次含原精度边界的打包输入、1 次原精度输出，无 MAX |

## 人工控机流程

按表顺序分别安装或激活对应 MindIE-SD 构建。每次核对实际安装源码、算子包与版本，导出真实的 `CANN_VERSION` 和 `MINDIESD_REV`（Git 修订号至少 7 位），将 `variant` 设为表中标签。脚本核对声明的修订号、已加载的算法标识、各卡环境及实际通信。修订号来自操作者，脚本不能单凭 wheel 版本证明源码来源。

三次运行共享同一个新目录。先为主矩阵基线准备约 20 GB 可用磁盘，另留补测和日志空间。不同轮次更换根目录，避免覆盖已有证据。以下以可见卡 0 至 7 为例。

```bash
set -euo pipefail
root="$PWD/outputs_mindie_usp"
cards=(0 1 2 3 4 5 6 7)
mkdir -p "$root/tmp" "$root/logs"
export TMPDIR="$root/tmp" MINDIE_LOG_PATH="$root/logs"
for n in 2 4 8; do
  export ASCEND_RT_VISIBLE_DEVICES=$(IFS=,; echo "${cards[*]:0:n}")
  cmd=(python3 -m torch.distributed.run --standalone --nproc-per-node="$n"
       ./npu/mindie_usp.py run "$variant" --root "$root")
  "${cmd[@]}" 2>&1 | tee "$root/logs/$variant-u$n.log"
  "${cmd[@]}" --supplement 2>&1 | tee "$root/logs/$variant-u$n-extra.log"
done
```

- 用 `--task ti2v`、`--task t2v` 或 `--task i2v` 可单独跑模型。该参数与 `--supplement` 互斥。
- `--supplement` 另测每卡 5 头的 4+1 尾块，分别覆盖 FP16 单批次 137 token 禁用旋转、BF16 双批次 128 token 预先旋转。后者检查不重复旋转的调用语义，离线权重还需在真实模型中复验。
- 捕获期间禁用复用、过短非对齐分片和外部 scale 的回退，可在 B、A 源码根目录执行 `python3 -m pytest -q tests/UT/layers/test_usp.py -k 'reuse_capability or codec_fallback'`。这是 CPU 模拟检查，真实图捕获行为仍待设备验证。

全部构建完成后，执行 `python3 ./npu/mindie_usp.py compare --root "$root"`。回传同一目录结构下的 `summary.json`、各组 `result.json` 和日志，参考字节文件留在服务器。汇总从三构建的 54 份原始记录重建。若存在 `supplement/`，还要求 6 组共 18 份补测记录全部通过。若目录不存在，`complete` 仅涵盖主矩阵。任何缺项、模拟结果、环境不一致、回退或逐位失败都使汇总退出码非零，并标注对应场景。

## 如何解读证据

**逐位检查。** 基线先按头分配完整序列，用普通 `quant_attention` 计算全局参考，避免每卡复制所有头。各卡按 FIA 调用顺序保留 Q/K/V 量化载荷、有效缩放字节和恢复分片后的输出。只忽略 V 最后一个 E8M0 对中未使用的字节。三种构建逐块读取同一份参考。任一卡出现差异，所有卡一起跳过该场景计时。查看 `ranks[rank].first_difference` 的字段、字节偏移、期望值和实际值。通信记录中的大小是每卡提交的张量字节数。

**耗时与显存。** 默认预热 3 轮，独立计时 10 轮。各卡同步后用墙钟测从公开调用到设备完成的时间，排除输入生成、预热、比对、日志、外部屏障和统计通信。`peak_bytes` 是完整计时段各卡分配峰值的最大值，含常驻输入，不含缓存池预留。每轮取最慢卡，再报告中位数、最小值、最大值及中位绝对偏差（MAD）。原始样本保存在各 rank 的 `samples_ms`。

另跑同样轮数，用当前设备流的 NPU 事件切分阶段。按代码执行区间记录旋转、量化、MAX、打包、输入交换、解包、边界处理、FIA、输出交换和其他开销。交换之前的封包准备归入打包，之后的还原归入解包。边界区间单列 V 补齐、缩放重排或边界拼接，嵌套的 MAX 与量化分别计入归约和量化。阶段统计依赖表中构建的函数边界，含插桩与等待影响，各阶段的最慢卡也可能不同，不应相加替代完整耗时。只有完整计时可用于该层的性能对照。

**本地联调。** 在独立目录用相同命令加 `--mock --warmup 1 --repeat 3`，加载对应的 MindIE-SD Python 源码，使用 CPU Gloo 和模拟的 MX 量化、FIA。主样例缩至每卡 137 或 128 个 token。Mac 可设 `GLOO_SOCKET_IFNAME=lo0`。该模式用于检查通信、文件和首差定位，不能证明 NPU 精度、延迟或显存收益。
