# MindIE-SD 完整 USP 多卡对照

[第一层验收 #51](https://github.com/TallMessiWu/sglang-forge/issues/51) 使用公开的 `usp_attention`，独立比较基线、同步 V 块最大值的 B 和原精度边界的 A。**Ascend 950DT 真机结果待人工回传**。本页只测注意力，Wan2.2 端到端选型另见 [#55](https://github.com/TallMessiWu/sglang-forge/issues/55)。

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
