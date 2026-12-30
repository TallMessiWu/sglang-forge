# Wan2.2 送审分支的批量生成对照

[RFC #47](https://github.com/TallMessiWu/sglang-forge/issues/47) 的新对照固定 [SGLang 28e3d3a68b4](https://github.com/TallMessiWu/sglang/commit/28e3d3a68b46a61a9f7e13abb705584acd40accd) 和 [MindIE-SD 合入版 0cb876f5](https://gitcode.com/Ascend/MindIE-SD/commit/0cb876f5663192ec2e13c32cd7629dea7cd7c0c1)。一次安装，整个批次使用同一个 Python 环境。保留[原 A/B 矩阵](wan22_usp.md)供复现，旧的 SDK 接管基线和本轮 C1 的通信执行者不同，数据分开记录。

## 四卡复验

从 Forge 的 `diffusion/` 运行，使用已分配的四张空闲 Ascend 950DT。先将上面的两个提交装到同一 Python 环境，保留对应的 Git 源码仓库。下例按实际路径、CANN 版本和卡号修改。TI2V 默认加载 `/mnt/share/weight/Wan2.2-TI2V-5B-Diffusers`，可用 `TI2V_MODEL_PATH` 覆盖。脚本不清卡。

```bash
export SGLANG_SRC=/path/to/sglang MINDIESD_SRC=/path/to/MindIE-SD
export CANN_VERSION=9.2.0
mkdir -p outputs_rfc47
RUN=$(mktemp -d "$PWD/outputs_rfc47/parallel-XXXXXXXX")
echo "$RUN"
```

1. 算子对照无需模型。先测每卡 4620 个 token 的跨卡 V 块，再用 `--aligned` 测 2688 个 token 的对齐输入。两次均应显示 `npu`、`passed=True`。两种路径均检查 `output_send_shared=4/4`，表示四卡均复用合并后的 FIA 输出存储。明细在 `$RUN/probe/*/result.json` 和 `summary.md`。

```bash
run_parallel_probe() {
  ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python3 -m torch.distributed.run --standalone \
    --nproc-per-node=4 ./npu/mindie_usp.py probe --parallel --task ti2v --root "$RUN/probe" "$@"
}
run_parallel_probe && run_parallel_probe --aligned
```

2. 同两种形状各生成 C1 和 C2，共加载两次模型、正式生成四次。查看 `$RUN/wan/summary-p0.md`，要求 `complete=True`、两个场景的 `MaxDiff=0` 且路径检查通过。中断后保留 RUN，重复同一条命令。

```bash
python3 ./npu/wan22_usp_batch.py run --root "$RUN/wan" --devices 0 1 2 3 --phase p0 \
  --cases ti2v-4p-704x1280-81f ti2v-4p-512x1024-81f
```

算子探针的 S 由 SDK 做原精度通信，批测的 C1 由 SGLang 做原精度通信，耗时分别比较。完整初筛或 P3 请另建目录。离线旋转 buffer 修复前的 `165c9896732` / `0cb876f5`、此前的 `df880e91a77` / `42b3239`、精简前的 `ccfc0979482` / `b42169a`、输出布局优化前的 `ccfc0979482` / `9464e83` 和迁移前的 `760bdbf` / `aeacb87` 批次均可用 `report` 复读。请在各自的原环境续跑，新版本不会续写旧计划。

## 测什么

| 组别 | 权重 | Attention 计算 | QKV 交换 |
| --- | --- | --- | --- |
| C1 | TI2V、T2V 在线 MXFP8，I2V 离线 MXFP8 | MindIE-SD MXFP8 | 省略通信选项，SGLang 原精度交换 |
| C2 | 与 C1 相同 | MindIE-SD MXFP8 | 显式指定 `comm_dtype=mxfp8`，直接复用 QKV，输出保持原精度 |
| Ref | TI2V 原始 BF16 权重 | BF16 | 原精度 |
| C0 | TI2V 同一原始权重，在线 MXFP8 | BF16 | 原精度 |

每个进程固定模型、卡序、权重量化、Attention 和通信配置，创建一次 `DiffGenerator`。分辨率、帧数和输入图按请求设置。SGLang 的自动请求预热只覆盖首次请求，这里关闭自动预热和条件缓存，对每个新形状显式执行一次 4 步预热，再用 seed 42 生成 10 步。预热与加载不计入正式耗时。复用进程会保留设备分配器和算子缓存，适合同批次比较。

| 阶段 | 每种卡数的场景（高 × 宽） | 正式生成 | 正常加载次数 |
| --- | --- | ---: | ---: |
| P0 | TI2V-5B 文本输入，704×1280 的 29、61、81 帧和 512×1024 的 81 帧，C1/C2 | 24 | 6 |
| P1 | T2V-A14B、I2V-A14B，各测 704×1280 和 512×1024 的 81 帧，C1/C2 | 24 | 12 |
| P2 | TI2V-5B 文本输入，704×1280、81 帧，补 Ref/C0 | 6 | 6 |

覆盖 2、4、8 卡，先做 P0，P1 将双卡大模型排在四卡、八卡之后。512×1024 用来观察 64-token 对齐路径。沿用历史对照尺寸，Wan 可能提示分辨率不在推荐画质列表内。每次都核对返回的 RGB 形状。I2V 沿用 `assets/gyro.jpg` 等比补边。

## 执行与续跑

从完整的 Forge 仓库进入 `diffusion/`，使用 Bash 和已分配的空闲 Ascend 950DT。脚本只取所列设备的前 2、4 或 8 张，沿用公共路径校验，不清卡、不替换设备。首次运行前核对可用显存。预留约 8.4 GiB 存放 54 份原始 RGB，另留日志、缓存和重试空间。Python 环境需有对应 SDK、TorchNPU、NumPy、Pillow、scikit-image 及 Git。

```bash
python3 ./npu/wan22_usp_batch.py plan
export SGLANG_SRC=/path/to/sglang MINDIESD_SRC=/path/to/MindIE-SD
export CANN_VERSION=9.2.0
export TI2V_MODEL_PATH=/mnt/share/weight/Wan2.2-TI2V-5B-Diffusers
export T2V_MODEL_PATH=/mnt/share/weight/Wan2.2-T2V-A14B-Diffusers
export I2V_MODEL_PATH=/mnt/share/weight/Wan2.2-I2V-A14B-Diffusers-MXFP8-G2
mkdir -p outputs_rfc47
RUN=$(mktemp -d "$PWD/outputs_rfc47/batch-XXXXXXXX")
echo "$RUN"
batch=(python3 ./npu/wan22_usp_batch.py run --root "$RUN" --devices 0 1 2 3 4 5 6 7)
"${batch[@]}" --phase p0
"${batch[@]}" --phase p1
"${batch[@]}" --phase p2
python3 ./npu/wan22_usp_batch.py report --root "$RUN"
```

- 源码变量指向含固定提交的 Git 克隆根目录。每次加载前用 `git show` 比对两仓实际导入包下的关键文件，仍需人工确认完整环境、插件、权重与版本。Ref 必须使用原始 BF16 权重。
- `plan` 只预览。不加 `--phase` 的 `run` 一次完成 P0～P2。分阶段执行时三个阶段使用同一 RUN，首次写入完整计划。双卡大模型显存不足时，可在建批次前统一加 `--skip-a14b-2`，缩至 46 次生成。只想测部分场景时用 `--cases` 指定计划中的一个或多个名称，续跑时保持相同参数。
- 中断后恢复相同环境和 RUN，重复原命令。已完成的试次保留，缺项在新进程中重新预热。日志在 `runs/<组>/attempt-*/run.log`。若已标记完成的数据损坏或不一致，先保留证据并排查。设备、权重、版本或场景集合变化时使用新目录。
- 每阶段自动输出 `summary-pN.json` 和脱敏的 `summary-pN.md`。单独执行 `report` 汇总整个批次，补齐 Ref→C0、C0→C1、Ref→C2 及核心 C1→C2 对照。即使中断也可用 `report --root "$RUN" --phase p1` 看缺项，未完成时返回非零。

## 复测与结果判读

比较输出布局优化前后时，保持 SGLang、模型、卡序及运行栈一致，等旧批次结束后再换用新版 SDK。将四卡复验命令的 `--phase p0` 改为 `--phase p3`，使用新的 RUN，查看 `$RUN/wan/summary.md`。

P3 在新目录复测指定的代表性场景。每个模型和卡数组合按 C1、C2、C2、C1 分四个独立进程块，每块每个尺寸预热一次后正式执行两次。配对固定为 Block 1 对 2、Block 4 对 3，按相同重复序号计算 C1 减 C2。`paired_ms` 按 1↔2 的第 1、2 次及 4↔3 的第 1、2 次排列。相同进程内的重复不是独立加载样本。以下示例合计 4 次加载、16 次正式生成。

```bash
RECHECK=$(mktemp -d "$PWD/outputs_rfc47/recheck-XXXXXXXX")
python3 ./npu/wan22_usp_batch.py run --phase p3 --root "$RECHECK" --devices 0 1 \
  --cases ti2v-2p-704x1280-61f ti2v-2p-704x1280-81f
```

- `summary.md` 保留分组中位数、节省率、配对胜次、间距、逐次耗时和输出 rank 的前向分配峰值。耗时为 ms，正节省表示候选更快。`summary.json` 另含全部步骤、极值、MAD 和像素指标。完整计时来自工作进程，客户端读取和模型初始化不计入。显存只代表输出 rank。
- C1/C2 必须命中 MXFP8 计算。C2 还需在同一进程日志中找到每个预期 QKV 形状的 `reason=none exchange=reuse`。SDK 诊断会去重，不能据此推断每层、每个 rank 的执行次数。C1 根据固定配置、计算日志和未出现接管诊断判定，BF16 对照记录配置并排除意外的量化日志。
- 每个场景所有 C1/C2 结果对照首条 C1 的编码前 RGB。任何像素差异、路径回退或证据不全都会阻止通过。Ref/C0 相关对照允许量化差异，单列 PSNR、SSIM、MaxDiff。
- `screen` 仅作单次初筛，`p3_candidates` 提示端到端节省率最高和最低的场景，不自动追加执行。P3 的 `faster` 表示最慢 C2 仍快于最快 C1，反向分离为 `slower`，其余为 `overlap`。完整性通过不等同于性能通过，独立复验不改写 #55 的历史结果。
