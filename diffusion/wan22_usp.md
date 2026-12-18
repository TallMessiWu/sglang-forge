# Wan2.2 生成矩阵与 A/B 选型

[工单 #55](https://github.com/TallMessiWu/sglang-forge/issues/55) 是 [RFC #47](https://github.com/TallMessiWu/sglang-forge/issues/47) 的第二层验收。请先按[完整 USP 对照](mindie_usp.md)运行第一层，保留 `summary.json` 和原始记录。本地模拟只验证工具行为，真实精度与性能待 Ascend 950DT 服务器回传，两层数据齐备前不选型。

## 固定环境

同一台机器上所有组使用相同的 SGLang `039bf9c49b7` 和 CANN、PyTorch、TorchNPU 栈。一次只加载一种 MindIE-SD 构建，所有卡使用同一套安装。下面的提交均指 [GitCode MindIE-SD](https://gitcode.com/TallMessiWu/MindIE-SD)。核对安装来源和实际导入路径后按表填写版本，环境变量只记录版本，不会安装或切换代码。

| 执行顺序 | MindIE-SD | 预期的运行时诊断 |
| --- | --- | --- |
| `legacy` | `903e388` | 旧版缺少等价的原生 MXFP8 USP，SGLang 交换后调用普通 `quant_attention`，`reason=usp_unavailable` |
| `baseline` | `161f821` | MindIE-SD 接管，原精度交换，`exchange=uncompressed` |
| `B` | `44aaa89` | `exchange=reuse algorithm=B`，同步跨卡 V 组最大值 |
| `A` | `8d76770` | `exchange=reuse algorithm=A`，原精度传输 V 边界 |

`legacy` 与 `baseline` 的差异用于估计默认接管影响，其中也包含 SDK 版本变化及旧接口回退开销。两者计算均为原生 MXFP8。评估通信优化时只对照 `baseline`，B、A 除构建外使用相同的参数。脚本检查实际接口、算法标识、可见卡和日志。提交号与 CANN 版本仍须由控机人核实。

## 运行

在 Forge 的 `diffusion/` 目录运行。使用已安装 SGLang、MindIE-SD、NumPy、Pillow 和 scikit-image 的 Python 环境。提前预留八张空闲卡，按实际卡号修改示例。脚本只取列表的前 2、4、8 张卡，不清卡、不改选。按需设置 `TI2V_MODEL_PATH`、`T2V_MODEL_PATH` 和 `I2V_MODEL_PATH`，使用绝对路径，并冻结目录内容。默认路径与[单次入口](README.md)一致。

```bash
cards=(0 1 2 3 4 5 6 7)
export SGLANG_REV=039bf9c49b7
export CANN_VERSION="${CANN_VERSION:?请先设置实际 CANN 版本}"
python3 ./npu/wan22_usp_accept.py run legacy --devices "${cards[@]}" --dry-run
```

切到每组环境后运行对应命令。下例使用默认输出目录 `outputs_usp55/`。

```bash
MINDIESD_REV=903e388 python3 ./npu/wan22_usp_accept.py run legacy --devices "${cards[@]}"
MINDIESD_REV=161f821 python3 ./npu/wan22_usp_accept.py run baseline --devices "${cards[@]}"
MINDIESD_REV=44aaa89 python3 ./npu/wan22_usp_accept.py run B --devices "${cards[@]}"
MINDIESD_REV=8d76770 python3 ./npu/wan22_usp_accept.py run A --devices "${cards[@]}"
```

- 每组依次运行 TI2V-5B（2/4/8 卡）、T2V-A14B（4/8 卡）、I2V-A14B（4/8 卡）。显存允许时，四组都加 `--a14b-2` 补两个 A14B 的双卡场景。每组默认 42 次，补测后 54 次。用 `--repeat N` 增加重复次数，最少 3 次。
- 固定主场景高 704、宽 1280，另测高 512、宽 1024 的对齐场景。每次独立启动，81 帧，seed 42，预热 4 步、正式生成 10 步。TI2V 和 T2V 用原始权重在线 MXFP8 量化，I2V 用离线 MXFP8 权重。沿用固定提示词与等比补边的 `gyro.jpg`。报告对照各次实际输入图、模型配置和本地 QKV 形状。
- 用 `--root` 指定本批次输出目录。首轮写入 `plan.json`，四组沿用同一卡序、路径和重复次数。每次尝试单独保存至 `<组别>/<场景>/<序号>/attempt-*/`，包含日志、配置、版本、计时和编码前的 RGB 帧。生成失败立即停止，再运行相同命令将跳过已完成项并保留失败目录。不要并发运行同一批次。若已完成项命中错误路径或证据损坏，查明原因后另起批次。

## 汇总和判定

```bash
python3 ./npu/wan22_usp_accept.py report --root outputs_usp55 \
  --usp-report outputs_mindie_usp/summary.json
```

汇总命令会从第一层 54 份原始记录重新核验提交、通信、字节和计时，若存在第一层 `supplement/` 目录还会验证其中 18 份补测记录。随后交叉检查形状、卡序及运行栈，并将两层结果写入第二层 `summary.json`。报告命令从 `plan.json` 读取可选双卡设置，无需再传 `--a14b-2`。

- `usp` 保留第一层校验状态和完整 USP 耗时。第二层 `cases[].runs` 列出各次日志诊断和相对同场景第一份基线的 PSNR、SSIM、MaxDiff。`legacy_max_diff` 单列切换后端的差异。基线重复和每次 A、B 都须 MaxDiff=0。出现差异先定位首个不一致样本。
- `excluded` 单列接收后反量化、回退、未知路径、错误构建、模拟及缺失结果。任一必要项缺证则为 `pending`。仅见压缩参数或 FA 日志不足以确认免反量化。
- `timing_ms` 给出去噪、预热后请求端到端耗时的中位数、极值和中位绝对偏差。正的 `takeover_saving_pct` 表示相对旧路径耗时减少，`candidate_saving_pct` 以原精度通信基线为分母。选型使用端到端数据。
- 采用保守的波动判据，若较快组最慢一次仍快于对照组最快一次，记为稳定领先。基线稳定慢于旧路径时先重评接管。四个 A14B 主场景（两个模型各 4/8 卡）中，均稳定受益且彼此区间重叠时优先 B，A 明显稳定领先时选 A。仅部分场景受益则限于 `scope`，各自赢在不同场景时交由人工复核，四个主场景的端到端中位数均无净收益时只保留基线。若没有稳定领先场景，但中位数有改善，返回 `inconclusive` 并列出待复测场景。计划已锁定重复次数，补测时须换新 `--root` 并对四组统一提高 `--repeat`。
- `selected`、`limited` 或 `baseline_only` 返回 0。缺证、精度不符、默认路径退化或胜负冲突返回非零，查看 `decision`、`usp` 和各场景明细。回传两份汇总、各场景记录、执行命令、实际版本与日志位置，服务器保留原始帧和日志以便复核。工具不会发布 PR 或更新工单。
