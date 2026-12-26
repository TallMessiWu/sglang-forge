# Diffusion 启动入口

在 `diffusion/` 运行（NPU 专属入口与探针位于 `diffusion/npu/`，公共图片素材位于 `diffusion/assets/`），复用 `llm/npu/common/npu-launch.sh` 的选卡/清理规则（详见 [llm/README.md](../llm/README.md)；显式卡号数量传给 `--num-gpus`，不要脱离主仓单独复制 shell 文件）。

```bash
bash ./npu/ti2v_bf16.sh 0
bash ./npu/ti2v_online_mxfp8.sh 0
bash ./npu/i2v_offline_mxfp8.sh 0
```

## 入口与非显性差异

- `t2v_*.sh` / `ti2v_*.sh` / `i2v_*.sh`：均支持 `MODEL_PATH` 与 `EXTRA_ARGS`；prompt、尺寸与步数见各脚本头部。**注意**：仅 `ti2v_bf16.sh` 与 `i2v_*.sh` 传入 `assets/gyro.jpg`，其余 `ti2v_*.sh` 为纯文本生成，不可与图生视频结果直接对比。
- `i2v_offline_mxfp8.sh`：输出写入 `outputs_i2v_mxfp8_fa_check/`，默认 `SGLANG_DIFFUSION_ENABLE_MXFP8_ATTENTION=1`；验收须在日志中看到 `Using MXFP8 quantized Ascend Flash Attention.`，fallback 成功不算 MXFP8 FA 通过；换图后核对缩放 token 对齐。
- 探针：`probe_npu_graph_mxfp.py`（R4.1 NPU Graph 入图可行性）、`probe_npu_sp_comm_quant.py`（R4.2 多卡 Ulysses SP 通信量化，支持 `--cpu-smoke`）。

## I2V profiling

安装包含 [#47856](https://github.com/sgl-project/sglang/pull/47856) 的 SGLang 后在 `diffusion/` 运行：

```bash
bash ./npu/i2v_profile.sh mxfp8 0
# 若仅中断了等待，可只读续等（多卡将 --expected-ranks 改为实际卡数）：
python3 ./npu/wait_npu_profile.py ./outputs_i2v_profile/<运行目录>/traces --expected-ranks 1
```

- 默认 2 步预热 + 2 步正式生成，输出位于 `outputs_i2v_profile/mxfp8-*/`（`run.log`、视频、`traces/`）。
- 生成结束与后台解析完成是两个时点：以各 capture 的 `sglang_analysis.json` 为 `succeeded` 且 `trace_view.json` 非空为准，不以视频落盘代替。短步数视频不作画质验收，开启 profiling 的耗时不作性能结论。
- `ti2v_bf16.sh` 迁移到原生 `sglang generate` 后目前仅有 CPU/mock 参数回归，尚无新入口 NPU 实测结果；原 G2 验收范围见 [GitHub Issue #2](https://github.com/TallMessiWu/sglang-forge/issues/2)。

## Wan2.2 特征缓存与 CFG 并行

[量化、特征缓存与 CFG 并行验收](wan22_cache.md)覆盖 TI2V-5B、T2V-A14B 和 I2V-A14B。先用 `python3 ./npu/wan22_cache.py plan` 预览单卡串行与双卡并行 CFG 的 Cache-DiT 对照。TI2V 的 TeaCache 需单独校准。真机验收结果与下方 USP 实验分开记录。

## Wan2.2 USP 对照评测

当前送审分支使用 `mindiesd.parallel`。从 [四卡复验](wan22_usp_batch.md#四卡复验) 开始，先用同一 SDK 比对两种通信方式，再做 Wan2.2 编码前 RGB 对照。

### 历史 A/B 实验

按 [RFC #47](https://github.com/TallMessiWu/sglang-forge/issues/47) 在同一台 Ascend 950DT 上执行。先在 `diffusion/` 预览计划，第二条命令的卡号按实际授权顺序填写。预览无需设备或模型权重。

```bash
python3 ./npu/mindie_usp.py plan
python3 ./npu/wan22_usp_accept.py run B --devices 0 1 2 3 4 5 6 7 --dry-run
```

1. [完整 USP 逐位对照与性能测量](mindie_usp.md)（#51）。用同一套脚本分别加载 baseline、B、A。先保存全局量化参考数据，再逐卡核对 FIA 的有效载荷、缩放和输出。保留原始数据直到两个候选均完成比对。
2. [Wan2.2 生成矩阵与选型](wan22_usp.md)（#55）。固定 SGLang，用 legacy 与 baseline 对照接管影响，再比较 B、A。批量入口使用预留的卡，不清理或改选设备。汇总时同时提供第一层报告及其原始记录。

第一层基线字节约占 18.3 GiB。第二层每组默认重复 3 次，四组共 168 次生成，编码前 RGB 约占 27.1 GiB。增加两个 A14B 的 2 卡对照后为 216 次，RGB 约占 34.8 GiB。按两层合计预留空间，另计模型、缓存、日志和重跑目录。真机结论以完整的两层证据为准。

### 送审分支批量对照

[多尺寸批量生成与续跑](wan22_usp_batch.md)固定同一套 SGLang 和 MindIE-SD，按模型、卡数与配置复用权重。使用 `python3 ./npu/wan22_usp_batch.py plan` 查看 24 个场景。下方旧版 A/B 单次入口保留用于历史复现。

### 单次运行与像素比较

只排查单个场景时，使用 [#54](https://github.com/TallMessiWu/sglang-forge/issues/54) 的单次入口。使用安装了 SGLang、MindIE-SD、NumPy 和 Pillow 的 `python3`，像素比较另需 scikit-image。单次入口沿用公共选卡和清卡流程。

```bash
bash ./npu/wan22_usp.sh t2v baseline 0 1 2 3
bash ./npu/wan22_usp.sh i2v baseline 0 1 2 3
# 所有卡切到 B 构建后
bash ./npu/wan22_usp.sh t2v B 0 1 2 3
# 所有卡切到 A 构建后
bash ./npu/wan22_usp.sh t2v A 0 1 2 3
```

固定同一 SGLang 提交、模型目录和设备，A/B 之间只换 MindIE-SD 构建。每轮按实际环境设置 `SGLANG_REV`、`MINDIESD_REV`、`CANN_VERSION`，单次入口未填记为 `unknown`。脚本自动记录 Python 包版本。每组重复运行，I2V 同样跑 B、A。显式传 2、4 或 8 张卡，优先测 4/8 卡。脚本选择纯 Ulysses，关闭 CFG 并行。

| 参数 | 含义 |
| --- | --- |
| `t2v` / `i2v` / `ti2v` | 分别对应 T2V-A14B、I2V-A14B、TI2V-5B 文本回归。默认根目录为 `/mnt/share/weight`，用 `MODEL_PATH` 指向实际 checkpoint。 |
| `WEIGHTS` | `online` 用原始权重在线 MXFP8 量化，适用于默认 T2V 和 TI2V。I2V 默认 `offline`，使用 `Wan2.2-I2V-A14B-Diffusers-MXFP8-G2`，依赖 ModelSlim 自动识别。选 `bf16` 加载原始权重且不传量化参数。 |
| `legacy` / `baseline` / `B` / `A` | 均请求原生 MXFP8 注意力。`legacy` 和 `baseline` 省略通信压缩，前者用旧版 MindIE-SD 触发 SGLang 交换。B 和 A 均请求 `comm_dtype=mxfp8`，算法由安装的构建决定。 |
| `control` | 独立回归，可设 `PRECISION=bf16\|fp8\|mxfp8`（默认 mxfp8）和 `COMM_DTYPE=none\|fp8_e4m3\|mxfp8`（默认 none）。 |
| `ALIGNED=1` | 额外测 512×1024，A14B 和 5B 分别对应 43008 和 10752 个视频 token，在 2/4/8 卡下本地长度均对齐 64。以实测 QKV 为准。 |

主场景固定高 704、宽 1280、81 帧、seed 42，按请求预热 4 步后正式生成 10 步。沿用现有提示词。I2V 按输入比例决定输出尺寸，因此将 `assets/gyro.jpg` 等比补黑边为固定的 `input.png`，保留原图。模型可能提示尺寸超出推荐列表，脚本会校验实际 RGB 帧数和尺寸。使用 `DiffGenerator` 获取编码前的 RGB 帧，每次独立写入 `outputs_wan22_usp/<模型>/<组别>/<卡数>p-*/`。主场景每份 `frames.npy` 约 209 MiB，另存 `result.json` 和 `run.log`。

```bash
WEIGHTS=bf16 PRECISION=bf16 bash ./npu/wan22_usp.sh ti2v control 0 1
ALIGNED=1 bash ./npu/wan22_usp.sh i2v baseline 0 1 2 3 4 5 6 7

# 用实际运行目录替换示例，追加同配置的重复运行目录
root=./outputs_wan22_usp/t2v
python3 ./npu/wan22_usp.py summary --reference "$root/baseline/4p-xxxxxx" \
    "$root/baseline/4p-xxxxxx" "$root/B/4p-yyyyyy" "$root/A/4p-zzzzzz"
```

汇总按组别、请求参数、版本与日志中的 `USP backend=...` 分组。核对 `observed` 中的实际计算精度、通信、QKV 形状及回退原因。缺少该日志时标记为 `unknown`。单凭组别、FA 日志或压缩格式无法证明免反量化命中，缺证、回退和接收后反量化均须单列。去噪耗时取 SGLang 去噪阶段之和，端到端取预热后的请求 `total_duration_ms`，均报告中位数及最小、最大值，不含模型加载和 NumPy 写盘。预热失败或数据不完整的运行不参与汇总。

省略 `--reference` 可仅统计耗时。提供原精度通信基线后，对每次运行报告全片 PSNR、逐帧 SSIM 均值及全片 MaxDiff。逐像素一致要求 MaxDiff=0，再比较同配置端到端耗时。单次运行结果用于排查，正式选型使用上述两层验收入口。
