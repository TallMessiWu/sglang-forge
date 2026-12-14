# LLM 启动、评测与诊断

**命令默认在 `llm/` 运行**（避免主仓同名 `sglang/` 遮蔽安装包）；跨硬件通用客户端与评测脚本位于 `llm/`，NPU 专属服务启动与清理工具位于 `llm/npu/`，Apple Silicon MLX 长上下文量化 KV 评测工具位于 `llm/mlx/`。用户手动选择并安装目标 SGLang checkout；脚本不 fetch、切分支或改 PYTHONPATH。不额外粘贴整套缓存环境变量。

## 普通使用

```bash
bash ./npu/qwen3.5_moe_online_w4a8.sh 6 7
# 服务就绪后，在另一终端的 llm/ 中执行：
bash ./curl.sh
VLLM_PORT=6969 bash ./gsm8k.sh --batch-size 16
VLLM_PORT=6969 bash ./bench_serving.sh
```

`qwen*_bf16.sh`、`qwen*_online_*.sh`、`qwen*_offline_*.sh` 分别用于原始、在线和离线权重；默认端口 6969。`gpqa.sh`、`gsm8k.sh`、`mmmu.sh` 共用 `ais_bench/`。模型路径以脚本和实际 config 为准，文件名不证明模型版本。

### 设备与清理

- 显式卡号数量决定 TP：`0 1` 为 TP2，`all` 为当前可访问卡数；不传卡号保留脚本默认 TP、全部卡可见，且不清理。`TP_SIZE` 不覆盖这一规则。
- 所选卡存在 PID 时，显示进程、启动时间与当前工作目录：**Enter 清理，P 保留继续，R 换空闲卡，W 自动等待空闲卡，Esc 取消**。R 不杀进程、不减少 TP；空闲卡不足则留在菜单。W 立即检查一次，之后每 15 秒重查，每秒显示累计等待时间和下次检查倒计时；凑齐原定卡数后自动继续，等待中可按 Esc 取消，不杀进程。
- `-f/--force` 显式跳过确认，不提升权限；非交互且有占用时默认取消。不要为方便给正常命令加 `-f`。
- 无法查询 NPU、无效/重复卡号会中止。空闲仅指查询时无 PID，不保证拓扑或稍后无人占用。
- `npu/npu-cleaner.sh` 可单独清理（不提供 R 换卡或 W 自动等待）。

```bash
bash ./npu/qwen3.5_dense_bf16.sh 0 1
bash ./npu/npu-cleaner.sh 0 1
bash ./npu/a5_fia_mixed_split_serve.sh on 0 1
```

### 权重与配置

| 前缀 | BF16 与在线量化共用默认路径 |
| --- | --- |
| `qwen3.5_dense` | `/mnt/share/weight/Qwen3.5-27B` |
| `qwen3.5_moe` | `/mnt/share/weight/Qwen3.6-35B-A3B` |
| `qwen3_dense` | `/mnt/share/weight/Qwen3-32B-ori/Qwen3-32B` |
| `qwen3_moe` | `/mnt/share/weight/Qwen3-30B-A3B` |

在线不能指向 ModelSlim 预量化目录。全部 LLM 启动脚本均支持 `MODEL_PATH` 覆盖与 `EXTRA_ARGS` 透传（按空白分词、不执行 shell 表达式；含空格的单个参数不适合放入此变量）；全部 `qwen3.5_*.sh` 均支持 `MTP=1` 开启 NEXTN 投机解码。Dense W4A8 离线默认 `/mnt/share/weight/Qwen3.6-27B_mxfp-w4a8-0821`，由描述自动选择 scheme；因此这两个 Dense 默认路径**不是同模型版本的量化对照**。

```bash
MODEL_PATH=/实际的BF16权重目录 bash ./npu/qwen3.5_dense_online_w4a8.sh 0
VLLM_PORT=6970 CONTEXT_LENGTH=8192 EXTRA_ARGS="--disable-cuda-graph" \
    bash ./npu/qwen3.5_dense_offline_w4a8.sh 0 1
```

graph、池容量和 state dtype 不是通用优化开关。恢复默认后需重启服务；不要把历史缩池值作为生产建议。当前部署的 BF16 SSM、FIA 与视觉 K=4304 回退边界见 [陷阱](../docs/known-pitfalls.md)。

## ShareGPT benchmark

```bash
bash ./bench_serving.sh
MAX_CONCURRENCY=16 NUM_PROMPTS=100 VLLM_PORT=7979 bash ./bench_serving.sh
bash ./bench_serving.sh --help
```

交互菜单 ↑/↓ 选择、Enter 开始、Esc/Q 退出；选项只读取同目录 BF16 脚本模型路径，不会启动模型或清理卡。选择与服务匹配的 tokenizer。

默认 ShareGPT `/mnt/share/dataset/ShareGPT_V3_unfiltered_cleaned_split.json`、并发 32、500 请求；`SERVER_HOST`、`VLLM_PORT`、`DATASET_PATH` 可覆盖。结果写入当前目录 `artifacts/bench-serving/<唯一目录>/`，`BENCH_ROOT` 可覆盖；失败保留日志并返回非零。

- `FLUSH_CACHE=1` 每轮清 prefix cache，默认 0；不是清编译缓存。A/B 使用相同值和相同完整预热策略。
- `OUTPUT_DETAILS=1` 保存逐请求明细并自动生成短摘要。原始 JSONL 可能含生成文本/错误，不必回传；一般只分享摘要。
- 分位数不能跨轮直接合并；客户端 ITL 可能按 token 平摊，长间隔样本数不等于独立停顿次数。

已有结果无需重测，可离线汇总：

```bash
python3 diagnostics/summarize_serving_tails.py artifacts/bench-serving --last 1
```

## 按需诊断

| 工具 | 保留用途 |
| --- | --- |
| `npu/npu_fault_kernel.sh` | 从已有 plog 查 fault kernel，不重跑服务 |
| `diagnostics/summarize_serving_tails.py` | 离线汇总 `bench_serving.sh` 原生明细（`OUTPUT_DETAILS=1`） |

```bash
bash npu/npu_fault_kernel.sh <scheduler-PID>
python3 diagnostics/summarize_serving_tails.py artifacts/bench-serving --last 1
```

## LLM profiling 功能验证

服务端安装待验证的 SGLang 分支后，沿用普通服务启动脚本。当前上游的 `/start_profile` 和 `/stop_profile` 是管理接口：启动服务前设置 `SGLANG_ADMIN_API_KEY`，采集终端也设置同一个值。以下两个客户端终端都以 `llm/` 为 cwd，默认服务端口 6969，使用同机文件系统。

先在采集终端运行；此命令等待推理产生足够的 forward steps：

```bash
python3 -m sglang.profiler --url http://127.0.0.1:6969 \
  --output-dir ./artifacts/npu-profile --num-steps 5
```

看到等待采集的提示后，在另一个终端用已有脚本发送请求，菜单选择当前服务对应的 tokenizer：

```bash
NUM_PROMPTS=8 MAX_CONCURRENCY=1 bash ./bench_serving.sh
```

常规非 daemon SRT 使用原生解析，trace 位于采集命令打印目录下的 `*_ascend_pt/ASCEND_PROFILER_OUTPUT/trace_view.json`，不会生成 SGLang 后台解析状态文件。两个 SRT profiler 入口共享 NPU helper；若要覆盖 V2，在启动服务前设置 `SGLANG_PROFILE_V2=1`，并给采集命令加 `--profile-by-stage`。profile 数据只用于功能和事件检查，不用于吞吐验收。

## 测试与专题

本仓保留的全部 CPU/mock 回归（不启动模型、不调用真实 kill）：

```bash
python3 -m unittest discover -s tests -p 'test_*.py' -v
```

- FIA mixed split：`benchmarks/` 与 `npu/a5_fia_mixed_split_serve.sh`；只在对应分支按需运行。
- Apple Silicon MLX 64K 量化 KV 基准与 PPL/NIAH 评测：`bash ./mlx/run_kv_quant_eval.sh`（封装 `mlx/bench_kv_quant_64k.py`），对应单测见 `tests/test_bench_kv_quant_64k.py`。
- 图片素材：`assets/`，由 `curl.sh` 使用。
- AIS Bench 配置写入 `.ais_bench_configs/`，FIA 结果写入 `fia_bench/`；均为本地产物。
- 已删除旧 text-patch 工具、G2 验收框架、暂停的 G6 微基准/profiling 工具、加载显存记录器、一次性单算子诊断脚本、MoE LoRA 验证目录与量化描述样例，历史均可从 Git 恢复。**不重新安排性能测试**；结论与恢复版本见 [G6](../docs/known-pitfalls.md#g6-performance-archive)。
