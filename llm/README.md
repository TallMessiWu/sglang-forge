# LLM 启动、评测与诊断

**命令默认在 `llm/` 运行**（避免主仓同名 `sglang/` 遮蔽安装包）；跨硬件通用客户端与评测脚本位于 `llm/`，NPU 专属入口位于 `llm/npu/`，Apple Silicon MLX 量化 KV 评测位于 `llm/mlx/`。用户手动选装目标 SGLang 环境，不额外粘贴整套缓存环境变量。

## 普通使用

```bash
bash ./npu/qwen3.5_moe_online_w4a8.sh 6 7
# 服务就绪后，在另一终端的 llm/ 中执行：
bash ./curl.sh
VLLM_PORT=6969 bash ./gsm8k.sh --batch-size 16
VLLM_PORT=6969 bash ./bench_serving.sh
```

`qwen*_bf16.sh`、`qwen*_online_*.sh`、`qwen*_offline_*.sh` 分别对应原始、在线与离线权重（默认端口 6969）；`gpqa.sh`、`gsm8k.sh`、`mmmu.sh` 共用 `ais_bench/`。模型路径以各脚本头部与实际 `config.json` 为准，文件名不证明模型版本。

### 设备、清理与配置边界

- **选卡与清理**（行为由 `npu/common/npu-launch.sh` 与 `llm/tests/test_npu_cleaner.py` 强检）：显式卡号决定 TP，`all` 用全卡，不传保留默认 TP 且不清理；目标卡有占用时支持 Enter 清理 / P 保留 / R 换空闲卡 / W 每 15s 自动等待 / Esc 取消；不要为方便给正常命令加 `-f`。空闲仅表示查询瞬间无 PID，不保证拓扑或稍后无人占用。`npu/npu-cleaner.sh` 可单独清理。
- **在线 / 离线与参数**：全部启动脚本支持 `MODEL_PATH`、`EXTRA_ARGS`（空白分词，含空格单参不适用）；`qwen3.5_*.sh` 支持 `MTP=1`。**注意**：Dense W4A8 离线默认 `Qwen3.6-27B_mxfp-w4a8-0821`，与在线默认 `Qwen3.5-27B` **不是同模型版本的量化对照**。

```bash
MODEL_PATH=/实际的BF16权重目录 bash ./npu/qwen3.5_dense_online_w4a8.sh 0
VLLM_PORT=6970 CONTEXT_LENGTH=8192 EXTRA_ARGS="--disable-cuda-graph" \
    bash ./npu/qwen3.5_dense_offline_w4a8.sh 0 1
bash ./npu/a5_fia_mixed_split_serve.sh on 0 1
```

graph、池容量和 state dtype 不是通用优化开关，恢复默认需重启服务；不沿用历史缩池值。BF16 SSM、FIA 与视觉 K=4304 回退边界见 [docs/known-pitfalls.md](../docs/known-pitfalls.md)。

## ShareGPT benchmark

```bash
bash ./bench_serving.sh --help   # 查看全部环境变量默认值
bash ./bench_serving.sh
MAX_CONCURRENCY=16 NUM_PROMPTS=100 VLLM_PORT=7979 bash ./bench_serving.sh
python3 diagnostics/summarize_serving_tails.py artifacts/bench-serving --last 1
```

- 选择与运行中服务匹配的 tokenizer；A/B 对比须使用相同的 `FLUSH_CACHE`（清 prefix cache，非编译缓存）与完整预热策略。
- `OUTPUT_DETAILS=1` 生成的原始 JSONL 可能含生成文本/错误，一般只分享短摘要；分位数不能跨轮直接合并，客户端 ITL 长间隔样本数不等于独立停顿次数。

## Ascend 950 混合批次 FIA 拆分评测

- **端到端对照**　用[启动脚本](npu/a5_fia_mixed_split_serve.sh)分别以 `off`、`on` 重启服务，配套运行[压测脚本](benchmarks/a5_fia_mixed_split_bench.sh)的 `run off`、`run on`。用 `inspect <服务日志>` 核对混合批次占比，`verify` 比对生成文本，`compare` 比较性能。
- **算子对照**　[算子基准](benchmarks/a5_fia_mixed_split_op_bench.py)按 Qwen 注意力形状测量 FIA 调用耗时。服务吞吐和输出一致性另见[跟踪单 #15](https://github.com/TallMessiWu/sglang-forge/issues/15)。

## 按需诊断

```bash
bash npu/npu_fault_kernel.sh <scheduler-PID>                             # 从已有 plog 查 fault kernel，不重跑服务
python3 diagnostics/summarize_serving_tails.py artifacts/bench-serving --last 1
```

## LLM profiling 功能验证

服务端与采集终端均需设置同一 `SGLANG_ADMIN_API_KEY`（`/start_profile` 与 `/stop_profile` 为管理接口），在两个 `llm/` 终端同机运行：

```bash
# 终端 1：先启动等待采集（V2 需服务端配 SGLANG_PROFILE_V2=1 并加 --profile-by-stage）
python3 -m sglang.profiler --url http://127.0.0.1:6969 \
  --output-dir ./artifacts/npu-profile --num-steps 5

# 终端 2：看到等待提示后发送请求
NUM_PROMPTS=8 MAX_CONCURRENCY=1 bash ./bench_serving.sh
```

常规非 daemon SRT 使用原生解析，trace 位于 `*_ascend_pt/ASCEND_PROFILER_OUTPUT/trace_view.json`（不生成 SGLang 后台解析状态文件）；profile 数据仅用于功能与事件检查，不用于吞吐验收。

## 测试与专题

```bash
python3 -m unittest discover -s tests -p 'test_*.py' -v
```

- FIA mixed split：`benchmarks/` 与 `npu/a5_fia_mixed_split_serve.sh`（按需在对应分支运行）。
- Apple Silicon MLX 64K 量化 KV 评测：`bash ./mlx/run_kv_quant_eval.sh`（单测 `tests/test_bench_kv_quant_64k.py`）。
- G6 性能停止结论与恢复 tag 见 [docs/known-pitfalls.md](../docs/known-pitfalls.md#g6-performance-archive)；不重新安排旧性能扫参。
