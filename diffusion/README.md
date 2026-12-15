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
