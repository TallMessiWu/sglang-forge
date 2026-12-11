# Diffusion 启动入口

在 `diffusion/` 运行（NPU 专属入口位于 `diffusion/npu/`，公共图片素材位于 `diffusion/assets/`），使用用户已安装的目标 SGLang 环境；脚本不 fetch、切分支、改 PYTHONPATH 或自动打补丁。

```bash
bash ./npu/ti2v_bf16.sh 0
bash ./npu/ti2v_online_mxfp8.sh 0
bash ./npu/i2v_offline_mxfp8.sh 0
```

| 入口 | 默认模型 / 用途 |
| --- | --- |
| `t2v_bf16.sh`、`t2v_online_mxfp4.sh` | 原始 Wan2.2-T2V-A14B-Diffusers，BF16 / 在线 NPU FP4 |
| `t2v_offline_mxfp4.sh` | T2V 预量化 MXFP4 checkpoint |
| `ti2v_bf16.sh`、`ti2v_online_mxfp4.sh`、`ti2v_online_mxfp8.sh` | 原始 Wan2.2-TI2V-5B-Diffusers |
| `ti2v_offline_mxfp4.sh`、`ti2v_offline_mxfp8.sh`、`ti2v_int8.sh` | 对应预量化 TI2V checkpoint |
| `i2v_offline_mxfp8.sh` | 现成 Wan2.2-I2V-A14B-Diffusers-MXFP8-G2，自动 MXFP8 FA 验证 |
| `probe_npu_graph_mxfp.py` | Ascend NPU Graph + MXFP8/MXFP4/FA 算子入图可行性探针（R4.1） |
| `probe_npu_sp_comm_quant.py` | Ascend 多卡 Ulysses SP 低比特通信量化微基准探针（R4.2，支持 `--cpu-smoke`） |

默认全部权重路径指向 `/mnt/share/weight/...`，所有入口均支持 `MODEL_PATH` 覆盖与 `EXTRA_ARGS` 透传（按空白分词、不执行 shell 表达式）；prompt、尺寸和步数直接写在各脚本中，修改前核对实际权重。在线必须用原始 BF16/FP16 权重；离线以描述自动检测 scheme。TI2V BF16 与 I2V 入口传入 `assets/gyro.jpg`；其余现有 TI2V 入口未传图片，是该模型的文本生成模式，不能与图片输入结果直接比较。

所有入口复用 `../../llm/npu/common/npu-launch.sh`：显式卡号数量传给 `--num-gpus`，不硬设 LLM TP；`all` 使用全部卡，不传默认 1 卡且不清理。占用时 Enter 清理、P 保留、R 换空闲卡、W 自动等待空闲卡、Esc 取消；详见 [设备规则](../llm/README.md)。不要脱离主仓单独复制 shell 文件。

I2V 脚本将视频、日志和缓存写入执行目录的 `outputs_i2v_mxfp8_fa_check/`，当前请求 1024×720、81 帧、40 步。默认开启 `SGLANG_DIFFUSION_ENABLE_MXFP8_ATTENTION=1`，不强制后端；需要看到运行时 `Using MXFP8 quantized Ascend Flash Attention.`，fallback 生成成功不算 MXFP8 FA 验收。换图片后检查缩放后的 token 对齐。

## I2V profiling

安装包含 [#47856](https://github.com/sgl-project/sglang/pull/47856) 的 SGLang 后，在本目录使用已有采集脚本。默认权重为 `/mnt/share/weight/Wan2.2-I2V-A14B-Diffusers-MXFP8-G2`，可用 `MODEL_PATH` 覆盖；卡号按机器选择。

```bash
bash ./npu/i2v_profile.sh mxfp8 0
```

默认 2 步请求预热 + 2 步正式生成，1024×720、81 帧、全阶段采集。脚本会等 SGLang 的后台解析完成，输出位于 `outputs_i2v_profile/mxfp8-*/`，包括 `run.log`、视频和各 rank 的 `traces/`。生成结束与解析完成是两个时点；以各 capture 的 `sglang_analysis.json` 为 `succeeded` 且 `trace_view.json` 非空确认解析完成，不以视频已保存代替。

若只中断了等待，使用已有输出目录继续只读等待，无需重跑生成或启动补解析：

```bash
python3 ./npu/wait_npu_profile.py ./outputs_i2v_profile/实际运行目录/traces --expected-ranks 1
```

多卡采集时向 `i2v_profile.sh` 传入多个卡号，并将等待工具的 `--expected-ranks` 改成实际卡数。短步数视频不用于画质验收，开启 profiling 的耗时不作为性能结论。

普通脚本已移除过时的裸 `--warmup` 参数（需要预热时可通过 `EXTRA_ARGS="--warmup-mode request --warmup-steps 2"` 传入）；运行成功、视频观感、数值与性能不是同一结论。原 G2 已报告场景及新 head 未测范围见 [GitHub Issue #2](https://github.com/TallMessiWu/sglang-forge/issues/2)。TI2V BF16 已改为原生 `sglang generate` 并删除重复 Python 包装器；目前仅做 CPU/mock 参数回归，尚无此入口迁移后的 NPU 生成结果。

旧的未导出 Cache-DiT shell 赋值已移除，不自动启用缓存；需要时由用户显式配置环境。图片素材集中在 `assets/`；旧 PR 草稿、Python `DiffGenerator` 包装器、独立离线解析脚本 `analyze_npu_profile.py` 与量化描述样例 `diffusion_quant_descriptions/` 已删除，历史可从 Git 取回，不作为部署前置。
