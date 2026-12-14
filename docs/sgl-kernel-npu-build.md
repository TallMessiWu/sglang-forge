# sgl-kernel-npu 构建与 target wheel

本文记录当前开发 fork、上游同步方式，以及 910/950 target wheel 的构建和验证边界。活跃 PR 状态见 [上游 PR 全景看板 #41](https://github.com/TallMessiWu/sglang-forge/issues/41)（Ascend MXFP 重构目标见 [Tracking Issue #2](https://github.com/TallMessiWu/sglang-forge/issues/2)），worktree 与归档约定见 [branches.md](branches.md)。Agent 执行此类任务时使用 [`$sgl-kernel-npu-dev`](../.agents/skills/sgl-kernel-npu-dev/SKILL.md) skill。

## 仓库与远程

```text
origin   https://github.com/TallMessiWu/sgl-kernel-npu.git
upstream https://github.com/sgl-project/sgl-kernel-npu.git
```

`sgl-kernel-npu/` 与 `sglang/` 一样作为被主仓忽略的独立 worktree 容器管理：`sgl-kernel-npu/main/` 持有共享 `.git` 并追踪 `upstream/main`，功能开发在 `sgl-kernel-npu/<worktree>/` 中进行并推到 `origin`。

首次初始化（如需重建）：

```bash
git clone https://github.com/TallMessiWu/sgl-kernel-npu.git sgl-kernel-npu/main
git -C sgl-kernel-npu/main remote add upstream https://github.com/sgl-project/sgl-kernel-npu.git
git -C sgl-kernel-npu/main remote set-url --push upstream DISABLED
git -C sgl-kernel-npu/main fetch upstream main
git -C sgl-kernel-npu/main branch --set-upstream-to=upstream/main main
```

如果 `upstream` 已存在，不要重复添加；先用 `git -C sgl-kernel-npu/main remote -v` 核对。

## 当前 Gemma RMSNorm 架构

[sgl-kernel-npu #638](https://github.com/sgl-project/sgl-kernel-npu/pull/638) 与 [SGLang #32745](https://github.com/sgl-project/sglang/pull/32745) 配对：

- SGLang 始终调用 `sgl_kernel_npu.norm.gemma_rmsnorm.npu_gemma_rms_norm(input, weight, eps=1e-6) -> (output, rstd)`。
- 910 wheel（A2/A3）只安装 native Gemma ACLNN provider。
- 950 wheel（A5）只安装基于 `npu_rms_norm(input, 1 + weight, eps)` 的 ACLNN provider。
- provider 源码按 target 放在 `python/sgl_kernel_npu/target_providers/<target>/`（`Ascend910`、`Ascend950`），相对路径就是最终模块路径；setuptools `build_py` 调用 `build_tools/target_provider.py`，要求 `SGL_KERNEL_NPU_BUILD_TARGET` 为 `Ascend910` 或 `Ascend950`（未设置时构建直接失败），将选定目标的 `.py` 文件 staging 进 `sgl_kernel_npu/`、禁止与公共模块冲突、要求两个目标提供一致的模块集合，并在打包 wheel 时排除 `target_providers/`。最终 `build/lib`、wheel、`site-packages` 只含目标实现，不做运行时 SoC 分支。
- ordinary 与 residual API 保持稳定；residual `sgl_kernel_npu.norm.add_rmsnorm_bias.add_gemma_rms_norm(hidden_state, weight, residual, variance_epsilon) -> (norm_output, residual_sum)` 使用 `npu_add_rms_norm(hidden_state, residual, 1.0 + weight, variance_epsilon)`。

逻辑 wheel target 与底层编译 target 分离：wheel target 只决定 Gemma provider，CMake target 决定 C++ kernel 如何编译。`csrc/CMakeLists.txt` 按 `Ascend950*` 选择 `arch35` 并启用 A5 专属算子（如 `kv_compress_epilog`），所以 A5 的 kernels 必须用具体 A5 型号编译，不能再用 `Ascend910_9382` 兼容目标。

## 机器与 SOC 命名

跑 A5 验证的评测服务器是 **Ascend950PR = A5**，不是 A3/910_93。判据是 `npu-smi info` 的 **Chip Name** 列——`build.sh` 的自动探测就是 grep 这一列（A5 从设备级查询 `npu-smi info -t board -i 0` 读到 `Chip Name: Ascend950*`；A2/A3 需要 `-c 0`，见 `build.sh` 的 `detect_soc_version()`）：

| 代际 | `npu-smi` Chip Name | 探测出的 SOC_VERSION |
| --- | --- | --- |
| A2 | `910B*` | `Ascend910B1` |
| A3 | `Ascend910*` | `Ascend910_9382` |
| A5 | `Ascend950*` | `Ascend950` |

构建别名（`910B` / `910` / `910C` / `950`）与 wheel provider 的对应见下节「构建」的表，不在这里重复。

探测不到设备（无 `npu-smi` 的构建容器）时回落 `Ascend910_9382`，即 A3 兼容目标；出 A5 的 wheel 前先核对这一列，或显式传 `950`。实际用户、模型和 benchmark 路径以部署环境为准。

## 构建

先看当前分支帮助，避免沿用旧命令：

```bash
cd sgl-kernel-npu/<worktree>   # 例如 sgl-kernel-npu/main
bash build.sh -h
```

只构建 `sgl_kernel_npu` wheel：

```bash
# 在有 NPU 的机器上自动检测 A2/A3/A5
bash build.sh -a kernels

# 显式目标
bash build.sh -a kernels 910    # A2/A3 native Gemma provider
bash build.sh -a kernels 950    # A5 ACLNN Gemma provider，CMake 目标 Ascend950PR_9599
```

支持的常用别名：

| 逻辑平台 | 常用输入 | wheel provider |
| --- | --- | --- |
| A2 | `910B` / `Ascend910B1` | 910 native |
| A3 | `910` / `910C` / `Ascend910_9382` | 910 native |
| A5 | `950` / `Ascend950` / `Ascend950PR_*` / `Ascend950DT_*` | 950 ACLNN |

不传目标时使用 `npu-smi` 检测；无设备环境回落到 `Ascend910_9382`。自动检测和 `950` 别名都不区分 A5 具体型号，kernels 统一用官方 950 release 包所用的 `Ascend950PR_9599` 编译；其他型号（如 `Ascend950PR_958b`）显式传入即可原样生效。为 A5 发布或验收时建议显式传 `950`，并核对构建日志中的 `CMake SOC_VERSION: Ascend950PR_9599` 和 `Wheel SOC_VERSION: Ascend950`。不带 `-a` 的完整构建不支持 A5，DeepEP 与 kernels 需分别构建。

产物位于 `output/`：

```bash
ls output/sgl_kernel_npu-*.whl
pip install --force-reinstall --no-deps output/sgl_kernel_npu-*.whl
```

## 验证

验证必须覆盖最终 staged/installed artifact，不能只 import 源码树：

```bash
# PR #638 的 provider/staging 单测
python -m pytest \
  tests/python/sgl_kernel_npu/test_build_targets.py \
  tests/python/sgl_kernel_npu/test_gemma_rmsnorm_provider.py \
  tests/python/sgl_kernel_npu/test_target_provider.py -q

# 从干净环境确认实际导入路径和安装的 provider 实现
python -I -c "import inspect; from sgl_kernel_npu.norm.gemma_rmsnorm import npu_gemma_rms_norm as op; print(inspect.getfile(op)); print(inspect.getsource(op))"
```

构建验收至少检查：

1. 每次构建后，在 `python/sgl_kernel_npu/build/lib*/sgl_kernel_npu/norm/gemma_rmsnorm.py` 检查 staged 实现，与目标的 `target_providers/<target>/norm/gemma_rmsnorm.py` 对照。
2. 选定上一步构建的具体 wheel，用 `unzip -Z1 "$wheel"` 检查清单，用 `unzip -p "$wheel" sgl_kernel_npu/norm/gemma_rmsnorm.py` 对照 staged 实现（`wheel` 取该产物路径）。顶层 Python 包应只有 `sgl_kernel_npu`，排除 `target_providers/` 和曾被意外打包的 `build_tools/`。
3. 安装后的 `site-packages` 与 wheel 内容一致。
4. 950 跑 ordinary/residual 数值测试与 Qwen3.5 e2e；910B/910C 跑 native provider smoke。

静态/CPU 测试不能替代真实 NPU 验证。使用错误 target 的 wheel 不受支持。

### 算子注册与 wheel 对照的历史教训

- **设备 kernel 编过不代表 Python 算子已注册。** 2026-09 的 `causal_conv1d` 故障来自 host/注册仍在 A3-only 门内。核对 host、device 源、schema、impl 和头文件声明的条件是否一致；跨代际共享入口与内部 arch 实现分别检查，不能因缺符号就全局放开所有专属算子。
- **A/B 先核对完整 diff 和实际构建 target。** 旧 MTP 集成分支还混入 cache-loc 修复，不能把全部差异归给 recurrent kernel；兼容目标 `Ascend910_9382` 的成功也不是原生 `arch35` 证据。需记录两侧提交、构建日志与安装来源，再解释结果。
- **通过同一 golden 容差不等于两实现相同。** 历史 #808/#823 的矩阵均过容差，但跨 wheel 逐元素比较仍发现 BF16 单 ULP 差异；部分脚本数值失败也退出 0，应读失败统计。微基准收益不能直接推为模型 e2e 收益。这些是按需对照的方法，不为用户已跳过的数值验收新增前置。

## 环境问题

旧版文档记录过 CANN beta 头文件缺失和 `-Wframe-larger-than` 被 `-Werror` 提升等环境问题。这些不是默认源码修改步骤；只有当前构建日志再次出现相同错误时，才按实际 CANN 安装定位。不要预先修改编译参数或系统头文件。

历史 `cann-9.1.T560` 部署曾缺 `include/experiment/` 中的 `prof_common.h`、`aprof_pub.h` 等头文件，影响 AscendC 源码编译。不能据此推断当前服务器仍缺文件，也不能推断不使用这些头文件的 Triton 路径已通过完整环境验证。

常用定位：

```bash
find /usr/local/Ascend -name '<missing-header>.h' 2>/dev/null
git diff --check
```

若只需要 kernel wheel，优先 `-a kernels`，避免把 DeepEP、attentions 或 memory-saver 的独立环境问题混入当前验证。
