# 分支与归档约定

更新：2026-12-14。本页维护 `sglang/`、`sgl-kernel-npu/` 与参考子模块的仓库/worktree 约定及**永久恢复 tag**；活跃 PR 全景状态与阻塞依赖统一维护在 [上游 PR 全景看板 #41](https://github.com/TallMessiWu/sglang-forge/issues/41)，Ascend MXFP 重构目标与跨硬件演进蓝图分别见 [Tracking Issue #2](https://github.com/TallMessiWu/sglang-forge/issues/2) 与 [跨硬件演进总纲 #13](https://github.com/TallMessiWu/sglang-forge/issues/13)。本地当前 worktree 与分支以命令输出为准，不在本文维护易漂移的 HEAD 快照表。

## 仓库关系

| Checkout | origin | upstream | 主仓关系 |
| --- | --- | --- | --- |
| `sglang/<worktree>/` | `TallMessiWu/sglang` | `sgl-project/sglang` | 忽略的独立 worktree，不是子模块 |
| `sgl-kernel-npu/<worktree>/` | `TallMessiWu/sgl-kernel-npu` | `sgl-project/sgl-kernel-npu` | 忽略的独立 worktree，不是子模块 |
| `vllm-ascend/`、`MindIE-SD/`、`msmodelslim/`、`ops-transformer/` | 以实际 remote / `.gitmodules` 为准 | 各自官方仓库 | 参考子模块，不随清理自动更新 |

**`sglang/main/` 与 `sgl-kernel-npu/main/` 持有各自共享 `.git` 并追踪 `upstream/main`，必须保留。** 所有修改分支均在对应直属目录下拥有独立 worktree，不在已有 worktree 切换功能分支。操作前先执行：

```bash
git -C sglang/main worktree list --porcelain
git -C sglang/main branch -vv
git -C sgl-kernel-npu/main worktree list --porcelain
```

## 本地 remote 与 worktree 约定

- `sglang/`、`sgl-kernel-npu/` 的 `origin` 指向各自 fork，`upstream` 指向官方仓库；`upstream` 的 push URL 设为 `DISABLED`，默认 `push.default=simple`、`pull.ff=only`。两个 fork 的 `main` 仅作上游镜像。
- 主仓 `sglang-forge` 不是 fork，保留其 `origin`，不虚构 `upstream`；仅设置默认 push 到 `origin`、`push.default=simple` 和 `pull.ff=only`。
- 四个参考子模块（`vllm-ascend`、`MindIE-SD`、`msmodelslim`、`ops-transformer`）保留克隆主仓时的 detached checkout，操作前以 `git submodule status` 和实际工作区为准，不随清理切换分支或更新主仓 gitlink；参考代码版本不等于部署版本。
- `sglang/main/` 由原主 clone `qwen3.5_dense_w8a8/` 迁入并移除旧只读 `upstream-main/`（远端 `origin/junlin_qwen3.5_dense_w8a8` 保留）；`sgl-kernel-npu/` 已于 2026-11-28 解除子模块并迁为独立 worktree 容器。

## 历史对照与恢复点

### #43739 加载峰值对照基线

修改前使用正式 W4A8 分支历史提交 **`493372ce8fee4d8f69dd3d482cf711d840ce2bd7`**（即加载优化提交 `ab8f7cd9ce` 的直接父提交：已有在线 W4A8 Linear/MoE，仍在 post-load 量化，没有完成度 loader）。它是 `junlin_qwen3.5_moe_w4a8` 的祖先，fetch 后可按提交 detached 检出。`3cdd0182b9` 及 `archive/pr43739-perf-20261029` 已包含加载优化，不能当作“加载优化前”。

### #32602 rebase 恢复点

2026-10-30 经用户明确授权重排并使用限定旧远端提交的 `--force-with-lease` 发布（保留 main `52604e1d46` 同步、基线 `d1ef1f8f1a`、W4A4 `3abdc8dc08`、评审修复 `02342dab5039`、公共权重准备 `b5a1140f70` 及后续普通 merge `831438498f89`）。先于强推发布的远端恢复 tag：

| Tag | 保留版本 |
| --- | --- |
| `archive/pr32602-pre-rebase-20261030` | `745da0dccd`，本地已合并 main、尚未发布的版本 |
| `archive/pr32602-published-20261030` | `9c40660a60`，rebase 前的 PR head |
| `archive/pr32602-pre-main-rebase-20261109` | `831438498f89`，11-09 同步上游 `main` 前最后发布的版本 |

<a id="g2-runtime-record"></a>

## 已归档分支

2026-10-29 用户确认：下表各 HEAD 先发布并核对远端 tag，再删除对应分支及 6 个旧 worktree。**归档 tag 保留源码，不代表该版本仍适合当前部署。**

以下 tag 均带前缀 **`archive/cleanup-20261029/`**，后接表中原分支全名：

| 原分支（也是 tag 后缀） | HEAD | 保留原因 |
| --- | --- | --- |
| `junlin/w4a8-shared-execution` | `24e100f1e8429bde02f3e81221c4392e9e69934b` | G2.1 原实现/验收来源 |
| `junlin/modelslim-mixed-gate-up` | `2ef4c276be4b3fa6b7e4578a2d738ec00c0dd668` | G2.1 离线验收载体 |
| `junlin/diffusion-mxfp8-shared-execution` | `6eb8e1dd1c91678284d1355cdb182a85ab4e9863` | G2.2 原验收来源 |
| `junlin/ascend-mxfp-capabilities` | `d6a46f90d97039e14476be47468c996f11caf603` | G2.3 原验收来源 |
| `junlin/npu-mamba-clear-index-copy` | `d38039ef6e32a866a3c421a275cf19f504f9bd58` | 暂停的清零实验，无稳定 serving 收益 |
| `junlin_qwen3.5_moe_w8a8` | `3d72a9dc00d6f9b0139847e54fb99a21cbe85ca1` | 已关闭 #32266 的历史实现 |
| `junlin_diffusion_w4a4` | `5a2befa888901a4e21774c5ce25fb2de3391c25b` | 已合入 #22338 的旧分支 |
| `junlin_diffusion_w8a8` | `e31f5582976f1afcbb08aaf4a232814b0ce63ef3` | 已合入 #24918 的旧分支 |
| `archive/gemma-rmsnorm-sglang-capability-dispatch` | `2a86efda4207091c19bc437e83cefb2a133b068b` | 已关闭 #32908，现由构建期 provider 取代 |
| `junlin_npu_platform_capabilities` | `b2b02108736d30ab1c3b3d2199ce33e318df3201` | 已关闭 #32776 的旧能力设计 |

Wan 原 G2 权重路径与现成验证命令见 [diffusion/README.md](../diffusion/README.md)。repack 工具仍保留：显式选择量化描述，权重旋转张量与描述键同步映射，双 transformer 完整性分别检查；不要自动重跑转换。

<a id="performance-archive"></a>

### G6 性能恢复点

| 仓库 / 入口 | SHA |
| --- | --- |
| SGLang tag `archive/pr43739-perf-20261029` | `a9b402d91698455dd439eaa4f7cba3a5bc636235` |
| SGLang tag `archive/pr43739-perf-pr36426-20261029` | `0c5fc52e8749ddabbdc60ea62174f605462ff30f` |
| 主仓旧探针/命令版本（从 Git 取回） | `5fe3bc7bd5bfe008aad4bd900954fd5ebd002958` |

结论统一见 [G6 归档](known-pitfalls.md#g6-performance-archive)。恢复修改必须另建 `sglang/<name>/` worktree，不在当前正式 PR 或临时目录上继续实验。

### 未删除项

远端还有大量旧 backup/probe/其他作者风格的 refs，归属与独有提交用途未充分确认，本轮不批量删除。保留主 clone、LoRA、repack、只读上游快照及全部活跃 PR/组合分支；不因“不是当前任务”就删除。
