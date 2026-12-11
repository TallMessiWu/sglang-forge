# 四端硬件机器控制模式与证据分级（Machine Control Modes & Verification Tiers）

- Status: accepted

单人同时推进 Mac M5、RTX 5080 WSL2、Ascend NPU 与 H20 四台物理机，直接决定哪些机器允许 Agent 自主执行命令、哪些必须人工控机以及各自证据如何互认。我们采用三档 **Machine Control Mode** 与 **Verification Tier** 边界，避免双机源码分叉、环境污染和跨硬件误推：

1. **`Local Direct`（MacBook Pro M5 48GB）**：全部编码修改、静态/CPU/Mock 测试与 Apple MPS/Metal/MLX 真机验证都在本机完成，是源码修改的唯一源头。本机 Python/PyTorch 虚拟环境位于仓库根目录 `./.venv/bin/python`（含 `torch`、`pytest`、`ruff`、`pre-commit`）。
2. **`Controlled SSH Verifier`（RTX 5080 WSL2 via `RoachDesktop-WSL`）**：Agent 可通过 SSH 执行只读硬件检查、从 `origin` 拉取目标验证分支、运行 pytest/算子探针与短时推理并读取日志（虚拟环境位于 `~/codes/sglang-verify/.venv/bin/python`）；禁止直接在 5080 上修改源码留下双源分叉，未经当次明确授权禁止改写全局 CUDA/系统环境、自动下载大模型权重或强推分支。
3. **`Manual Remote`（Ascend NPU 与 H20）**：由用户手动选分支并运行仓库普通脚本后回传真实日志；其中 H20 机时紧缺，所有目标改动须先通过 Mac 单测与 5080 预验证，再以 ≤2 小时短时冲刺完成多卡压测与 Cookbook 认证。

- **Consequences**:
  - 任何一端的 **Verification Tier** 结论严禁跨硬件或跨层级外推（例如 5080 通过不代表 H20 多卡通过，CPU Mock 通过不代表真机通过）。
  - 5080 上如发现代码缺陷，仍回到 Mac 对应 `sglang/<worktree>/` 修复并普通推送，再由 5080 拉取复测。
