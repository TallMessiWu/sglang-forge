"""Bounded component transfers. Each rank runs in a fresh, single-device process."""

import torch
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
    ResidencyState,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.strategies import (
    ComponentOffloadStrategy,
    SnapshotOffloadStrategy,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.weight_snapshot import (
    weight_snapshot,
)
from wan22_offload_hooks import COPY_FLAGS


class Payload(torch.nn.Module):
    """Override only the D2H flag on the synthetic component, never on a model."""

    def __init__(self, mode, mib):
        super().__init__()
        self.mode = mode
        self.copy_flag = None
        self.weight = torch.nn.Parameter(
            torch.full((mib * 524288,), 3.5, dtype=torch.bfloat16), requires_grad=False
        )

    def to(self, *args, **kwargs):
        device = args[0] if args else kwargs.get("device")
        if (
            isinstance(device, (str, torch.device))
            and torch.device(device).type == "cpu"
            and not self.weight.is_cpu
        ):
            if self.mode == "async":
                kwargs["non_blocking"] = True
            self.copy_flag = kwargs.get("non_blocking", False)
        return super().to(*args, **kwargs)


class Component:
    def __init__(self, mode, mib):
        if mode not in ("sync", "async", "snapshot") or not 0 < mib <= 1024:
            raise ValueError("不支持的策略或组件大小")
        self.module = Payload(mode, mib)
        self.strategy = (
            SnapshotOffloadStrategy()
            if mode == "snapshot"
            else ComponentOffloadStrategy()
        )
        self.use = ComponentUse(stage_name="denoise", component_name="transformer")
        self.state = ResidencyState()

    def load(self):
        self.module.copy_flag = None
        self.cpu_ptr = self.module.weight.data_ptr()
        self.strategy.prepare_for_use(self.module, self.use, self.state)
        self.strategy.wait_for_use(self.module, self.use, self.state)

    def release(self):
        self.strategy.finish_use(self.module, self.use, self.state)

    def verify_loaded(self):
        w = self.module.weight
        snapshot = weight_snapshot(self.module)
        if w.is_cpu or not (w == 3.5).all().item():
            raise ValueError("H2D 数据校验失败")
        if (snapshot is not None) != (self.module.mode == "snapshot"):
            raise ValueError("快照策略未生效")

    def verify(self):
        w = self.module.weight
        self.copy_flag = self.module.copy_flag
        self.restored = w.data_ptr() == self.cpu_ptr
        expected = COPY_FLAGS[self.module.mode]
        if self.copy_flag is not expected or (expected is None and not self.restored):
            raise ValueError("实际 D2H 参数或快照存储不符")
        if (
            not w.is_cpu
            or weight_snapshot(self.module) is not None
            or not (w == 3.5).all().item()
        ):
            raise ValueError("回传数据或快照释放校验失败")


def measure(component, barrier, compute, trial):
    """Measure return and completion separately. No outstanding work at boundaries."""
    import resource
    from time import perf_counter

    device = torch.get_device_module()
    device.synchronize()
    device.reset_peak_memory_stats()
    order = ["serial", "concurrent"] if trial % 2 else ["concurrent", "serial"]
    row = {}
    for experiment in ("release", *order):
        barrier.wait()
        start = perf_counter()
        component.load()
        device.synchronize()
        load_ms = (perf_counter() - start) * 1000
        component.verify_loaded()
        device.synchronize()
        barrier.wait()
        start = perf_counter()
        component.release()
        submitted = perf_counter()
        if experiment == "serial":
            device.synchronize()
        if experiment != "release":
            compute()
        device.synchronize()
        row[experiment + "_ms"] = (perf_counter() - start) * 1000
        component.verify()
        if experiment == "release":
            row.update(
                load_ms=load_ms,
                submit_ms=(submitted - start) * 1000,
                copy_flag=component.copy_flag,
            )
    return dict(
        row,
        valid=True,
        peak_bytes=device.max_memory_allocated(),
        rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def run_rank(root, mode, rank, config, barrier):
    import json
    import os
    from importlib import import_module

    from sglang.multimodal_gen.runtime.platforms import current_platform
    from wan22_usp import versions

    npu = import_module("torch_npu").npu
    torch.set_num_threads(1)
    if not current_platform.is_npu() or npu.device_count() != 1:
        raise RuntimeError("每个实验进程仅可见一张 NPU")
    npu.set_device(0)
    device = current_platform.get_local_torch_device()
    stream = npu.Stream()
    x = torch.ones((4096, 4096), device=device, dtype=torch.bfloat16)
    out = torch.empty_like(x)

    def compute():
        with npu.stream(stream):
            for _ in range(8):
                torch.mm(x, x, out=out)

    stack = versions()
    hardware = npu.get_device_name(0)
    with (root / "samples.jsonl").open("x") as log:
        for mib in config["sizes_mib"]:
            component = Component(mode, mib)
            for trial in range(config["micro_repeats"] + 1):
                row = measure(component, barrier, compute, trial)
                if out[0, 0].item() != 4096:
                    raise RuntimeError("独立计算结果异常")
                row.update(
                    rank=rank,
                    mode=mode,
                    mib=mib,
                    trial=trial,
                    versions=stack,
                    hardware=hardware,
                    device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                )
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
            del component
