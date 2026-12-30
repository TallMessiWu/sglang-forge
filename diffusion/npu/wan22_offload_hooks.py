"""Opt-in DiT-only strategy selection inside a disposable experiment worker."""

from contextlib import contextmanager

COPY_FLAGS = {"sync": False, "async": True, "snapshot": None}
EXPERTS = ("transformer", "transformer_2")


@contextmanager
def sync_only(module):
    """Fail before enqueueing an unexpected full-model async D2H."""
    move = module.to
    previous = vars(module).get("to")
    called = False

    def checked(device, **kwargs):
        nonlocal called
        if str(device) != "cpu" or kwargs.get("non_blocking", False) is not False:
            raise RuntimeError("禁止完整专家异步回传或意外的目标设备")
        called = True
        return move(device, **kwargs)

    module.to = checked
    try:
        yield
        if not called:
            raise RuntimeError("未观察到组件卸载调用")
    finally:
        if previous is None:
            del module.to
        else:
            module.to = previous


class ExpertExperiment:
    def __init__(self, mode):
        if mode not in ("sync", "snapshot"):
            raise ValueError("完整模型禁止实验性异步卸载")
        self.mode = mode
        self.observed = {}

    def select(self, strategy, component_name, *args, **kwargs):
        from sglang.multimodal_gen.runtime.managers.memory_managers.residency.strategies import (
            ComponentOffloadStrategy,
            SnapshotOffloadStrategy,
        )

        if component_name not in EXPERTS:
            return strategy
        if type(strategy) is not ComponentOffloadStrategy:
            raise RuntimeError(f"{component_name} 未使用组件卸载")
        # The public snapshot option is CUDA-only. Test the underlying class
        # without altering ServerArgs validation or the global platform.
        return SnapshotOffloadStrategy() if self.mode == "snapshot" else strategy

    def finish(self, original, strategy, module, use, state):
        from sglang.multimodal_gen.runtime.managers.memory_managers.weight_snapshot import (
            weight_snapshot,
        )

        name = use.component_name
        if name not in EXPERTS:
            return original(strategy, module, use, state)
        key, weight = next(module.named_parameters())
        if weight.is_cpu:  # request cleanup may visit an already released expert
            return original(strategy, module, use, state)
        snapshot = weight_snapshot(module)
        if (snapshot is not None) != (self.mode == "snapshot"):
            raise RuntimeError(f"{name} 的实际快照与实验计划不符")
        ptr = snapshot[key].data_ptr() if snapshot is not None else None
        del snapshot, weight
        with sync_only(module):
            result = original(strategy, module, use, state)
        restored = module.get_parameter(key)
        if not restored.is_cpu or (ptr is not None and ptr != restored.data_ptr()):
            raise RuntimeError(f"{name} 未恢复预期 CPU 权重")
        self.observed[name] = self.mode
        return result
