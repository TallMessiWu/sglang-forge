"""Opt-in DiT-only strategy selection inside a disposable experiment worker."""

EXPERTS = ("transformer", "transformer_2")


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
        result = original(strategy, module, use, state)
        restored = module.get_parameter(key)
        if not restored.is_cpu or (ptr is not None and ptr != restored.data_ptr()):
            raise RuntimeError(f"{name} 未恢复预期 CPU 权重")
        self.observed[name] = self.mode
        return result
