"""Per-rank diagnostics confined to the explicit four-step A14B warmup."""

import json
import os
import time
from contextlib import contextmanager, suppress
from pathlib import Path


def memory() -> dict:
    import torch

    values = {}
    for name, path in (
        ("VmRSS", "/proc/self/status"),
        ("Pss", "/proc/self/smaps_rollup"),
        ("MemAvailable", "/proc/meminfo"),
    ):
        with suppress(OSError, ValueError, IndexError):
            for line in Path(path).read_text().splitlines():
                if line.startswith(name + ":"):
                    values[name + "_kib"] = int(line.split()[1])
                    break
    with suppress(RuntimeError, AttributeError):
        device = torch.get_device_module()
        values.update(
            allocated_bytes=device.memory_allocated(),
            reserved_bytes=device.memory_reserved(),
            peak_bytes=device.max_memory_allocated(),
        )
    return values


class WarmupTrace:
    def __init__(self, session: Path, rank: int):
        self.path = session / "warmup" / f"rank-{rank}.jsonl"
        self.rank = rank
        self.active = False
        self.context: dict = {}

    def emit(self, event, **details):
        # Never replace a transfer exception with a secondary metrics failure.
        try:
            row = dict(self.context, event=event, time_ns=time.time_ns(), **details)
            row.update(memory())
            with self.path.open("a") as stream:
                stream.write(json.dumps(row) + "\n")
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            print(f"warmup diagnostic {self.path}: {exc}", flush=True)

    @contextmanager
    def request(self, layout):
        self.path.parent.mkdir(exist_ok=True)
        self.context = dict(layout, rank=self.rank, pid=os.getpid())
        self.active = True
        try:
            self.emit("request_start")
            yield
        except Exception as exc:
            self.emit("request_failed", error=str(exc)[:512])
            raise
        else:
            self.emit("request_returned")
        finally:
            self.active = False

    def step(self, stage, ctx, batch, server_args, step_index, t_host, timesteps_cpu):
        if self.active:
            self.context.update(step=step_index, timestep=int(t_host.item()))
            self.emit("step")

    def expert(self, stage, current_model, current_phase, batch):
        if self.active:
            self.emit("expert_selected", expert=current_phase)

    def transfer(self, direction, original, strategy, module, use, state):
        if not self.active:
            return original(strategy, module, use, state)

        import torch
        from torch.utils._python_dispatch import TorchDispatchMode

        details = {"direction": direction, "component": use.component_name}
        emit = self.emit

        # Observe the actual copy argument, including on an unpatched baseline.
        # Record only the first copy and any fault, not every weight in the DiT.
        class Copies(TorchDispatchMode):
            seen = False

            def __torch_dispatch__(self, func, types, args: tuple = (), kwargs=None):
                kwargs = kwargs or {}
                if func != torch.ops.aten._to_copy.default or "device" not in kwargs:
                    return func(*args, **kwargs)
                tensor = args[0]
                target = kwargs["device"]
                if target is None or tensor.device.type == target.type:
                    return func(*args, **kwargs)
                info = dict(
                    details,
                    source=str(tensor.device),
                    target=str(target),
                    non_blocking=kwargs.get("non_blocking", False),
                    tensor_bytes=tensor.numel() * tensor.element_size(),
                )
                if not self.seen:
                    self.seen = True
                    emit("first_copy", **info)
                try:
                    return func(*args, **kwargs)
                except Exception as exc:
                    emit("copy_failed", error=str(exc)[:512], **info)
                    raise

        self.emit("component_start", **details)
        try:
            with Copies():
                result = original(strategy, module, use, state)
        except Exception as exc:
            self.emit("component_failed", error=str(exc)[:512], **details)
            raise
        self.emit("component_end", **details)
        return result
