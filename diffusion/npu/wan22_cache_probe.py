"""Per-rank Wan2.2 execution evidence, collected separately from benchmarks."""

import json
import math
import time
from functools import partial
from pathlib import Path

METHODS = {
    ("bf16", "bf16"): "UnquantizedLinearMethod",
    ("mxfp8", "online"): "NPUMXFP8LinearMethod",
    ("mxfp4", "online"): "NPUMXFP4DiffusionLinearMethod",
    ("mxfp8", "offline"): "ModelSlimMXFP8Scheme",
    ("mxfp4", "offline"): "ModelSlimMXFP4Scheme",
}


def _forward_errors(record: dict, ranks: list[dict]):
    steps = list(range(record["sample"]["num_inference_steps"]))
    method = METHODS[record["precision"], record["source"]]
    experts = (
        ["transformer"]
        if record["task"] == "ti2v"
        else ["transformer", "transformer_2"]
    )
    schedule: dict[int, str] = {}
    for rank in ranks:
        branches = [False, True] if record["cards"] == 1 else [bool(rank["rank"])]
        expected = [(i, neg) for i in steps for neg in branches]
        if [(r["step"], r["negative"]) for r in rank["rows"]] != expected:
            yield "CFG 分支或步序不符"
        if rank["combined"] != steps:
            yield "缺少 CFG 合并"
        if rank.get("attention") != ["torch.bfloat16"]:
            yield "无法确认 BF16 自注意力执行"
        seen = set()
        for row in rank["rows"]:
            expert = row["expert"]
            if schedule.setdefault(row["step"], expert) != expert:
                yield "CFG 分支使用的 DiT 不一致"
            count, total = row["blocks"], row["total"]
            if record["cache"] == "cache_dit" and count == 0:
                yield "Cache-DiT 未执行前置计算块"
            if total <= 0 or not 0 <= count <= total or row["cache"] != record["cache"]:
                yield "实际缓存模式或执行层数不符"
            key = expert, row["negative"]
            if key not in seen and count != total:
                yield "分支或专家首步错误复用"
            seen.add(key)
            if record["cache"] == "teacache" and count != total:
                params = record["sample"]["teacache_params"]
                start, end = params["start_skipping"], params["end_skipping"]
                if end < 0:
                    end += len(steps)
                if count or not start <= row["step"] < end:
                    yield "TeaCache 跳步窗口或复用层数不符"
            # Some ModelSlim checkpoints intentionally leave sensitive layers unquantized.
            methods = set(row["methods"])
            if count and (
                method not in methods or methods - {method, "UnquantizedLinearMethod"}
            ):
                yield f"DiT 量化执行与期望的 {method} 不符"
    if sorted(set(schedule.values())) != experts or list(schedule.values()) != sorted(
        schedule.values()
    ):
        yield "DiT 专家切换不完整"


def validate(record: dict, ranks: list[dict]) -> dict:
    """Recompute results from raw observations, including when reading a saved run."""
    reasons: set[str] = set()
    if [r["rank"] for r in ranks] != list(range(record["cards"])):
        reasons.add("缺少或重复的 CFG rank")
    peaks = [r["peak_mb"] for r in ranks]
    if any(not math.isfinite(mb) or mb <= 0 for mb in peaks):
        reasons.add("无效的峰值显存")
    result = {"ranks": ranks, "peak_mb": max(peaks, default=0)}
    if record["phase"] != "timing":
        reasons.update(_forward_errors(record, ranks))
        rows = [row for rank in ranks for row in rank["rows"]]
        hits = sum(row["blocks"] < row["total"] for row in rows)
        if record["cache"] != "off" and not hits:
            reasons.add("缓存零命中")
        if record["cache"] == "off" and hits:
            reasons.add("关缓存后仍然跳过计算")
        result.update(hits=hits, forwards=len(rows))
    return dict(result, valid=not reasons, reasons=sorted(reasons))


def begin(session_dir: Path, out: Path) -> None:
    """Each isolated generator handles one synchronous request at a time."""
    if any(out.glob("rank-*.json")):
        raise FileExistsError(f"{out} 已有 rank 记录")
    (session_dir / "current").write_text(str(out.resolve()))


def finish(out: Path, record: dict) -> dict:
    # Rank zero can return before its peer flushes its own local evidence.
    paths = [out / f"rank-{i}.json" for i in range(record["cards"])]
    deadline = time.monotonic() + 10
    while not all(path.exists() for path in paths) and time.monotonic() < deadline:
        time.sleep(0.05)
    return validate(record, [json.loads(p.read_text()) for p in paths if p.exists()])


def prepare(session_dir: Path, phase: str) -> None:
    """Propagate instrumentation only to this isolated DiffGenerator's children."""
    from sglang.multimodal_gen.runtime.entrypoints import launch_server

    # SGLang uses spawn. Patching model classes in the parent would have no effect.
    launch_server.bootstrap_scheduler_process = partial(
        _start_rank, session_dir.resolve(), phase
    )


def _start_rank(session_dir: Path, phase: str, spec) -> None:
    from sglang.multimodal_gen.runtime.managers.worker_bootstrap import (
        bootstrap_scheduler_process,
    )

    RankProbe(session_dir, phase, spec.rank).register()
    bootstrap_scheduler_process(spec)


class RankProbe:
    """One scheduler rank, one active request, two independent CFG branches."""

    def __init__(self, session: Path, phase: str, rank: int):
        self.current = session / "current"
        self.phase = phase
        self.rank = rank
        self.rows: list[dict] = []
        self.combined: list[int] = []
        self.methods: set[str] = set()
        self.blocks = 0
        self.recorder = None
        self.observed = set()
        self.attention: set[str] = set()

    def register(self) -> None:
        # Resolve all targets at SGLang's plugin boundary after platform activation.
        from sglang.multimodal_gen.runtime.platforms.plugins import (
            HookRegistry,
            HookType,
        )

        def register(target, hook, kind):
            HookRegistry.register("sglang.multimodal_gen.runtime." + target, hook, kind)

        register(
            "managers.gpu_worker.GPUWorker._execute_forward_common",
            self.request,
            HookType.AROUND,
        )
        if self.phase == "timing":
            return
        register(
            "pipelines_core.stages.denoising.DenoisingStage._predict_noise_with_cfg",
            self.predict,
            HookType.AROUND,
        )
        register(
            "models.dits.wanvideo.WanTransformer3DModel._unpatchify",
            self.observe,
            HookType.BEFORE,
        )
        register(
            "layers.attention.backends.ascend_fa.AscendFAImpl.forward",
            self.fa,
            HookType.AFTER,
        )

    def request(self, original, worker, req, **kwargs):
        import torch

        if req.is_warmup or not self.current.exists():
            return original(worker, req, **kwargs)
        out = Path(self.current.read_text())
        self.rows.clear()
        self.combined.clear()
        self.attention.clear()
        self.blocks = 0
        self.methods.clear()
        if self.phase == "calibration":
            from wan22_teacache import Recorder

            self.recorder = Recorder()
        # GPUWorker resets the allocator peak before the pipeline call on every rank.
        output = original(worker, req, **kwargs)
        row = {
            "rank": self.rank,
            "peak_mb": torch.get_device_module().max_memory_allocated() / (1024**2),
        }
        if self.phase != "timing":
            row.update(
                rows=self.rows, combined=self.combined, attention=sorted(self.attention)
            )
        if self.recorder is not None:
            row["trajectory"] = self.recorder.rows
            self.recorder = None
        path = out / f"rank-{self.rank}.json"
        pending = path.with_suffix(".pending")
        pending.write_text(json.dumps(row, allow_nan=False))
        pending.replace(path)
        return output

    def fa(self, _output, impl, query, key, value, attn_metadata, *args, **kwargs):
        if not impl._is_cross_attention:
            metadata = impl._resolve_metadata(attn_metadata)
            if metadata and metadata.precision not in (None, "bf16"):
                self.attention.add(metadata.precision)
            else:
                self.attention.add(str(query.dtype))

    def predict(
        self, original, stage, *, current_model, timestep_index, batch, **kwargs
    ):
        # Cache-DiT temporarily replaces model.blocks inside forward. Attach to
        # the real FFN projections before that swap, and count completed blocks.
        self.total = len(current_model.blocks)
        if current_model not in self.observed:
            for block in current_model.blocks:
                block.ffn.fc_out.register_forward_hook(self.ffn)
            self.observed.add(current_model)
        self.expert = (
            "transformer" if current_model is stage.transformer else "transformer_2"
        )
        self.cache = "cache_dit" if stage._cache_dit_enabled else "off"
        if batch.enable_teacache and batch.teacache_params is not None:
            self.cache = "teacache" if self.cache == "off" else "conflict"
        value = original(
            stage,
            current_model=current_model,
            timestep_index=timestep_index,
            batch=batch,
            **kwargs,
        )
        self.combined.append(timestep_index)
        return value

    def ffn(self, layer, _inputs, _output):
        method = layer.quant_method
        if type(method).__name__ == "ModelSlimLinearMethod":
            method = layer.scheme
        self.methods.add(type(method).__name__)
        self.blocks += 1

    def observe(self, _model, hidden_states, timestep_embeddings, grid_size):
        from sglang.multimodal_gen.runtime.managers.forward_context import (
            get_forward_context,
        )

        ctx = get_forward_context()
        step = ctx.current_timestep
        if ctx.forward_batch is None:
            raise RuntimeError("Wan 前向缺少请求上下文，无法识别 CFG 分支")
        negative = ctx.forward_batch.is_cfg_negative
        self.rows.append(
            {
                "step": step,
                "negative": negative,
                "expert": self.expert,
                "cache": self.cache,
                "blocks": self.blocks,
                "total": self.total,
                "methods": sorted(self.methods),
            }
        )
        if self.recorder is not None:
            self.recorder.observe(step, negative, timestep_embeddings, hidden_states)
        self.blocks = 0
        self.methods.clear()
