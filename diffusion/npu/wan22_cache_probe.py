"""Per-rank Wan2.2 execution evidence, collected separately from benchmarks."""

import json
import math
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path

from wan22_cache_warmup import WarmupTrace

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
    shard_rows: dict[int, list] = {}
    for rank in ranks:
        branch = rank["rank"]
        if record["cards"] == 8:
            branch = rank["rank"] // 4
            if shard_rows.setdefault(branch, rank["rows"]) != rank["rows"]:
                yield "同一 CFG 分支的 SP 分片执行记录不一致"
        branches = [False, True] if record["cards"] == 1 else [bool(branch)]
        expected = [(i, neg) for i in steps for neg in branches]
        if [(r["step"], r["negative"]) for r in rank["rows"]] != expected:
            yield "CFG 分支或步序不符"
        if rank["combined"] != steps:
            yield "缺少 CFG 合并"
        if rank.get("attention") != ["torch.bfloat16"]:
            yield "无法确认 BF16 自注意力执行"
        if rank.get("nonfinite_steps"):
            yield f"CFG 预测包含 NaN 或 Inf，步号 {rank['nonfinite_steps']}"
        last_full = {}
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
            if key not in last_full and count != total:
                yield "分支或专家首步错误复用"
            if count == total:
                last_full[key] = row["step"]
            if record["cache"] == "teacache" and row.get(
                "residual_from"
            ) != last_full.get(key):
                yield "TeaCache 残差未从当前请求同一分支的最近完整步复用"
            if record["cache"] == "teacache" and count != total:
                params = record["sample"].get("teacache_params") or rank.get("teacache")
                if not params:
                    yield "缺少实际 TeaCache 参数"
                    continue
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


def branch_ranks(ranks: list[dict]) -> list[dict]:
    """One logical forward per CFG branch, regardless of the SP shard count."""
    return [rank for rank in ranks if rank.get("sp_rank", 0) == 0]


def validate(record: dict, ranks: list[dict]) -> dict:
    """Recompute results from raw observations, including when reading a saved run."""
    reasons: set[str] = set()
    if [r["rank"] for r in ranks] != list(range(record["cards"])):
        reasons.add("缺少或重复的 CFG rank")
    if record["cards"] == 8:
        mode = "component-offload" if record["precision"] == "bf16" else "resident"
        for rank in ranks:
            # SGLang orders ranks tp-sp-pp-cfg-dp with TP=PP=DP=1.
            if (rank.get("cfg_size"), rank.get("sp_size")) != (2, 4) or (
                rank.get("cfg_rank"),
                rank.get("sp_rank"),
            ) != divmod(rank["rank"], 4):
                reasons.add("实际 SP4 × CFG2 分组与计划不符")
            if rank.get("dit_modes") != [mode, mode]:
                reasons.add("双 DiT 驻留策略与计划不符")
    peaks = [r["peak_mb"] for r in ranks]
    if any(not math.isfinite(mb) or mb <= 0 for mb in peaks):
        reasons.add("无效的峰值显存")
    result = {"ranks": ranks, "peak_mb": max(peaks, default=0)}
    if record["phase"] == "timing":
        times = [rank.get("denoise_ms", 0) for rank in ranks]
        if any(not math.isfinite(ms) or ms <= 0 for ms in times):
            reasons.add("无效或缺失的 NPU 去噪事件时长")
        result["denoise_ms"] = max(times, default=0)
    else:
        reasons.update(_forward_errors(record, ranks))
        rows = [row for rank in branch_ranks(ranks) for row in rank["rows"]]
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


def prepare(session_dir: Path, phase: str, cards: int) -> None:
    """Propagate instrumentation only to this isolated DiffGenerator's children."""
    from sglang.multimodal_gen.runtime.entrypoints import launch_server

    # SGLang uses spawn. Patching model classes in the parent would have no effect.
    launch_server.bootstrap_scheduler_process = partial(
        _start_rank, session_dir.resolve(), phase, cards
    )


def _start_rank(session_dir: Path, phase: str, cards: int, spec) -> None:
    from sglang.multimodal_gen.runtime.managers.worker_bootstrap import (
        bootstrap_scheduler_process,
    )

    probe = RankProbe(session_dir, phase, spec.rank, cards)
    experiment = json.loads((session_dir / "job.json").read_text()).get(
        "offload_experiment"
    )
    if experiment:
        from wan22_offload_hooks import ExpertExperiment

        probe.experiment = ExpertExperiment(experiment)
    probe.register()
    bootstrap_scheduler_process(spec)


class RankProbe:
    """One scheduler rank, one active request, two independent CFG branches."""

    def __init__(self, session: Path, phase: str, rank: int, cards: int):
        self.experiment = None
        self.warmup = WarmupTrace(session, rank) if cards == 8 else None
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
        self.saved: dict[bool, tuple] = {}
        self.residual_from: int | None = None
        self.nonfinite_steps: list[int] = []
        self.events = None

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
        if self.warmup:
            dit = "pipelines_core.stages.denoising.DenoisingStage."
            register(dit + "_prepare_step_state", self.warmup.step, HookType.BEFORE)
            register(dit + "_manage_dit_use_site", self.warmup.expert, HookType.BEFORE)
            strategy = "managers.memory_managers.residency.strategies.ComponentOffloadStrategy."
            for method, direction in (
                ("prepare_for_use", "H2D"),
                ("finish_use", "D2H"),
            ):
                register(
                    strategy + method,
                    partial(self.warmup.transfer, direction),
                    HookType.AROUND,
                )
        if self.experiment:
            prefix = "managers.memory_managers."
            register(
                prefix + "component_manager._build_residency_strategy",
                self.experiment.select,
                HookType.AFTER,
            )
            register(
                prefix + "residency.strategies.ComponentOffloadStrategy.finish_use",
                self.experiment.finish,
                HookType.AROUND,
            )
        if self.phase == "timing":
            register(
                "pipelines_core.stages.denoising.DenoisingStage.forward",
                self.time_stage,
                HookType.AROUND,
            )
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
        register(
            "distributed.parallelism.cfg.cfg_model_parallel_all_reduce",
            self.reduced,
            HookType.AFTER,
        )
        HookRegistry.register(
            "sglang.multimodal_gen.configs.cfg_policy.CFGPolicy.combine",
            self.serial,
            HookType.AFTER,
        )
        wan = "models.dits.wanvideo.WanTransformer3DModel."
        register(wan + "maybe_cache_states", self.store, HookType.AFTER)
        register(wan + "retrieve_cached_states", self.reuse, HookType.AFTER)

    def request(self, original, worker, req, **kwargs):
        import torch

        layout: dict = {}
        if self.warmup:
            from sglang.multimodal_gen.runtime.distributed.parallel_state import (
                get_cfg_group,
                get_sp_group,
            )

            cfg, sp = get_cfg_group(), get_sp_group()
            layout.update(
                cfg_size=cfg.world_size,
                cfg_rank=cfg.rank_in_group,
                sp_size=sp.world_size,
                sp_rank=sp.rank_in_group,
                dit_modes=[
                    worker.server_args.residency_mode(name)
                    for name in ("transformer", "transformer_2")
                ],
            )
            # The explicit four-step request is sent before begin() creates current.
            if not self.current.exists():
                with self.warmup.request(layout):
                    return original(worker, req, **kwargs)
        if req.is_warmup or not self.current.exists():
            return original(worker, req, **kwargs)
        out = Path(self.current.read_text())
        self.rows.clear()
        self.combined.clear()
        self.attention.clear()
        self.teacache = None
        self.blocks = 0
        self.methods.clear()
        self.saved.clear()
        self.nonfinite_steps.clear()
        self.events = None
        self.residual_from = None
        if self.phase == "calibration":
            from wan22_teacache import Recorder

            self.recorder = Recorder()
        if self.experiment:
            self.experiment.observed.clear()
        # GPUWorker resets the allocator peak before the pipeline call on every rank.
        output = original(worker, req, **kwargs)
        row: dict = {
            **layout,
            "rank": self.rank,
            "peak_mb": torch.get_device_module().max_memory_allocated() / (1024**2),
        }
        if self.experiment:
            row["offload"] = self.experiment.observed.copy()
        if self.events is not None:
            start, end = self.events
            end.synchronize()
            row["denoise_ms"] = start.elapsed_time(end)
        if self.phase != "timing":
            row.update(
                teacache=self.teacache,
                rows=self.rows,
                combined=self.combined,
                attention=sorted(self.attention),
                nonfinite_steps=self.nonfinite_steps,
            )
        self.saved.clear()
        if self.recorder is not None:
            row["trajectory"] = self.recorder.rows
            self.recorder = None
        path = out / f"rank-{self.rank}.json"
        pending = path.with_suffix(".pending")
        pending.write_text(json.dumps(row, allow_nan=False))
        pending.replace(path)
        return output

    def time_stage(self, original, stage, *args, **kwargs):
        # Query events only after the request to avoid synchronizing each step.
        import torch

        event = torch.get_device_module().Event
        start, end = event(enable_timing=True), event(enable_timing=True)
        start.record()
        output = original(stage, *args, **kwargs)
        end.record()
        self.events = (start, end)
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
        import torch

        # Cache-DiT temporarily replaces model.blocks inside forward. Attach to
        # the real FFN projections before that swap, and count completed blocks.
        self.total = len(current_model.blocks)
        self.step = timestep_index
        self.parallel = kwargs["server_args"].enable_cfg_parallel
        if current_model not in self.observed:
            for block in current_model.blocks:
                block.ffn.fc_out.register_forward_hook(self.ffn)
            self.observed.add(current_model)
        self.expert = (
            "transformer" if current_model is stage.transformer else "transformer_2"
        )
        self.cache = "cache_dit" if stage._cache_dit_enabled else "off"
        if batch.enable_teacache and batch.teacache_params is not None:
            if timestep_index == 0:
                self.teacache = asdict(batch.teacache_params)
            self.cache = "teacache" if self.cache == "off" else "conflict"
        value = original(
            stage,
            current_model=current_model,
            timestep_index=timestep_index,
            batch=batch,
            **kwargs,
        )
        if not torch.isfinite(value).all().item():
            self.nonfinite_steps.append(timestep_index)
        return value

    def serial(self, output, policy, predictions, *args, **kwargs):
        if not self.parallel and len(predictions) == 2:
            self.combined.append(self.step)

    def reduced(self, output, *args, **kwargs):
        if self.parallel:
            self.combined.append(self.step)

    def store(self, _output, model, hidden_states, original_hidden_states):
        import torch

        _, negative = self.branch()
        residual = (
            model.previous_residual_negative if negative else model.previous_residual
        )
        if residual is not None and torch.equal(
            residual, hidden_states.squeeze(0) - original_hidden_states
        ):
            self.saved[negative] = (self.step, residual)
            self.residual_from = self.step

    def reuse(self, output, model, hidden_states):
        import torch

        _, negative = self.branch()
        if negative in self.saved:
            step, residual = self.saved[negative]
            if model.is_cfg_negative == negative and torch.equal(
                output, hidden_states + residual
            ):
                self.residual_from = step

    def ffn(self, layer, _inputs, _output):
        method = layer.quant_method
        if type(method).__name__ == "ModelSlimLinearMethod":
            method = layer.scheme
        self.methods.add(type(method).__name__)
        self.blocks += 1

    @staticmethod
    def branch() -> tuple[int, bool]:
        from sglang.multimodal_gen.runtime.managers.forward_context import (
            get_forward_context,
        )

        ctx = get_forward_context()
        if ctx.forward_batch is None:
            raise RuntimeError("Wan 前向缺少请求上下文，无法识别 CFG 分支")
        return ctx.current_timestep, ctx.forward_batch.is_cfg_negative

    def observe(self, _model, hidden_states, timestep_embeddings, grid_size):
        step, negative = self.branch()
        self.rows.append(
            {
                "step": step,
                "negative": negative,
                "expert": self.expert,
                "cache": self.cache,
                "blocks": self.blocks,
                "total": self.total,
                "methods": sorted(self.methods),
                "residual_from": self.residual_from,
            }
        )
        if self.recorder is not None:
            self.recorder.observe(step, negative, timestep_embeddings, hidden_states)
        self.blocks = 0
        self.methods.clear()
        self.residual_from = None
