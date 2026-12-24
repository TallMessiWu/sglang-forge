"""Distributed execution for mindie_usp. Keep accelerator imports out of the report reader."""

import importlib
import importlib.util
import json
import os
import sys
import time
from contextlib import ExitStack
from importlib import metadata
from unittest.mock import MagicMock, patch

import torch
import torch.distributed as dist
from mindie_usp import STAGES, directory, first_difference, plan, supplement


def install_mock():
    """Only replace device operators. Execute the installed SDK's exchange over Gloo."""

    def quantize(x, *, axis, dst_type):
        x = x.float().movedim(axis, -1)
        blocks = torch.nn.functional.pad(x, (0, -x.shape[-1] % 64)).unflatten(-1, (-1, 2, 32))
        exp = (blocks.abs().amax(-1).clamp_min(1e-30).log2().floor() - 8).clamp(-127, 127)
        payload = (
            (blocks / torch.exp2(exp[..., None])).clamp(-448, 448).flatten(-3)[..., : x.shape[-1]]
        )
        scales = (exp + 127).to(torch.uint8).movedim(-2, 0 if axis == 0 else -2)
        return payload.movedim(-1, axis).contiguous().to(dst_type), scales.contiguous()

    def dense(q, k, v, **kwargs):
        return ((q.float() + k.float() + v.float()).to(kwargs["out_dtype"]),)

    ops = MagicMock()
    ops.__spec__ = importlib.util.spec_from_loader("torch_npu", loader=None)
    ops.npu.is_available.return_value = False
    ops.npu.device_count.return_value = 0
    ops.npu.is_current_stream_capturing.return_value = False
    ops.npu_dynamic_mx_quant = quantize
    ops.npu_fused_infer_attention_score_v2 = dense
    ops.float8_e8m0fnu = torch.uint8
    sys.modules["torch_npu"] = ops
    torch.npu = ops.npu


def gather(item):
    records = [None] * dist.get_world_size()
    dist.all_gather_object(records, item)
    return records


def inputs(shape, device, dtype, mode):
    generator = torch.Generator().manual_seed(42 + dist.get_rank())
    qkv = [torch.randn(shape, generator=generator, dtype=dtype).to(device) for _ in range(3)]
    # Match SGLang AscendQuantAttention's online rotation.
    matrix = torch.randn(shape[-1], shape[-1], generator=torch.Generator().manual_seed(42))
    rotation = torch.linalg.qr(matrix)[0].to(device=device, dtype=dtype)
    if mode == "offline":
        qkv[:2] = [x @ rotation for x in qkv[:2]]
    if mode != "online":
        rotation = None
    return qkv, {
        "precision": "mxfp8",
        "layout": "BSND",
        "q_rot": rotation,
        "k_rot": rotation,
        "scale": shape[-1] ** -0.5,
    }


def global_reference(qkv, options):
    """Gather full sequences for a disjoint subset of heads. Avoid full-model replication."""
    from mindiesd import quant_attention

    world = dist.get_world_size()
    batch, tokens, heads, width = qkv[0].shape
    outputs = []
    # Each rank sees the same global token order as non-sharded FA.
    global_heads = []
    for x in qkv:
        packed = x.unflatten(2, (world, heads // world)).movedim(2, 0).contiguous()
        full = torch.empty_like(packed)
        dist.all_to_all_single(full, packed)
        global_heads.append(full.transpose(0, 1).flatten(1, 2))
    for chunk in zip(*(x.split(4, 2) for x in global_heads), strict=True):
        outputs.append(quant_attention(*(x.contiguous() for x in chunk), **options))
    result = (
        torch.cat(outputs, dim=2)
        .reshape(batch, world, tokens, heads // world, width)
        .transpose(0, 1)
        .contiguous()
    )
    local = torch.empty_like(result)
    dist.all_to_all_single(local, result)
    return local.movedim(0, 2).reshape_as(qkv[0])


class Bytes:
    """Stream only one FIA tensor at a time. Never retain live FIA inputs across chunks."""

    def __init__(self, reference, write):
        self.reference = reference
        self.write = write
        self.error = None
        self.count = self.checked = 0

    def check(self, field, tensor):
        if self.error:
            return
        name = self.reference / f"{field}.bin"
        try:
            data = tensor.contiguous().view(torch.uint8).cpu().numpy()
            self.checked += data.size
            if self.write:
                with name.open("xb") as stream:
                    data.tofile(stream)
            else:
                diff = first_difference(name, data)
                if diff:
                    self.error = {"field": field, **diff}
        except OSError as exc:
            self.error = {"field": field, "error": str(exc)}

    def capture(self, ops):
        native = ops.npu_fused_infer_attention_score_v2

        def inspect(q, k, v, **kw):
            names = ("query", "key", "value")
            if (
                kw["input_layout"] != "TND"
                or [kw[f"{n}_quant_mode"] for n in names] != [6, 6, 8]
                or any(kw[f"dequant_scale_{n}_dtype"] != ops.float8_e8m0fnu for n in names)
            ):
                self.error = self.error or {"error": "FIA contract"}
            for n, x in zip(names, (q, k, v), strict=True):
                self.check(f"{self.count}-{n}", x)
                scale = kw[f"dequant_scale_{n}"]
                if n == "value":
                    # Strip only the invalid second byte in a final unpaired scale.
                    scale = (
                        scale.view(torch.uint8)
                        .movedim(-1, 1)
                        .flatten(0, 1)[: (v.shape[0] + 31) // 32]
                    )
                self.check(f"{self.count}-{n}-scale", scale)
            self.count += 1
            return native(q, k, v, **kw)

        return patch.object(ops, "npu_fused_infer_attention_score_v2", inspect)


def accuracy(call, ops, check, shape, dtype, *, parallel_variant=None):
    exchanges, maxima = [], []
    exchange, reduce = dist.all_to_all_single, dist.all_reduce

    # Compare the merged FIA result to the actual reverse A2A send tensor.
    # Hold the result only during accuracy checking to prevent allocator reuse.
    fia_output = None
    layout = {}

    def transfer(out, x, **kw):
        if fia_output is not None:
            layout["output_contiguous"] = fia_output.is_contiguous()
            layout["output_send_shared"] = (
                x.is_contiguous() and x.data_ptr() == fia_output.data_ptr()
            )
        exchanges.append([str(x.dtype), x.numel() * x.element_size()])
        return exchange(out, x, **kw)

    def reduction(x, **kw):
        maxima.append([str(kw["op"]).split(".")[-1], x.numel() * x.element_size()])
        return reduce(x, **kw)

    with (
        ExitStack() as stack,
        check.capture(ops),
        patch.object(dist, "all_to_all_single", transfer),
        patch.object(dist, "all_reduce", reduction),
    ):
        if parallel_variant:
            entry = importlib.import_module("mindiesd.parallel.distributed_mxfp8_attention")
            name = "_run_mxfp8_fa" if parallel_variant == "baseline" else "_run_reused_mxfp8_fa"
            compute = getattr(entry, name)

            def capture_output(*args, **kwargs):
                nonlocal fia_output
                fia_output = compute(*args, **kwargs)
                return fia_output

            stack.enter_context(patch.object(entry, name, capture_output))
        result = call()
    if (
        list(result.shape) != shape
        or result.dtype != dtype
        or not torch.isfinite(result).all().item()
    ):
        check.error = check.error or {"error": "invalid output"}
    check.check("output", result)
    return {
        **layout,
        "exchanges": exchanges,
        "maxima": maxima,
        "first_difference": check.error,
        "checked_bytes": check.checked,
        "fia_calls": check.count,
    }


class StageTimer:
    """Non-overlapping stream intervals. Only the separate diagnostic pass installs hooks."""

    def __init__(self, mock):
        self.mock = mock
        self.phase = "other"
        self.events = []

    def mark(self, phase):
        if self.mock:
            stamp = time.perf_counter()
        else:
            stamp = torch.npu.Event(enable_timing=True)
            stamp.record()
        self.events.append((phase, stamp))
        self.phase = phase

    def wrap(self, stack, module, attr, phase):
        fn = getattr(module, attr)

        def timed(*args, **kwargs):
            prev = self.phase
            self.mark(phase)
            value = fn(*args, **kwargs)
            self.mark(prev)
            return value

        stack.enter_context(patch.object(module, attr, timed))

    def measure(self, call, ops, sdk, variant):
        with ExitStack() as stack:
            # Instrument only the diagnostic pass, at the bindings used by each SDK.
            self.wrap(stack, torch, "matmul", "rotation")
            self.wrap(stack, ops, "npu_dynamic_mx_quant", "quantization")
            self.wrap(stack, ops, "npu_fused_infer_attention_score_v2", "fia")
            self.wrap(stack, dist, "all_reduce", "reduction")
            parallel = sdk.__name__ == "mindiesd.parallel"
            if parallel:
                entry = importlib.import_module("mindiesd.parallel.distributed_mxfp8_attention")
                self.wrap(stack, entry.topology, "split_into_ranks", "packing")
                self.wrap(stack, entry.topology, "merge_ranks", "unpacking")
            else:
                entry = sdk
                self.wrap(stack, sdk, "_ulysses_reverse", "packing")
            if variant == "baseline":
                self.wrap(
                    stack, entry, "_forward_shard" if parallel else "_ulysses_forward", "packing"
                )
            else:
                mx = importlib.import_module(
                    "mindiesd.parallel.quantized_attention_wire"
                    if parallel
                    else f"{sdk.__package__}._usp_mxfp8"
                )
                self.wrap(stack, entry if parallel else mx, "exchange_mxfp8_qkv", "packing")
                for fn in (
                    ("_align_v", "_owned_v_scales", "_restore_v_scales")
                    if variant == "B"
                    else ("_v_sections", "_restore_v")
                ):
                    self.wrap(stack, mx, fn, "boundary")

            exchange = dist.all_to_all_single
            remaining = 3 if variant == "baseline" else 1

            def transfer(*args, **kwargs):
                nonlocal remaining
                self.mark("input_exchange" if remaining else "output_exchange")
                exchange(*args, **kwargs)
                remaining -= 1
                self.mark("unpacking")

            stack.enter_context(patch.object(dist, "all_to_all_single", transfer))
            dist.barrier()
            self.mark("other")
            call()
            self.mark("end")
        if not self.mock:
            torch.npu.synchronize()
        durations = dict.fromkeys(STAGES, 0.0)
        for (name, a), (_, b) in zip(self.events, self.events[1:]):
            durations[name] += (b - a) * 1000 if self.mock else a.elapsed_time(b)
        return durations


def performance(args, call, ops, sdk):
    sync = (lambda: None) if args.mock else torch.npu.synchronize
    for _ in range(args.warmup):
        call()
    sync()
    samples: dict[str, list[float]] = {key: [] for key in ("usp", *STAGES)}
    if not args.mock:
        torch.npu.reset_peak_memory_stats()
    for _ in range(args.repeat):
        dist.barrier()
        sync()
        start = time.perf_counter()
        call()
        sync()
        samples["usp"].append((time.perf_counter() - start) * 1000)
    peak = None if args.mock else torch.npu.max_memory_allocated()
    for _ in range(args.repeat):
        for name, duration in StageTimer(args.mock).measure(call, ops, sdk, args.variant).items():
            samples[name].append(duration)
    return {"samples_ms": samples, "peak_bytes": peak}


def run_case(args, sdk, ops, device, case, versions):
    from mindie_usp import exact, observed, summarize

    rank = dist.get_rank()
    root = args.root / "supplement" if args.supplement else args.root
    folder = directory(root, case, args.variant)
    baseline = directory(root, case, "baseline")
    dtype = case.get("dtype", "bfloat16")
    rotation = case.get("rotation", "online")
    ref = baseline / f"rank{rank}"
    shape = (
        case["shape"]
        if args.supplement or not args.mock
        else [1, 128 if case["aligned"] else 137, case["cards"] * 5, 64]
    )
    if any(gather(folder.exists())):
        raise FileExistsError(f"{folder} 已存在，请使用新的 --root")
    if args.variant != "baseline":
        if not all(gather((baseline / "result.json").is_file() and ref.is_dir())):
            raise FileNotFoundError(f"请先运行同一拓扑的 baseline，缺少 {baseline}")
        prior = json.loads((baseline / "result.json").read_text())
        if not prior["exact"] or prior["shape"] != shape or prior["path"] != "baseline":
            raise ValueError(f"基线无效或形状不同 {baseline}")
    folder.mkdir(parents=True, exist_ok=True)
    qkv, options = inputs(shape, device, getattr(torch, dtype), rotation)
    if args.variant != "baseline":
        flags = gather(sdk.supports_mxfp8_usp_reuse(*qkv, ulysses_group=dist.group.WORLD))
        if len(set(flags)) != 1:
            raise RuntimeError(f"各卡能力不一致 {flags}")
    if args.variant == "baseline":
        ref.mkdir()
        writer = Bytes(ref, True)
        with writer.capture(ops):
            writer.check("output", global_reference(qkv, options))
        errors = gather(writer.error)
        if any(errors):
            raise RuntimeError(errors)

    def call():
        return sdk.usp_attention(
            *qkv,
            **options,
            backend="quant_fa",
            ulysses_group=dist.group.WORLD,
            fia_head_chunk_size=4,
            comm_tensors=("q", "k", "v"),
            comm_dtype="none" if args.variant == "baseline" else "mxfp8",
        )

    probe = accuracy(call, ops, Bytes(ref, False), shape, qkv[0].dtype)
    records = gather(probe)
    path = (
        args.variant
        if all(
            observed(r, shape, case["cards"], args.variant, dtype) == args.variant for r in records
        )
        else "fallback"
    )
    matches = all(exact(row, shape, case["cards"]) for row in records)
    timing = peak = None
    if matches and path == args.variant:
        measurements = gather(performance(args, call, ops, sdk))
        for row, measurement in zip(records, measurements, strict=True):
            row.update(measurement)
        timing = summarize(records)
        peak = None if args.mock else max(row["peak_bytes"] for row in records)
    if rank == 0:
        data = dict(
            case,
            schema=1,
            shape=shape,
            variant=args.variant,
            versions=versions,
            evidence="mock" if args.mock else "npu",
            path=path,
            exact=matches,
            seed=42,
            dtype=dtype,
            head_chunk=4,
            rotation=rotation,
            warmup=args.warmup,
            repeat=args.repeat,
            ranks=records,
            timing_ms=timing,
            peak_bytes=peak,
        )
        with (folder / "result.json").open("x") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
        print(folder, path, "exact", matches, "USP ms", timing and timing["usp"], flush=True)
    return matches and path == args.variant


def execute(args):
    from mindie_usp import BUILDS

    if args.mock:
        install_mock()
    import torch_npu

    local_rank = int(os.environ["LOCAL_RANK"])
    if not args.mock:
        torch.npu.set_device(local_rank)
    import mindiesd.layers.usp as sdk

    device = "cpu" if args.mock else f"npu:{local_rank}"
    dist.init_process_group("gloo" if args.mock else "hccl")
    try:
        size = dist.get_world_size()
        versions = {
            "MINDIESD_REV": os.getenv("MINDIESD_REV", "mock" if args.mock else ""),
            "CANN_VERSION": os.getenv("CANN_VERSION", "mock" if args.mock else ""),
            "torch": str(torch.__version__),
            "torch-npu": "mock" if args.mock else str(torch_npu.__version__),
            "device": "cpu" if args.mock else torch.npu.get_device_name(local_rank),
            "devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES", ",".join(map(str, range(size)))),
            "algorithm": getattr(sdk, "MXFP8_USP_REUSE_ALGORITHM", "baseline"),
        }
        versions["mindiesd"] = "source" if args.mock else metadata.version("mindiesd")
        run = (
            versions,
            args.variant,
            args.task,
            args.supplement,
            args.warmup,
            args.repeat,
            args.mock,
        )
        if size not in (2, 4, 8) or not all(entry == run for entry in gather(run)):
            raise ValueError("仅支持 2/4/8 卡，所有 rank 必须使用相同环境、构建和参数")
        if versions["algorithm"] != args.variant:
            raise ValueError("加载的 MindIE-SD 算法与请求不符")
        rev = versions["MINDIESD_REV"]
        if not args.mock and (
            len(rev) < 7
            or not BUILDS[args.variant].startswith(rev)
            or versions["CANN_VERSION"].lower() in ("", "unknown")
        ):
            raise ValueError("请提供匹配的 MINDIESD_REV 和实际 CANN_VERSION")
        failed = []
        cases = supplement(size) if args.supplement else plan()
        with torch.inference_mode():
            for case in cases:
                if case["cards"] != size or args.task not in (None, case["task"]):
                    continue
                if not run_case(args, sdk, torch_npu, device, case, versions):
                    failed.append(case)
        if failed:
            raise SystemExit(f"未命中目标或逐位检查失败 {failed}")
    finally:
        dist.destroy_process_group()
