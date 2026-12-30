"""Single-launch, paired Dense USP microbenchmark. No model or SDK reinstallation."""

import json
import os
import sys
import tempfile
import time
from contextlib import nullcontext
from functools import partial
from importlib import import_module, metadata
from inspect import signature
from pathlib import Path
from statistics import median
from types import ModuleType
from unittest.mock import patch

import torch
import torch.distributed as dist
from mindie_usp import BUILDS, STAGES, exact, observed, summarize
from mindie_usp_run import (
    Bytes,
    StageTimer,
    accuracy,
    gather,
    global_reference,
    inputs,
    install_mock,
)
from wan22_usp_worker import MINDIESD, verify_parallel

VARIANTS = {"S": "baseline", "B": "B", "A": "A"}
B_STEPS = {"S": "baseline", "B0": "B", "B1": "B1", "B2": "B2"}
B_BUILDS = {
    "S": BUILDS["baseline"],
    "B0": BUILDS["B"],
    "B1": "bef33d0d3e5a4c7ab16a063cf9b83804e1b07bab",
    "B2": "5faa90e71aa277acebff0191849942fd820f0d0c",
    "B3": "9d8b2698d719e2f90d57a813df50e052f0a167d1",
}


def algorithm(tag):
    return "B" if tag.startswith("B") else VARIANTS[tag]


def parallel_calls(sdk, qkv, options):
    calls = {}
    for tag in ("S", "B"):
        state = sdk.ParallelState(group=dist.group.WORLD, quantized_comm=tag == "B")
        if tag == "B":
            eligible = sdk.supports_mxfp8_usp_reuse(*qkv, state=state)
            if not all(gather(eligible)):
                raise RuntimeError("部分 rank 无法直接复用 MXFP8，停止测试")
        calls[tag] = partial(
            sdk.distributed_mxfp8_attention,
            *qkv,
            state=state,
            q_rot=options["q_rot"],
            k_rot=options["k_rot"],
            scale=options["scale"],
            fia_head_chunk_size=4,
        )
    return calls


def load_sdks(root, b_steps=False, b_factorial=False):
    """Share B's native bindings and common FIA code, never reload the SDK."""
    import mindiesd
    from mindiesd.layers import usp

    installed = Path(mindiesd.__file__).resolve().parent
    if getattr(usp, "MXFP8_USP_REUSE_ALGORITHM", None) != "B":
        raise ValueError("请激活 B 构建 44aaa89，归约辅助函数来自该版本")
    for file in (
        "layers/usp.py",
        "layers/_usp_mxfp8.py",
        "parallel/quantized_attention_wire.py",
    ):
        if (installed / file).read_bytes() != (root / "B/mindiesd" / file).read_bytes():
            raise ValueError(f"已安装的 B 与源码不符：{file}")

    sdks = {}
    sources = B_STEPS if b_steps else VARIANTS
    if b_factorial:
        sources = B_STEPS | {"B3": "B3"}
    for tag, source in sources.items():
        variant = algorithm(tag)
        layers = root / source / "mindiesd/layers"
        if tag in ("B1", "B2", "B3"):
            for file in ("layers/usp.py", "parallel/quantized_attention_wire.py"):
                if (installed / file).read_bytes() != (layers.parent / file).read_bytes():
                    raise ValueError(f"{tag} 与原版 B 的公共实现不符：{file}")
        # All pinned versions share these exact modules. Re-executing their
        # package initializers could register the same native operators twice.
        name = f"_forge_usp_{tag}"
        package = ModuleType(name)
        package.__path__ = [str(layers)]
        sys.modules[name] = package
        for module in (
            "attention_forward",
            "fused_infer_attention_score",
            "quant_flash_attn",
        ):
            shared = import_module(f"mindiesd.layers.flash_attn.{module}")
            if (
                not shared.__file__
                or (layers / f"flash_attn/{module}.py").read_bytes()
                != Path(shared.__file__).read_bytes()
            ):
                raise ValueError(f"{tag} 与已安装 SDK 的 FIA 代码不一致：{module}")
            sys.modules[f"{name}.flash_attn.{module}"] = shared
        sys.modules[f"{name}.flash_attn"] = import_module("mindiesd.layers.flash_attn")
        sdk = import_module(f"{name}.usp")
        if getattr(sdk, "MXFP8_USP_REUSE_ALGORITHM", "baseline") != variant:
            raise ValueError(f"{tag} 的算法标识不符")
        if tag != "S":
            exchange = import_module(f"{name}._usp_mxfp8")
            marker = "_align_v" if variant == "B" else "_restore_v"
            if not hasattr(exchange, marker):
                raise ValueError(f"{tag} 的交换实现与指定版本不符")
            if b_steps or b_factorial:
                # Check both factors independently. B3 has M2 only.
                packed = hasattr(exchange, "_pack_mxfp8_qkv")
                chunked = "head_chunk_size" in signature(exchange.exchange_mxfp8_qkv).parameters
                if packed != (tag in ("B1", "B2")) or chunked != (tag in ("B2", "B3")):
                    raise ValueError(f"{tag} 的生命周期或分块恢复实现与指定版本不符")
        sdks[tag] = sdk
    return sdks


class MemoryCheck(Bytes):
    """Retain the global reference on the host only during the accuracy pass."""

    def check(self, field, tensor):
        if self.error:
            return
        data = tensor.contiguous().view(torch.uint8).reshape(-1).to("cpu", copy=True)
        self.checked += data.numel()
        if self.write:
            self.reference[field] = data
            return
        ref = self.reference.get(field)
        if ref is None or ref.shape != data.shape:
            self.error = {"field": field, "error": "missing or different size"}
        elif not torch.equal(data, ref):
            offset = int((data != ref).byte().argmax())
            self.error = {
                "field": field,
                "offset": offset,
                "expected": int(ref[offset]),
                "actual": int(data[offset]),
            }


def check_calls(calls, ops, qkv, options, *, parallel):
    reference: dict[str, torch.Tensor] = {}
    writer = MemoryCheck(reference, True)
    with writer.capture(ops):
        writer.check("output", global_reference(qkv, options))
    shape = list(qkv[0].shape)
    cards = dist.get_world_size()
    checks: dict[str, dict] = {}
    for tag, call in calls.items():
        variant = algorithm(tag)
        row = accuracy(
            call,
            ops,
            MemoryCheck(reference, False),
            shape,
            qkv[0].dtype,
            parallel_variant=variant if parallel else None,
        )
        row["path"] = observed(row, shape, cards, variant)
        row["reference_error"] = writer.error
        row["passed"] = not writer.error and row["path"] == variant and exact(row, shape, cards)
        if (
            parallel
            and shape[0] == 1
            and row.get("output_contiguous", True)
            and not row.get("output_send_shared")
        ):
            row.update(passed=False, protocol_error="连续单批次 FIA 输出未复用发送存储")
        if tag in ("B1", "B2", "B3") and row["exchanges"] != checks["B0"]["exchanges"]:
            row.update(passed=False, protocol_error="All-to-All 与 B0 不符")
        checks[tag] = row
    return checks


def measure(case, calls, ops, sdks, rows):
    sync = (lambda: None) if case["mock"] else torch.npu.synchronize
    track_memory = "B0" in rows and not case["mock"]
    for row in rows.values():
        row.update(
            samples_ms={name: [] for name in ("usp", *STAGES)}, peak_bytes=None, memory_bytes=[]
        )

    orders = case["orders"]
    for i in range(case["warmup"]):
        for tag in orders[i % len(orders)]:
            calls[tag]()
    sync()

    # Time the unmodified public calls. Keep all host-side collection and stage
    # instrumentation out of these samples, including the cross-rank barriers.
    for order in orders:
        for tag in order:
            row = rows[tag]
            dist.barrier()
            sync()
            if not case["mock"]:
                torch.npu.reset_peak_memory_stats()
            if track_memory:
                allocated = torch.npu.memory_allocated()
            start = time.perf_counter()
            calls[tag]()
            sync()
            row["samples_ms"]["usp"].append((time.perf_counter() - start) * 1000)
            if not case["mock"]:
                peak = torch.npu.max_memory_allocated()
                row["peak_bytes"] = max(row["peak_bytes"] or 0, peak)
                if track_memory:
                    reserved = getattr(torch.npu, "max_memory_reserved", None)
                    row["memory_bytes"].append(
                        {
                            "allocated": allocated,
                            "peak": peak,
                            "delta": peak - allocated,
                            "reserved_peak": reserved() if reserved else None,
                        }
                    )

    for i in range(case["stage_repeat"]):
        for tag in orders[i % len(orders)]:
            stages = StageTimer(case["mock"]).measure(calls[tag], ops, sdks[tag], algorithm(tag))
            for name, duration in stages.items():
                rows[tag]["samples_ms"][name].append(duration)


def paired_stats(base, candidate):
    saved = [a - b for a, b in zip(base, candidate, strict=True)]
    half = len(saved) // 2
    return {
        "saved_pct": 100 * (1 - median(candidate) / median(base)),
        "paired_wins": sum(x > 0 for x in saved),
        "paired_saved_ms": median(saved),
        "first_half_paired_saved_ms": median(saved[:half]),
        "second_half_paired_saved_ms": median(saved[half:]),
        "gap_ms": min(base) - max(candidate),
    }


def results(ranks):
    report: dict[str, dict] = {}
    for tag in ranks[0]:
        samples = [rank[tag] for rank in ranks]
        rounds = list(zip(*(r["samples_ms"]["usp"] for r in samples), strict=True))
        slowest = [max(values) for values in rounds]
        report[tag] = {
            "timing_ms": summarize(samples),
            "slowest_ms": slowest,
            "slowest_rank": [values.index(max(values)) for values in rounds],
            "peak_bytes": max(
                (r["peak_bytes"] for r in samples if r["peak_bytes"] is not None),
                default=None,
            ),
            "max_delta_bytes": max(
                (m["delta"] for r in samples for m in r["memory_bytes"]), default=None
            ),
        }
    # Compare each pair once, using the single-factor variants as bases for B2.
    order = ["S", "B0", "B1", "B3", "B2"] if "B3" in report else list(report)
    for i, tag in enumerate(order):
        row = report[tag]
        vs = {
            base: paired_stats(report[base]["slowest_ms"], row["slowest_ms"]) for base in order[:i]
        }
        row.update(vs=vs, **vs.get("S", {}))
    return report


def factorial_stats(groups):
    """Positive interaction means M2 saved more time with M1 than without it."""
    no_m1, with_m1 = [], []
    timings = (groups[tag]["slowest_ms"] for tag in ("B0", "B1", "B2", "B3"))
    for b0, b1, b2, b3 in zip(*timings, strict=True):
        no_m1.append(b0 - b3)
        with_m1.append(b1 - b2)
    # Take paired differences before the median to keep each round intact.
    return {
        "m2_without_m1_ms": median(no_m1),
        "m2_with_m1_ms": median(with_m1),
        "interaction_ms": median(a - b for a, b in zip(with_m1, no_m1, strict=True)),
    }


def summary_text(report):
    """Compact copyable timings without device IDs, paths or raw tensors."""
    lines = [
        (
            f"USP {report['evidence']} task={report['task']} cards={report['cards']} "
            f"shape={report['shape']} rotation={report['rotation']} passed={report['passed']}"
        ),
        "variant,median_ms,min_ms,max_ms,mad_ms,saved_pct,paired_wins,paired_saved_ms,gap_ms,peak_MiB",
    ]
    for tag, row in report["results"].items():
        stats = row["timing_ms"]["usp"]
        values = [stats[k] for k in ("median", "min", "max", "mad")]
        values.extend(row.get(k) for k in ("saved_pct", "paired_wins", "paired_saved_ms", "gap_ms"))
        values.append(row["peak_bytes"] / (1 << 20) if row["peak_bytes"] else None)
        lines.append(tag + "," + ",".join("NA" if x is None else str(round(x, 4)) for x in values))
    groups = report["results"]
    if report.get("entry") == "mindiesd.parallel":
        lines.insert(1, f"mindiesd.parallel {MINDIESD[:11]} S=original B=packed")
    if "B0" in groups:
        lines.append("variant,max_delta_MiB")
        for tag, row in groups.items():
            delta = row["max_delta_bytes"]
            lines.append(f"{tag}," + ("NA" if delta is None else f"{delta / (1 << 20):.4f}"))
        metrics = (
            "saved_pct",
            "paired_wins",
            "paired_saved_ms",
            "first_half_paired_saved_ms",
            "second_half_paired_saved_ms",
            "gap_ms",
        )
        lines.append("base,candidate," + ",".join(metrics))
        for tag, row in groups.items():
            for base, stats in row["vs"].items():
                lines.append(f"{base},{tag}," + ",".join(str(round(stats[k], 4)) for k in metrics))
    if "factorial" in report:
        lines.append(",".join(report["factorial"]))
        lines.append(",".join(f"{v:.4f}" for v in report["factorial"].values()))
    lines.append("stage_medians_ms," + ",".join(STAGES))
    for tag, row in report["results"].items():
        values = [row["timing_ms"][stage]["median"] for stage in STAGES]
        lines.append(tag + "," + ",".join(f"{x:.4f}" for x in values))
    lines.append("round,order," + ",".join(f"{tag}_ms" for tag in groups))
    for i, order in enumerate(report["orders"]):
        values = [row["slowest_ms"][i] for row in groups.values()]
        label = "/".join(order) if "B0" in groups else order
        lines.append(f"{i + 1},{label}," + ",".join(f"{x:.4f}" for x in values))
    if "B0" in groups:
        lines.append("slowest_rank," + ",".join(groups))
        for i in range(len(report["orders"])):
            lines.append(f"{i + 1}," + ",".join(str(r["slowest_rank"][i]) for r in groups.values()))
    for tag, check in report["ranks"][0].items():
        sizes = [n for _, n in check["exchanges"]]
        maxima = [n for _, n in check["maxima"]]
        lines.append(
            f"{tag} rank0 a2a_bytes={sizes} max_bytes={maxima} fia_calls={check['fia_calls']}"
        )
        if "output_send_shared" in check:
            ranks = report["ranks"]
            shared = sum(rank[tag]["output_send_shared"] for rank in ranks)
            lines.append(f"{tag} output_send_shared={shared}/{len(ranks)}")
    return "\n".join(lines) + "\n"


def legacy_calls(sdks, qkv, options):
    calls = {}
    for tag, sdk in sdks.items():
        if tag != "S":
            ok = sdk.supports_mxfp8_usp_reuse(*qkv, ulysses_group=dist.group.WORLD)
            if not all(gather(ok)):
                raise RuntimeError(f"{tag} 无法在所有 rank 复用 MXFP8，停止测试")
        calls[tag] = partial(
            sdk.usp_attention,
            *qkv,
            **options,
            backend="quant_fa",
            ulysses_group=dist.group.WORLD,
            fia_head_chunk_size=4,
            comm_tensors=("q", "k", "v"),
            comm_dtype="none" if tag == "S" else "mxfp8",
        )
    return calls


def execute_probe(args, case):
    if args.mock:
        install_mock()
        source = args.sdk_root if args.parallel else args.sdk_root / "B"
        sys.path.insert(0, str(source.resolve()))
    import torch_npu

    local = int(os.environ["LOCAL_RANK"])
    device = "cpu" if args.mock else f"npu:{local}"
    if not args.mock:
        torch.npu.set_device(local)
    dist.init_process_group("gloo" if args.mock else "hccl")
    try:
        if args.parallel:
            sdks = dict.fromkeys(("S", "B"), verify_parallel(args.sdk_root.resolve()))
            builds = dict.fromkeys(sdks, MINDIESD)
        else:
            sdks = load_sdks(args.sdk_root.resolve(), args.b_steps, args.b_factorial)
            builds = {tag: B_BUILDS[tag] for tag in sdks} if "B0" in sdks else BUILDS
        versions = {
            "torch": str(torch.__version__),
            "torch_npu": "mock" if args.mock else str(torch_npu.__version__),
            "mindiesd": "source" if args.mock else metadata.version("mindiesd"),
            "device": "cpu" if args.mock else torch.npu.get_device_name(local),
            "devices": os.getenv("ASCEND_RT_VISIBLE_DEVICES", "all"),
            "cann": os.getenv("CANN_VERSION", "unknown"),
        }
        config = (case, versions, builds, tuple(sdk.__file__ for sdk in sdks.values()))
        if not all(item == config for item in gather(config)):
            raise ValueError("各 rank 的参数或环境不一致")
        # The merged SDK rejects CPU tensors. Only the explicit Gloo simulation
        # substitutes the device check, leaving shape and group checks intact.
        runtime = (
            patch("mindiesd.parallel._layers.require_dense_mxfp8_runtime")
            if args.mock and args.parallel
            else nullcontext()
        )
        with torch.inference_mode(), runtime:
            qkv, options = inputs(case["shape"], device, torch.bfloat16, args.rotation)
            if args.parallel:
                calls = parallel_calls(sdks["S"], qkv, options)
            else:
                calls = legacy_calls(sdks, qkv, options)
            checks = check_calls(calls, torch_npu, qkv, options, parallel=args.parallel)
            passed = all(gather(all(r["passed"] for r in checks.values())))
            if passed:
                measure(case, calls, torch_npu, sdks, checks)
            ranks = gather(checks)
        if dist.get_rank() == 0:
            args.root.mkdir(parents=True, exist_ok=True)
            path = (
                Path(tempfile.mkdtemp(dir=args.root, prefix=f"{args.task}-{case['cards']}p-"))
                / "result.json"
            )
            report: dict = dict(
                case,
                evidence="mock" if args.mock else "npu",
                passed=passed,
                versions=versions,
                entry="mindiesd.parallel" if args.parallel else "mindiesd.layers.usp",
                expected_builds=builds,
                ranks=ranks,
                seed=42,
                dtype="bfloat16",
                head_chunk=4,
                results=results(ranks) if passed else {},
            )
            if passed and args.b_factorial:
                report["factorial"] = factorial_stats(report["results"])
            path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
            print(
                path,
                report["evidence"],
                "shape",
                case["shape"],
                "passed",
                passed,
                flush=True,
            )
            if not passed:
                for rank, checks in enumerate(ranks):
                    for tag, check in checks.items():
                        if not check["passed"]:
                            print(f"rank={rank} variant={tag}", check, flush=True)
            else:
                text = summary_text(report)
                path.with_name("summary.md").write_text(text)
                print(text, flush=True)
        if not passed:
            raise SystemExit("逐位或通信路径核验失败，未计时，检查 result.json")
    finally:
        dist.destroy_process_group()
