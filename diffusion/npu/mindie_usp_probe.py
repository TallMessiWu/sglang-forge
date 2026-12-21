"""Single-launch, paired Dense USP microbenchmark. No model or SDK reinstallation."""

import json
import os
import sys
import tempfile
import time
from functools import partial
from importlib import import_module, metadata
from pathlib import Path
from statistics import median
from types import ModuleType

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

VARIANTS = {"S": "baseline", "B": "B", "A": "A"}


def load_sdks(root):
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
    for tag, variant in VARIANTS.items():
        layers = root / variant / "mindiesd/layers"
        # All three pinned versions share these exact modules. Re-executing their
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
                raise ValueError(f"{variant} 与已安装 SDK 的 FIA 代码不一致：{module}")
            sys.modules[f"{name}.flash_attn.{module}"] = shared
        sys.modules[f"{name}.flash_attn"] = import_module("mindiesd.layers.flash_attn")
        sdk = import_module(f"{name}.usp")
        if getattr(sdk, "MXFP8_USP_REUSE_ALGORITHM", "baseline") != variant:
            raise ValueError(f"{variant} 的算法标识不符")
        if tag != "S":
            exchange = import_module(f"{name}._usp_mxfp8")
            marker = "_align_v" if tag == "B" else "_restore_v"
            if not hasattr(exchange, marker):
                raise ValueError(f"{variant} 的交换实现与指定版本不符")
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


def check_calls(calls, ops, qkv, options):
    reference: dict[str, torch.Tensor] = {}
    writer = MemoryCheck(reference, True)
    with writer.capture(ops):
        writer.check("output", global_reference(qkv, options))
    shape = list(qkv[0].shape)
    cards = dist.get_world_size()
    checks = {}
    for tag, call in calls.items():
        row = accuracy(call, ops, MemoryCheck(reference, False), shape, qkv[0].dtype)
        row["path"] = observed(row, shape, cards, VARIANTS[tag])
        row["reference_error"] = writer.error
        row["passed"] = (
            not writer.error and row["path"] == VARIANTS[tag] and exact(row, shape, cards)
        )
        checks[tag] = row
    return checks


def measure(case, calls, ops, sdks, rows):
    sync = (lambda: None) if case["mock"] else torch.npu.synchronize
    for row in rows.values():
        row.update(samples_ms={name: [] for name in ("usp", *STAGES)}, peak_bytes=None)

    for i in range(case["warmup"]):
        for tag in case["orders"][i % 6]:
            calls[tag]()
    sync()

    # Time the unmodified public calls. Keep all host-side collection and stage
    # instrumentation out of these samples, including the cross-rank barriers.
    for order in case["orders"]:
        for tag in order:
            row = rows[tag]
            dist.barrier()
            sync()
            if not case["mock"]:
                torch.npu.reset_peak_memory_stats()
            start = time.perf_counter()
            calls[tag]()
            sync()
            row["samples_ms"]["usp"].append((time.perf_counter() - start) * 1000)
            if not case["mock"]:
                row["peak_bytes"] = max(row["peak_bytes"] or 0, torch.npu.max_memory_allocated())

    for order in case["orders"][:6]:
        for tag in order:
            stages = StageTimer(case["mock"]).measure(calls[tag], ops, sdks[tag], VARIANTS[tag])
            for name, duration in stages.items():
                rows[tag]["samples_ms"][name].append(duration)


def results(ranks):
    report = {}
    slowest = {}
    for tag in VARIANTS:
        samples = [rank[tag] for rank in ranks]
        slowest[tag] = [
            max(values) for values in zip(*(r["samples_ms"]["usp"] for r in samples), strict=True)
        ]
        report[tag] = {
            "timing_ms": summarize(samples),
            "slowest_ms": slowest[tag],
            "peak_bytes": max(
                (r["peak_bytes"] for r in samples if r["peak_bytes"] is not None),
                default=None,
            ),
        }
    for tag in ("B", "A"):
        saved = [
            base - candidate for base, candidate in zip(slowest["S"], slowest[tag], strict=True)
        ]
        report[tag].update(
            saved_pct=100 * (1 - median(slowest[tag]) / median(slowest["S"])),
            paired_wins=sum(x > 0 for x in saved),
            paired_saved_ms=median(saved),
            gap_ms=min(slowest["S"]) - max(slowest[tag]),
        )
    return report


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
    lines.append("stage_medians_ms," + ",".join(STAGES))
    for tag, row in report["results"].items():
        values = [row["timing_ms"][stage]["median"] for stage in STAGES]
        lines.append(tag + "," + ",".join(f"{x:.4f}" for x in values))
    lines.append("round,order,S_ms,B_ms,A_ms")
    for i, order in enumerate(report["orders"]):
        values = [report["results"][tag]["slowest_ms"][i] for tag in VARIANTS]
        lines.append(f"{i + 1},{order}," + ",".join(f"{x:.4f}" for x in values))
    for tag, check in report["ranks"][0].items():
        sizes = [n for _, n in check["exchanges"]]
        maxima = [n for _, n in check["maxima"]]
        lines.append(
            f"{tag} rank0 a2a_bytes={sizes} max_bytes={maxima} fia_calls={check['fia_calls']}"
        )
    return "\n".join(lines) + "\n"


def execute_probe(args, case):
    if args.mock:
        install_mock()
        sys.path.insert(0, str(args.sdk_root.resolve() / "B"))
    import torch_npu

    local = int(os.environ["LOCAL_RANK"])
    device = "cpu" if args.mock else f"npu:{local}"
    if not args.mock:
        torch.npu.set_device(local)
    dist.init_process_group("gloo" if args.mock else "hccl")
    try:
        sdks = load_sdks(args.sdk_root.resolve())
        versions = {
            "torch": str(torch.__version__),
            "torch_npu": "mock" if args.mock else str(torch_npu.__version__),
            "mindiesd": "source" if args.mock else metadata.version("mindiesd"),
            "device": "cpu" if args.mock else torch.npu.get_device_name(local),
            "devices": os.getenv("ASCEND_RT_VISIBLE_DEVICES", "all"),
            "cann": os.getenv("CANN_VERSION", "unknown"),
        }
        config = (case, versions, tuple(sdk.__file__ for sdk in sdks.values()))
        if not all(item == config for item in gather(config)):
            raise ValueError("各 rank 的参数或环境不一致")
        with torch.inference_mode():
            qkv, options = inputs(case["shape"], device, torch.bfloat16, args.rotation)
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
            checks = check_calls(calls, torch_npu, qkv, options)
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
                expected_builds=BUILDS,
                ranks=ranks,
                seed=42,
                dtype="bfloat16",
                head_chunk=4,
                stage_repeat=6,
                results=results(ranks) if passed else {},
            )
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
