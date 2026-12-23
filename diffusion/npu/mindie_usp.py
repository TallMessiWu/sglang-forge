#!/usr/bin/env python3
"""Plan, execute and compare complete MindIE-SD USP runs for Wan2.2."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from statistics import median

TASKS = ("ti2v", "t2v", "i2v")
VARIANTS = ("baseline", "B", "A")
ROOT = Path("outputs_mindie_usp")
STAGES = (
    "rotation",
    "quantization",
    "reduction",
    "packing",
    "input_exchange",
    "unpacking",
    "boundary",
    "fia",
    "output_exchange",
    "other",
)


def plan():
    for cards in (2, 4, 8):
        for task in TASKS:
            stride, heads = (32, 24) if task == "ti2v" else (16, 40)
            for aligned, height, width in ((False, 704, 1280), (True, 512, 1024)):
                tokens = 21 * (height // stride) * (width // stride)
                yield {
                    "task": task,
                    "cards": cards,
                    "aligned": aligned,
                    "shape": [1, tokens // cards, heads, 128],
                }


def supplement(cards):
    yield {
        "task": "fp16",
        "aligned": False,
        "shape": [1, 137, cards * 5, 128],
        "cards": cards,
        "dtype": "float16",
        "rotation": "disabled",
    }
    yield {
        "task": "multi",
        "aligned": True,
        "shape": [2, 128, cards * 5, 128],
        "cards": cards,
        "dtype": "bfloat16",
        "rotation": "offline",
    }


def directory(root, case, variant):
    suffix = "aligned" if case["aligned"] else "standard"
    return root / variant / f"u{case['cards']}" / f"{case['task']}-{suffix}"


def first_difference(path, value, block=4 << 20):
    data = memoryview(value).cast("B")
    if not path.is_file():
        return {"error": "missing"}
    with path.open("rb") as stream:
        for start in range(0, len(data) + 1, block):
            lhs = stream.read(block)
            rhs = data[start : start + block].tobytes()
            if lhs != rhs:
                offset = next(
                    (i for i, (a, b) in enumerate(zip(lhs, rhs)) if a != b), min(len(lhs), len(rhs))
                )
                return {
                    "offset": start + offset,
                    "expected": lhs[offset] if offset < len(lhs) else None,
                    "actual": rhs[offset] if offset < len(rhs) else None,
                }
    return None


BUILDS = {
    "baseline": "161f8212b1c7ddc3f13b3c05ed605aab40d75135",
    "B": "44aaa89fa50a3259a04efddc9dcbdc1109d5f135",
    "A": "8d7677030680c5404ede82c338b4e0d80edb5ccb",
}


def observed(rank, shape, cards, algorithm, dtype="bfloat16"):
    batch, tokens, heads, width = shape
    elements = batch * tokens * heads * width
    floating = [f"torch.{dtype}", 2 * elements]
    if algorithm == "baseline":
        return (
            "baseline" if rank["exchanges"] == [floating] * 4 and not rank["maxima"] else "fallback"
        )
    cuts = sum(i * tokens % 32 != 0 for i in range(1, cards))
    maxima = [["MAX", 4 * cuts * heads * width]] if algorithm == "B" and cuts else []
    if rank["maxima"] != maxima or len(rank["exchanges"]) != 2:
        return "fallback"
    (wire, size), output = rank["exchanges"]
    if wire != "torch.uint8" or not 3 * elements < size < 6 * elements or output != floating:
        return "fallback"
    # E4M3 Q/K/V, D32 scales for Q/K, and an equal number of V scale slots per rank.
    if algorithm == "B":
        packed = 3 * elements + 2 * (elements // 32) + batch * ((tokens + 31) // 32) * heads * width
        if size != packed:
            return "fallback"
    return algorithm


def exact(rank, shape, cards):
    batch, tokens, heads, width = shape
    local_heads = heads // cards
    elements = batch * tokens * heads * width
    # Three E4M3 payloads, two Q/K scales, valid V scales and the BF16 output.
    valid = (
        5 * elements
        + 2 * (elements // 32)
        + ((batch * tokens * cards + 31) // 32) * local_heads * width
    )
    return (
        rank["first_difference"] is None
        and rank["fia_calls"] == (local_heads + 3) // 4
        and rank["checked_bytes"] == valid
    )


def summarize(ranks):
    result = {}
    for key in ("usp", *STAGES):
        columns = zip(*(rank["samples_ms"][key] for rank in ranks), strict=True)
        slowest = [max(column) for column in columns]
        center = median(slowest)
        result[key] = {
            "median": center,
            "min": min(slowest),
            "max": max(slowest),
            "mad": median(abs(t - center) for t in slowest),
        }
    return result


def validate_run(row, case, variant):
    if row["evidence"] != "npu":
        raise ValueError("仅有模拟结果")
    if row["path"] != variant:
        raise ValueError("回退或路径不符")
    if row["exact"] is not True:
        raise ValueError("逐字节检查失败")
    expected = dict(
        case,
        schema=1,
        variant=variant,
        seed=42,
        dtype=case.get("dtype", "bfloat16"),
        head_chunk=4,
        rotation=case.get("rotation", "online"),
    )
    for key, value in expected.items():
        if row[key] != value:
            raise ValueError(f"{key} 与约定不符")
    versions = row["versions"]
    revision = versions["MINDIESD_REV"]
    if (
        len(revision) < 7
        or not BUILDS[variant].startswith(revision)
        or versions["algorithm"] != variant
    ):
        raise ValueError("构建不匹配")
    if "950DT" not in versions["device"].upper().replace(" ", ""):
        raise ValueError("设备未确认为 Ascend 950DT")
    for key in ("CANN_VERSION", "torch", "torch-npu", "mindiesd"):
        if versions[key].strip().lower() in ("", "unknown", "mock"):
            raise ValueError(f"缺少 {key}")
    devices = versions["devices"].split(",")
    ranks = row["ranks"]
    cards = case["cards"]
    if (
        len(ranks) != cards
        or len(set(devices)) != cards
        or len(devices) != cards
        or not all(d.isdecimal() for d in devices)
    ):
        raise ValueError("拓扑不符")
    if row["repeat"] < 3 or row["warmup"] < 1:
        raise ValueError("重复或预热次数不足")
    for rank in ranks:
        if observed(rank, case["shape"], cards, variant, row["dtype"]) != variant or not exact(
            rank, case["shape"], cards
        ):
            raise ValueError("各卡通信或逐字节证据不符")
        if not isinstance(rank["peak_bytes"], int) or rank["peak_bytes"] <= 0:
            raise ValueError("缺少峰值显存")
        for stage in ("usp", *STAGES):
            times = rank["samples_ms"][stage]
            if len(times) != row["repeat"] or not all(math.isfinite(t) and t >= 0 for t in times):
                raise ValueError(f"{stage} 计时样本不完整")
            if stage == "usp" and min(times) <= 0:
                raise ValueError("完整 USP 耗时无效")
    if row["timing_ms"] != summarize(ranks) or row["peak_bytes"] != max(
        r["peak_bytes"] for r in ranks
    ):
        raise ValueError("计时或显存汇总与各卡原始数据不匹配")


def compare(root):
    """Rebuild the acceptance verdict from all 54 original reports, without Torch."""
    cases: list[dict] = []
    controls: list[dict] = []
    matrix = [(root, case, cases) for case in plan()]
    extra = root / "supplement"
    if extra.exists():
        matrix.extend((extra, case, controls) for n in (2, 4, 8) for case in supplement(n))
    stack = None
    devices: dict[int, str] = {}
    builds: dict[str, str] = {}
    for base, case, rows in matrix:
        runs, errors = {}, {}
        for variant in VARIANTS:
            path = directory(base, case, variant) / "result.json"
            try:
                data = json.loads(path.read_text(), parse_constant=reject_number)
                runs[variant] = {k: v for k, v in data.items() if k != "ranks"}
                validate_run(data, case, variant)
                v = data["versions"]
                config = (
                    v["CANN_VERSION"],
                    v["torch"],
                    v["torch-npu"],
                    v["device"],
                    data["repeat"],
                    data["warmup"],
                )
                if stack is None:
                    stack = config
                if builds.setdefault(variant, v["mindiesd"]) != v["mindiesd"]:
                    raise ValueError("同一候选的 MindIE-SD 版本不一致")
                if (
                    config != stack
                    or devices.setdefault(case["cards"], v["devices"]) != v["devices"]
                ):
                    raise ValueError("环境、卡序或重复次数不一致")
            except FileNotFoundError:
                errors[variant] = "缺少结果"
            except (ValueError, OSError, AttributeError, TypeError, KeyError, OverflowError) as exc:
                errors[variant] = str(exc)
        rows.append(dict(case, runs=runs, errors=errors, passed=not errors))
    return {
        "schema": 1,
        "complete": all(item["passed"] for item in cases + controls),
        "cases": cases,
        "supplements": controls,
    }


def reject_number(value):
    raise ValueError(f"非有限数值 {value}")


def probe_orders(args):
    if args.parallel:
        return ["SB", "BS"]
    if not (args.b_steps or args.b_factorial):
        return ["SBA", "BAS", "ASB", "ABS", "BSA", "SAB"]
    # Williams design: cycle labels over alternating left/right advances.
    # For odd group counts, reversed orders balance the directed adjacent pairs.
    tags = ["S", "B0", "B1", "B2", "B3"] if args.b_factorial else ["S", "B0", "B1", "B2"]
    n = len(tags)
    offsets = (0, 1, -1, 2, -2)[:n]
    cycle = [[tags[(i + j) % n] for j in offsets] for i in range(n)]
    return cycle + [row[::-1] for row in cycle] if n % 2 else cycle


def probe_plan(args):
    cards = int(os.environ.get("WORLD_SIZE", "4" if args.dry_run else "1"))
    if cards not in (2, 4, 8):
        raise ValueError("请用 torchrun 启动 2、4 或 8 个进程")
    orders = probe_orders(args)
    repeat = args.repeat if args.repeat is not None else (20 if args.b_factorial else 12)
    if args.warmup < 1 or repeat < 1 or repeat % len(orders):
        raise ValueError(f"至少预热 1 轮，--repeat 应为 {len(orders)} 的正整数倍")
    case = next(
        row
        for row in plan()
        if (row["task"], row["cards"], row["aligned"]) == (args.task, cards, args.aligned)
    )
    if args.mock:
        case["shape"][1] = 128 if args.aligned else 137
    return dict(
        case,
        rotation=args.rotation,
        warmup=args.warmup,
        mock=args.mock,
        orders=orders * (repeat // len(orders)),
        stage_repeat=10 if args.b_factorial else 6,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan")
    probe = commands.add_parser("probe", help="单次启动，交错测 parallel 双路径或历史多版本")
    mode = probe.add_mutually_exclusive_group()
    mode.add_argument(
        "--parallel", action="store_true", help="同一 parallel SDK 交错测原精度通信和 QKV 复用"
    )
    mode.add_argument(
        "--b-steps", action="store_true", help="对照 B 原版、生命周期优化和 Q/K 分块恢复"
    )
    mode.add_argument(
        "--b-factorial", action="store_true", help="增加仅做 Q/K 分块恢复的 B3，五组交错对照"
    )
    probe.add_argument("--task", choices=TASKS, default="t2v")
    probe.add_argument("--aligned", action="store_true")
    probe.add_argument("--rotation", choices=("online", "offline", "disabled"), default="online")
    probe.add_argument("--warmup", type=int, default=3)
    probe.add_argument(
        "--repeat", type=int, help="parallel、三组、四组、五组分别为 2、6、4、10 的正整数倍"
    )
    probe.add_argument(
        "--sdk-root",
        type=Path,
        help="parallel 模式指定 MindIE-SD 仓库（默认 MINDIESD_SRC），历史模式指定多版本目录（默认 SD_ROOT）",
    )
    probe.add_argument("--root", type=Path, default=Path("outputs_usp_probe"))
    probe.add_argument("--mock", action="store_true", help="缩小序列，使用 CPU/Gloo 与模拟算子")
    probe.add_argument("--dry-run", action="store_true", help="仅查看计划，默认按 4 卡展示")
    run = commands.add_parser("run")
    run.add_argument("variant", choices=VARIANTS)
    select = run.add_mutually_exclusive_group()
    select.add_argument("--supplement", action="store_true", help="仅补测 FP16 和多批次控制样例")
    select.add_argument("--task", choices=TASKS, help="只运行指定模型，默认运行三种模型")
    run.add_argument("--mock", action="store_true", help="缩小输入，使用 CPU/Gloo 和模拟算子")
    run.add_argument("--warmup", type=int, default=3)
    run.add_argument("--repeat", type=int, default=10)
    for command in (run, commands.add_parser("compare")):
        command.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps(list(plan()), indent=2))
    elif args.command == "probe":
        try:
            case = probe_plan(args)
        except ValueError as exc:
            parser.error(str(exc))
        if args.dry_run:
            print(json.dumps(case, indent=2))
            return
        env = "MINDIESD_SRC" if args.parallel else "SD_ROOT"
        if not args.sdk_root:
            if not os.getenv(env):
                parser.error(f"请提供 --sdk-root 或设置 {env}")
            args.sdk_root = Path(os.environ[env])
        from mindie_usp_probe import execute_probe

        execute_probe(args, case)
    elif args.command == "run":
        if args.warmup < 1 or args.repeat < 3:
            parser.error("至少预热 1 轮、计时 3 轮")
        from mindie_usp_run import execute

        execute(args)
    else:
        summary = compare(args.root)
        args.root.mkdir(parents=True, exist_ok=True)
        output = args.root / "summary.json"
        output.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
        for item in summary["cases"] + summary["supplements"]:
            print(
                item["task"],
                item["cards"],
                "aligned" if item["aligned"] else "standard",
                item["errors"] or "PASS",
            )
        print(output)
        if not summary["complete"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
