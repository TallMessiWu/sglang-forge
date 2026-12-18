#!/usr/bin/env python3
"""Run the Wan2.2 acceptance matrix one MindIE-SD build at a time."""

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from statistics import median

from mindie_usp import BUILDS as USP_BUILDS
from mindie_usp import compare, plan, reject_number
from wan22_usp import compare_pixels, configuration, observed_paths, scenario, timing_ms

SHAPES = {
    (case["task"], case["cards"], case["aligned"]): case["shape"] for case in plan()
}
BUILDS = {
    "legacy": "903e38891e6ea2967b0897752c2fd2538cc592d6",
    **USP_BUILDS,
}
SGLANG = "039bf9c49b7adcf9343315b990662f1e0e0988fb"


def cases(a14b_2=False):
    for task in ("ti2v", "t2v", "i2v"):
        for cards in (2, 4, 8):
            if cards == 2 and task != "ti2v" and not a14b_2:
                continue
            for aligned in (False, True):
                yield task, cards, aligned


def case_id(task, cards, aligned):
    return f"{task}-{cards}p-{'aligned' if aligned else 'standard'}"


def require_build(versions, variant):
    for key, expected in (("SGLANG_REV", SGLANG), ("MINDIESD_REV", BUILDS[variant])):
        value = versions.get(key, "")
        if len(value) < 7 or not expected.startswith(value):
            raise ValueError(f"{key} 应为 {expected} 或其至少 7 位前缀")
    if versions.get("CANN_VERSION", "").strip().lower() in ("", "unknown", "mock"):
        raise ValueError("请提供实际 CANN_VERSION")


def completed(folder):
    successes = list(folder.glob("attempt-*/completed"))
    if len(successes) > 1:
        raise ValueError(f"{folder} 有重复成功记录")
    return successes[0].parent if successes else None


def run(args):
    devices = args.devices
    if len(devices) != 8 or len(set(devices)) != 8 or any(d < 0 for d in devices):
        raise ValueError("请按顺序显式提供 8 张不同的 NPU 卡号")
    if args.repeat < 3:
        raise ValueError("每个场景至少重复 3 次")
    trials = [
        {
            "variant": args.variant,
            "task": task,
            "devices": list(map(str, devices[:cards])),
            "aligned": aligned,
            "trial": i,
        }
        for task, cards, aligned in cases(args.a14b_2)
        for i in range(1, args.repeat + 1)
    ]
    if args.dry_run:
        print(json.dumps(trials, indent=2))
        return

    require_build(os.environ, args.variant)
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    plan_path = root / "plan.json"
    settings = {
        "devices": devices,
        "repeat": args.repeat,
        "a14b_2": args.a14b_2,
        "paths": {
            task: os.environ.get(f"{task.upper()}_MODEL_PATH", "")
            for task in ("ti2v", "t2v", "i2v")
        },
    }
    if plan_path.exists():
        if json.loads(plan_path.read_text()) != settings:
            raise ValueError("卡序、重复次数或模型配置已变，须使用独立目录")
    else:
        with plan_path.open("x") as stream:
            json.dump(settings, stream, indent=2)
    for trial in trials:
        task, selected = trial["task"], trial["devices"]
        name = case_id(task, len(selected), trial["aligned"])
        folder = root / args.variant / name / str(trial["trial"])
        if completed(folder):
            continue
        folder.mkdir(parents=True, exist_ok=True)
        out = tempfile.mkdtemp(dir=folder, prefix="attempt-")
        env = dict(
            os.environ,
            WAN22_TRIAL_DIR=out,
            MODEL_PATH=settings["paths"][task],
            WEIGHTS="offline" if task == "i2v" else "online",
            ALIGNED=str(int(trial["aligned"])),
            PRECISION="mxfp8",
            COMM_DTYPE="mxfp8" if args.variant in ("A", "B") else "none",
        )
        command = [
            "bash",
            str(Path(__file__).with_name("wan22_usp.sh")),
            task,
            args.variant,
            *selected,
        ]
        print(f"{name} #{trial['trial']} -> {out}", flush=True)
        result = subprocess.run(command, env=env, check=False)
        if result.returncode or not (Path(out) / "result.json").is_file():
            raise ValueError(f"生成失败，保留本次目录 {out}，修复后重跑原命令续测")
        (Path(out) / "completed").touch()


def check_path(variant, shape, observed):
    if observed == ["unknown"]:
        raise ValueError("unknown")
    if any("exchange=dequant" in line for line in observed):
        raise ValueError("dequant")
    backend = "sglang" if variant == "legacy" else "mindiesd"
    comm = "mxfp8" if variant in ("A", "B") else "none"
    suffix = {
        "legacy": "reason=usp_unavailable",
        "baseline": "reason=none exchange=uncompressed",
        "A": "reason=none exchange=reuse algorithm=A",
        "B": "reason=none exchange=reuse algorithm=B",
    }[variant]
    geometry = "x".join(map(str, shape))
    expected = f"USP backend={backend} precision=mxfp8 comm_dtype={comm} qkv_shape={geometry} {suffix}"
    if observed != [expected]:
        if any("reason=" in line and "reason=none" not in line for line in observed):
            raise ValueError("fallback")
        raise ValueError("mismatch")


def verify(data, variant, task, devices, aligned):
    hardware = data.get("hardware", [])
    if (
        data.get("evidence") != "npu"
        or len(hardware) != len(devices)
        or any("950DT" not in name.upper().replace(" ", "") for name in hardware)
    ):
        raise ValueError("missing Ascend 950DT npu evidence")
    versions = data["versions"]
    require_build(versions, variant)
    if any(
        versions.get(key, "unknown").strip().lower() in ("", "unknown", "mock")
        for key in ("sglang", "torch", "torch-npu", "mindiesd")
    ):
        raise ValueError("缺少运行栈版本")
    if data["devices"] != ",".join(map(str, devices)) or data["task"] != task:
        raise ValueError("模型或设备与计划不一致")
    if data["variant"] != variant or data["build"] != variant:
        raise ValueError("构建与分组不一致")
    weights = "offline" if task == "i2v" else "online"
    expected = argparse.Namespace(
        task=task,
        weights=weights,
        precision="mxfp8",
        comm="mxfp8" if variant in ("A", "B") else "none",
        aligned=aligned,
        model_path=data["server"]["model_path"],
        out=Path("."),
    )
    server, sample = configuration(expected, len(devices))
    recorded = data["sample"].copy()
    if task == "i2v":
        recorded["image_path"] = Path(recorded["image_path"]).name
    if (
        not expected.model_path
        or data["weights"] != weights
        or server != data["server"]
        or sample != recorded
    ):
        raise ValueError("权重、并行参数或生成配置不匹配")
    if (
        data["metrics"].get("warmup_failed") is not False
        or timing_ms(data["metrics"]) != data["timing_ms"]
    ):
        raise ValueError("预热或计时记录不完整")


def statistics_ms(runs):
    result = {}
    for key in ("denoise", "e2e"):
        times = [r["timing_ms"][key] for r in runs]
        center = median(times)
        result[key] = {
            "median": center,
            "min": min(times),
            "max": max(times),
            "mad": median(abs(t - center) for t in times),
        }
    return result


def read_runs(root, settings, task, cards, aligned):
    name = case_id(task, cards, aligned)
    shape = SHAPES[task, cards, aligned]
    runs: dict[str, list[dict]] = {}
    excluded, timings = [], {}
    reference = None
    inputs = None
    for variant in ("baseline", "legacy", "B", "A"):
        accepted = runs[variant] = []
        for i in range(1, settings["repeat"] + 1):
            folder = root / variant / name / str(i)
            evidence: dict = {"variant": variant, "path": str(folder)}
            try:
                path = completed(folder)
                if not path:
                    raise ValueError("缺少成功记录")
                observed = sorted(
                    {
                        re.sub(r"\x1b\[[0-9;]*m", "", line).strip()
                        for line in observed_paths(path)
                    }
                )
                data = json.loads(
                    (path / "result.json").read_text(), parse_constant=reject_number
                )
                evidence.update(
                    path=str(path),
                    observed=observed,
                    timing_ms=data.get("timing_ms"),
                    versions=data.get("versions"),
                    hardware=data.get("hardware"),
                )
                check_path(variant, shape, observed)
                verify(data, variant, task, settings["devices"][:cards], aligned)
                fixed = settings["paths"][task]
                if fixed and data["server"]["model_path"] != fixed:
                    raise ValueError("模型路径与验收计划不一致")
                current = scenario(path, data)
                if inputs is not None and inputs != current:
                    raise ValueError("同一场景的环境、配置或输入图不一致")
                import numpy as np

                frames = np.load(path / "frames.npy", mmap_mode="r")
                if frames.shape != (
                    81,
                    data["sample"]["height"],
                    data["sample"]["width"],
                    3,
                ):
                    raise ValueError("RGB 帧数或尺寸不符")
                if reference is None and variant == "baseline":
                    reference = path
                    inputs = current
                if not reference:
                    raise ValueError("缺少匹配的基线")
                evidence["pixels"] = compare_pixels(reference, path)
                evidence["model_path"] = data["server"]["model_path"]
                accepted.append(evidence)
            except (
                OSError,
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
                ImportError,
                EOFError,
            ) as error:
                excluded.append({**evidence, "reason": str(error)})
        if accepted:
            timings[variant] = statistics_ms(accepted)
    exact = not excluded and all(
        r["pixels"]["MaxDiff"] == 0 for tag in ("baseline", "B", "A") for r in runs[tag]
    )
    row = {
        "case": name,
        "shape": shape,
        "runs": runs,
        "excluded": excluded,
        "timing_ms": timings,
        "exact": exact,
    }
    if not excluded:
        base = timings["baseline"]["e2e"]["median"]
        row["legacy_max_diff"] = max(r["pixels"]["MaxDiff"] for r in runs["legacy"])
        row["takeover_saving_pct"] = 100 * (
            1 - base / timings["legacy"]["e2e"]["median"]
        )
        if exact:
            row["candidate_saving_pct"] = {
                tag: 100 * (1 - timings[tag]["e2e"]["median"] / base)
                for tag in ("B", "A")
            }
    return row


def choose(rows, usp_passed):
    """Pick at most one algorithm. A stable win has disjoint observed time ranges."""
    primary = {
        case_id(task, cards, False) for task in ("t2v", "i2v") for cards in (4, 8)
    }
    if (
        not usp_passed
        or any(r["excluded"] for r in rows)
        or not primary <= {r["case"] for r in rows}
    ):
        return {"status": "pending"}
    if any(not r["exact"] for r in rows):
        return {"status": "pixel_mismatch"}
    regressions = []
    uncertain: set[str] = set()
    gains: dict[str, set[str]] = {"A": set(), "B": set()}
    for row in rows:
        name = row["case"]
        times = row["timing_ms"]
        base = times["baseline"]["e2e"]
        if base["min"] > times["legacy"]["e2e"]["max"]:
            regressions.append(name)
        if name not in primary:
            continue
        for candidate in ("A", "B"):
            if times[candidate]["e2e"]["max"] < base["min"]:
                gains[candidate].add(name)
            elif times[candidate]["e2e"]["median"] < base["median"]:
                uncertain.add(name)
    if regressions:
        return {"status": "review_default", "regressions": regressions}
    if not any(gains.values()):
        if uncertain:
            return {"status": "inconclusive", "retest": sorted(uncertain)}
        return {"status": "baseline_only", "winner": "baseline", "scope": []}

    # A candidate must cover every scenario with stable gains. For ties use B.
    winners = set()
    for row in rows:
        name = row["case"]
        if name not in primary:
            continue
        times = row["timing_ms"]
        for candidate, other in (("A", "B"), ("B", "A")):
            if name in gains[candidate] and (
                name not in gains[other]
                or times[candidate]["e2e"]["max"] < times[other]["e2e"]["min"]
            ):
                winners.add(candidate)
    if len(winners) > 1:
        return {
            "status": "conflicting_wins",
            "gains": {v: sorted(names) for v, names in gains.items()},
        }
    winner = next(iter(winners), "B")
    scope = gains[winner]
    return {
        "status": "selected" if scope == primary else "limited",
        "winner": winner,
        "scope": sorted(scope),
    }


def verify_usp(path, settings, rows):
    """Require the raw operator results, and match their shapes, stack and card order."""
    rebuilt = compare(path.parent)
    if not rebuilt["complete"] or rebuilt != json.loads(
        path.read_text(), parse_constant=reject_number
    ):
        raise ValueError("第一层原始记录不完整或与汇总不符")
    models: dict[str, str] = {}
    stack, timings = None, {}
    by_name = {row["case"]: row for row in rows}
    for case in rebuilt["cases"]:
        cards = case["cards"]
        name = case_id(case["task"], cards, case["aligned"])
        if name not in by_name:
            continue
        row = by_name[name]
        versions = case["runs"]["baseline"]["versions"]
        if row["shape"] != case["shape"] or versions["devices"] != ",".join(
            map(str, settings["devices"][:cards])
        ):
            raise ValueError(f"{name} 实测形状或卡序与第一层不符")
        timings[name] = {v: run["timing_ms"]["usp"] for v, run in case["runs"].items()}
        for variant, trials in row["runs"].items():
            for trial in trials:
                if (
                    models.setdefault(case["task"], trial["model_path"])
                    != trial["model_path"]
                ):
                    raise ValueError(f"{name} 同模型不同场景使用了不同权重目录")
                actual = trial["versions"]
                common = {
                    k: v
                    for k, v in actual.items()
                    if k not in ("mindiesd", "MINDIESD_REV")
                }
                if stack is None:
                    stack = common
                if stack != common:
                    raise ValueError(f"{name} 跨场景运行栈不一致")
                if (
                    any(
                        versions[key] != actual[key]
                        for key in ("torch", "torch-npu", "CANN_VERSION")
                    )
                    or trial["hardware"] != [versions["device"]] * cards
                ):
                    raise ValueError(f"{name} 两层运行栈或设备不符")
                if (
                    variant != "legacy"
                    and case["runs"][variant]["versions"]["mindiesd"]
                    != actual["mindiesd"]
                ):
                    raise ValueError(f"{name} 两层 MindIE-SD 版本不符")
    if set(timings) != set(by_name):
        raise ValueError("第一层未覆盖全部生成场景")
    return timings


def report(args):
    root = args.root
    settings = json.loads((root / "plan.json").read_text())
    if (
        settings["repeat"] < 3
        or len(settings["devices"]) != 8
        or len(set(settings["devices"])) != 8
    ):
        raise ValueError("验收计划的重复次数或卡数不合格")
    rows = [read_runs(root, settings, *case) for case in cases(settings["a14b_2"])]
    usp: dict = {"verified": False, "report": str(args.usp_report)}
    try:
        usp["timing_ms"] = verify_usp(args.usp_report, settings, rows)
        usp["verified"] = True
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        usp["reason"] = str(error)
    if not usp["verified"]:
        for row in rows:
            row.pop("candidate_saving_pct", None)
    decision = choose(rows, usp["verified"])
    complete = decision["status"] in ("selected", "limited", "baseline_only")
    output = {
        "complete": complete,
        "decision": decision,
        "usp": usp,
        "cases": rows,
        "plan": settings,
    }
    target = root / "summary.json"
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))
    print(json.dumps(decision, ensure_ascii=False), target)
    if not complete:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("run")
    launch.add_argument("variant", choices=BUILDS)
    launch.add_argument("--devices", nargs="+", type=int, required=True)
    launch.add_argument("--repeat", type=int, default=3)
    launch.add_argument("--dry-run", action="store_true")
    launch.add_argument("--a14b-2", action="store_true")
    check = commands.add_parser("report")
    check.add_argument(
        "--usp-report", type=Path, default=Path("outputs_mindie_usp/summary.json")
    )
    for command in (launch, check):
        command.add_argument("--root", type=Path, default=Path("outputs_usp55"))
    args = parser.parse_args()
    try:
        if args.command == "run":
            run(args)
        else:
            report(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
