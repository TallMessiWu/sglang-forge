#!/usr/bin/env python3
"""Plan and run the optional MXFP8 USP comparison on one pair of release candidates."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

from wan22_usp import compare_pixels, timing_ms
from wan22_usp_worker import (
    HERE,
    LEGACY_BUILDS,
    MINDIESD,
    PREVIOUS_PARALLEL,
    SGLANG,
    check_route,
    qkv_shape,
    settings,
    validate_stack,
)

MAIN = "704x1280-81f"
ALIGNED = "512x1024-81f"


def matrix(recheck, cases, skip_a14b_2):
    """Each group is a fresh process. Only sample geometry varies inside a group."""
    groups: list[dict] = []
    if recheck and not cases:
        raise ValueError("p3 需要 --cases，使用新的结果目录")
    shapes = ["704x1280-29f", "704x1280-61f", MAIN, ALIGNED]
    for task in ("ti2v", "t2v", "i2v"):
        for cards in (2, 4, 8) if task == "ti2v" else (4, 8, 2):
            if skip_a14b_2 and task != "ti2v" and cards == 2:
                continue
            names = [f"{task}-{cards}p-{s}" for s in (shapes if task == "ti2v" else shapes[2:])]
            selected = [c for c in names if not cases or c in cases]
            if not selected:
                continue
            phase = "p3" if recheck else ("p0" if task == "ti2v" else "p1")
            variants = ["C1", "C2", "C2", "C1"] if recheck else ["C1", "C2"]
            for block, variant in enumerate(variants, 1):
                groups.append(
                    {
                        "phase": phase,
                        "task": task,
                        "cards": cards,
                        "variant": variant,
                        "block": block,
                        "cases": selected,
                        "repeat": 2 if recheck else 1,
                    }
                )
            if not recheck and task == "ti2v" and names[2] in selected:
                for block, variant in enumerate(("Ref", "C0"), 1):
                    groups.append(
                        {
                            "phase": "p2",
                            "task": task,
                            "cards": cards,
                            "variant": variant,
                            "block": block,
                            "cases": [names[2]],
                            "repeat": 1,
                        }
                    )
    unknown = set(cases) - {name for g in groups for name in g["cases"]}
    if unknown:
        raise ValueError(f"场景无效或已排除：{sorted(unknown)}")
    return sorted(groups, key=lambda g: (g["phase"], g["phase"] == "p1" and g["cards"] == 2))


def plan(groups):
    return {
        "loads": len(groups),
        "generations": sum(g["repeat"] * len(g["cases"]) for g in groups),
        "groups": groups,
    }


def group_id(group):
    return f"{group['phase']}-{group['task']}-{group['cards']}p-{group['block']}-{group['variant']}"


def stored(root, group, name, trial):
    batch = root / "runs" / group_id(group)
    matches = list(batch.glob(f"attempt-*/{name}/{trial}/completed"))
    if len(matches) > 1:
        raise ValueError(f"{batch} 重复完成 {name}/{trial}")
    if matches:
        return matches[0].parent
    return None


def check_settings(root, groups, devices):
    if (
        len(devices) != len(set(devices))
        or min(devices) < 0
        or max(g["cards"] for g in groups) > len(devices)
    ):
        raise ValueError("请指定足够且不重复的 NPU 编号")
    cann = os.environ.get("CANN_VERSION", "").strip()
    if not cann or cann.lower() in ("unknown", "mock"):
        raise ValueError("缺少真实 CANN_VERSION")
    paths = {}
    for task, suffix in (("ti2v", "TI2V-5B"), ("t2v", "T2V-A14B"), ("i2v", "I2V-A14B")):
        default = f"/mnt/share/weight/Wan2.2-{suffix}-Diffusers"
        if task == "i2v":
            default += "-MXFP8-G2"
        paths[task] = str(Path(os.environ.get(task.upper() + "_MODEL_PATH", default)).resolve())
    for env in ("SGLANG_SRC", "MINDIESD_SRC"):
        if not os.getenv(env):
            raise ValueError(f"请指定 {env} 源码仓库")
    cfg = dict(
        schema=1,
        devices=devices,
        paths=paths,
        cann=cann,
        sglang=SGLANG,
        mindiesd=MINDIESD,
        cases=sorted({n for g in groups for n in g["cases"]}),
        recheck=groups[0]["phase"] == "p3",
        **plan(groups),
    )
    path = root / "plan.json"
    if path.exists():
        if json.loads(path.read_text()) != cfg:
            raise ValueError("场景、设备、模型或软件版本与已有计划不一致，请用新目录")
    else:
        if (root / "runs").exists():
            raise ValueError("已有结果但缺少原计划")
        write_json(path, cfg)
    return cfg


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    temp.replace(path)


def launch(root, cfg, group):
    pending: dict[str, list[int]] = {}
    for name in group["cases"]:
        for trial in range(1, group["repeat"] + 1):
            path = stored(root, group, name, trial)
            if path is None:
                pending.setdefault(name, []).append(trial)
            else:
                inspect_result(path, cfg, group, name, trial)
    if not pending:
        return
    model = cfg["paths"][group["task"]]
    batch = root / "runs" / group_id(group)
    batch.mkdir(parents=True, exist_ok=True)
    session = Path(tempfile.mkdtemp(dir=batch, prefix="attempt-"))
    write_json(session / "job.json", {"group": group, "pending": pending, "model": model})
    cache = root / "cache"
    for folder in (session / "tmp", session / "logs", session / "ascend", cache / "ascend"):
        folder.mkdir(exist_ok=True, parents=True)
    env = dict(
        os.environ,
        MODEL_PATH=model,
        CANN_VERSION=cfg["cann"],
        TORCH_HOME=str(cache / "torch"),
        TRITON_CACHE_DIR=str(cache / "triton"),
        ASCEND_CACHE_PATH=str(cache / "ascend"),
        MINDIE_LOG_PATH=str(session / "logs"),
        SGLANG_REV=SGLANG,
        MINDIESD_REV=MINDIESD,
        XDG_CACHE_HOME=str(cache),
        SGLANG_DIFFUSION_CACHE_ROOT=str(cache / "sgl_diffusion"),
        ASCEND_WORK_PATH=str(session / "ascend"),
        TMPDIR=str(session / "tmp"),
        PYTHONUNBUFFERED="1",
        SGLANG_CACHE_DIT_ENABLED="0",
        SGLANG_DIFFUSION_ENABLE_MXFP8_ATTENTION="0",
        SGLANG_DIFFUSION_STAGE_LOGGING="1",
        SGLANG_DIFFUSION_SYNC_STAGE_PROFILING="0",
    )
    # The existing device resolver never cleans, polls, or substitutes cards.
    common = HERE.parents[1] / "llm/npu/common/npu-launch.sh"
    command = [
        "bash",
        "-c",
        """set -euo pipefail
source "$1"
if [[ "$2" == i2v ]]; then npu_check_offline_model_path; else npu_check_online_model_path; fi
shift 2
npu_resolve_devices 1 "${@:4}"
exec "$1" "$2" "$3"
""",
        "wan22-batch",
        str(common),
        group["task"],
        sys.executable,
        str(HERE / "wan22_usp_worker.py"),
        str(session),
        *map(str, cfg["devices"][: group["cards"]]),
    ]
    print(group_id(group), pending, session, flush=True)
    with (session / "run.log").open("x") as log:
        rc = subprocess.run(
            command, check=False, env=env, stdout=log, stderr=subprocess.STDOUT
        ).returncode
    if rc or any(not stored(root, group, n, t) for n, ts in pending.items() for t in ts):
        raise ValueError(f"运行中断，保留 {session}/run.log，同命令可续跑")


def run(args, groups, selected):
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = check_settings(root, groups, args.devices)
        for group in selected:
            launch(root, cfg, group)
        report(root, args.phase if args.phase != "p3" else None)


def inspect_result(path, cfg, group, name, trial):
    import numpy as np

    session = path.parents[1]
    rec = json.loads((path / "result.json").read_text())
    server, sample = settings(group, name, cfg["paths"][group["task"]], path.parent)
    shape = qkv_shape(group["task"], group["cards"], sample)
    if (
        rec["evidence"] != "npu"
        or rec["group"] != group
        or rec["case"] != name
        or rec["trial"] != trial
        or rec["server"] != server
        or rec["sample"] != sample
        or rec["shape"] != shape
        or rec["devices"] != ",".join(map(str, cfg["devices"][: group["cards"]]))
    ):
        raise ValueError("场景、输入、模型或设备与计划不符")
    # A later shape can fail in the same process. Only replay diagnostics
    # available at the time this sample completed.
    with (session / "run.log").open("rb") as fh:
        log = fh.read(rec["log_bytes"])
    builds = (cfg["sglang"], cfg["mindiesd"])
    if len(log) != rec["log_bytes"] or rec["route"] != check_route(
        group["variant"], shape, log.decode(errors="replace"), legacy=builds == LEGACY_BUILDS
    ):
        raise ValueError("执行路径不符或日志不完整")
    stack = validate_stack(rec["versions"], group["cards"], cfg["cann"], builds)
    if set(rec["warmup"]) != {"denoise", "e2e"}:
        raise ValueError("缺少预热计时")
    for duration in rec["warmup"].values():
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("预热记录无效")
    metrics = rec["metrics"]
    if (
        timing_ms(metrics) != rec["timing_ms"]
        or metrics["warmup_failed"] is not False
        or len(metrics["steps"]) != sample["num_inference_steps"]
        or not all(math.isfinite(t) and t >= 0 for t in metrics["steps"])
    ):
        raise ValueError("计时记录无效")
    frames = np.load(path / "frames.npy", mmap_mode="r", allow_pickle=False)
    if frames.dtype != np.uint8 or frames.shape != (
        sample["num_frames"],
        sample["height"],
        sample["width"],
        3,
    ):
        raise ValueError("RGB 内容无效")
    return rec, stack


def times(rows, key):
    return [row["timing_ms"][key] for row in rows]


def stats(values):
    mid = median(values)
    return {
        "median": mid,
        "min": min(values),
        "max": max(values),
        "mad": median(abs(t - mid) for t in values),
    }


def comparison(base, candidate, before, after, recheck):
    pairs = []
    targets = after
    if recheck:
        # ABBA compares adjacent loads at the same repeat index, in C1 order.
        adjacent = {1: 2, 4: 3}
        by_trial = {(r["block"], r["trial"]): r for r in after}
        targets = [by_trial[adjacent[r["block"]], r["trial"]] for r in before]
    strict = (base, candidate) == ("C1", "C2")
    # Compare every strict trial to a single image sequence. Pairwise-only
    # checks would miss a change shared by both members of a later pair.
    reference = before[0]["path"]
    for sample in before[1:] + after if strict else after:
        pairs.append(
            dict(
                block=sample["block"],
                trial=sample["trial"],
                **compare_pixels(reference, sample["path"]),
            )
        )
    largest = max(p["MaxDiff"] for p in pairs)
    result = {"MaxDiff": largest, "pixels": pairs}
    for key in ("e2e", "denoise"):
        a, b = times(before, key), times(targets, key)
        savings = [x - y for x, y in zip(a, b, strict=True)]
        result[key] = {
            "saved_pct": 100 * (median(a) - median(b)) / median(a),
            "gap_ms": min(a) - max(b),
            "wins": sum(v > 0 for v in savings),
            "paired_ms": savings,
        }
    if strict and largest:
        result["status"] = "pixel_mismatch"
    elif not strict:
        result["status"] = "control"
    elif not recheck:
        result["status"] = "screen"
    elif result["e2e"]["gap_ms"] > 0:
        result["status"] = "faster"
    elif max(times(before, "e2e")) < min(times(after, "e2e")):
        result["status"] = "slower"
    else:
        result["status"] = "overlap"
    return result


def summarize(root, groups, cfg):
    cases: dict[str, dict] = {}
    stack = None
    loads = set()
    count = 0
    for group in groups:
        for name in group["cases"]:
            row = cases.setdefault(
                name, {"case": name, "runs": {}, "errors": [], "comparisons": {}}
            )
            for trial in range(1, group["repeat"] + 1):
                ident = f"{group_id(group)}/{trial}"
                try:
                    path = stored(root, group, name, trial)
                    if path is None:
                        raise ValueError("missing")
                    rec, versions = inspect_result(path, cfg, group, name, trial)
                    if stack is None:
                        stack = versions
                    if versions != stack:
                        raise ValueError("不同运行的软件栈不一致")
                    if group["task"] == "i2v":
                        image = (path.parent / "input.png").read_bytes()
                        if row.setdefault("image", image) != image:
                            raise ValueError("输入图不一致")
                    metrics = rec["metrics"]
                    memory = metrics.get("memory_snapshots", {}).get("after_forward", {})
                    runs = row["runs"].setdefault(group["variant"], [])
                    runs.append(
                        {
                            "block": group["block"],
                            "trial": trial,
                            "path": path,
                            "timing_ms": rec["timing_ms"],
                            "steps": metrics["steps"],
                            "route": rec["route"],
                            "peak_allocated_mb": memory.get("peak_allocated_mb"),
                        }
                    )
                    count += 1
                    loads.add(path.parents[1])
                except (OSError, ValueError, KeyError, TypeError, EOFError) as exc:
                    row["errors"].append(f"{ident}: {exc}")
    for row in cases.values():
        row.pop("image", None)
        runs = row["runs"]
        row["stats"] = {
            tag: {k: stats(times(values, k)) for k in ("denoise", "e2e")}
            for tag, values in runs.items()
        }
        if not row["errors"]:
            try:
                for base, candidate in (("C1", "C2"), ("Ref", "C0"), ("C0", "C1"), ("Ref", "C2")):
                    if base not in runs or candidate not in runs:
                        continue
                    comp = comparison(
                        base, candidate, runs[base], runs[candidate], groups[0]["phase"] == "p3"
                    )
                    row["comparisons"][f"{base}-{candidate}"] = comp
                    if comp["status"] == "pixel_mismatch":
                        row["errors"].append("C2 与 C1 的 RGB 不一致")
            except (OSError, ValueError, KeyError, TypeError, EOFError) as exc:
                row["errors"].append(str(exc))
        for values in runs.values():
            for sample in values:
                sample["path"] = str(sample["path"].relative_to(root))
    return {
        "complete": bool(cases) and all(not r["errors"] for r in cases.values()),
        "versions": stack,
        "loads": len(loads),
        "generations": count,
        "cases": list(cases.values()),
    }


def report(root, phase=None):
    cfg = json.loads((root / "plan.json").read_text())
    groups = matrix(cfg["recheck"], cfg["cases"], False)
    if cfg["schema"] != 1 or any(cfg[key] != value for key, value in plan(groups).items()):
        raise ValueError("计划不完整或版本不兼容")
    if phase and phase != "screen":
        groups = [g for g in groups if g["phase"] == phase]
    if not groups or (cfg["sglang"], cfg["mindiesd"]) not in (
        (SGLANG, MINDIESD),
        *PREVIOUS_PARALLEL,
        LEGACY_BUILDS,
    ):
        raise ValueError("没有匹配的计划或版本不符")
    data = summarize(root, groups, cfg)
    stem = f"summary-{phase}" if phase and phase != "screen" else "summary"
    write_json(root / (stem + ".json"), data)
    lines = [
        f"sglang={cfg['sglang'][:11]} mindiesd={cfg['mindiesd'][:11]}",
        f"complete={data['complete']} loads={data['loads']} generations={data['generations']} expected={plan(groups)['generations']}",
        "case,base,candidate,n,base_e2e_ms,candidate_e2e_ms,e2e_saved_pct,base_denoise_ms,candidate_denoise_ms,denoise_saved_pct,e2e_wins,gap_ms,MaxDiff,min_PSNR,min_SSIM,status",
    ]
    ranked = []
    for row in data["cases"]:
        if row["errors"]:
            lines.append(f"{row['case']},invalid_or_missing")
            continue
        for key, comp in row["comparisons"].items():
            a, b = key.split("-")
            values = [row["case"], a, b, len(row["runs"][a])]
            for k in ("e2e", "denoise"):
                values.extend(
                    [
                        row["stats"][a][k]["median"],
                        row["stats"][b][k]["median"],
                        comp[k]["saved_pct"],
                    ]
                )
            values.extend(
                [
                    comp["e2e"]["wins"],
                    comp["e2e"]["gap_ms"],
                    comp["MaxDiff"],
                    min(float(p["PSNR"]) for p in comp["pixels"]),
                    min(p["SSIM"] for p in comp["pixels"]),
                    comp["status"],
                ]
            )
            lines.append(
                ",".join(str(round(x, 4)) if isinstance(x, float) else str(x) for x in values)
            )
            if comp["status"] == "screen":
                ranked.append((comp["e2e"]["saved_pct"], row["case"]))
    if ranked and data["complete"]:
        lines.append("p3_candidates=" + " ".join(dict.fromkeys([max(ranked)[1], min(ranked)[1]])))
    lines.append(
        "case,variant,block,trial,e2e_ms,denoise_ms,step1_ms,step8_ms,rank0_peak_allocated_MiB"
    )
    for row in data["cases"]:
        for tag, samples in row["runs"].items():
            for entry in samples:
                timing = entry["timing_ms"]
                detail = [
                    row["case"],
                    tag,
                    entry["block"],
                    entry["trial"],
                    timing["e2e"],
                    timing["denoise"],
                    entry["steps"][0],
                    entry["steps"][7],
                    entry["peak_allocated_mb"],
                ]
                lines.append(
                    ",".join(
                        str(round(x, 4)) if isinstance(x, float) else "NA" if x is None else str(x)
                        for x in detail
                    )
                )
    text = "\n".join(lines) + "\n"
    (root / (stem + ".md")).write_text(text)
    print(text, end="")
    if not data["complete"]:
        bad = next(row for row in data["cases"] if row["errors"])
        raise ValueError(f"{bad['case']} {bad['errors'][0]}，见 {stem}.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run"):
        sub = commands.add_parser(name)
        sub.add_argument("--phase", choices=("screen", "p0", "p1", "p2", "p3"), default="screen")
        sub.add_argument(
            "--cases", nargs="+", default=[], help="固定场景子集，p3 必填，如 ti2v-2p-704x1280-81f"
        )
        sub.add_argument(
            "--skip-a14b-2", action="store_true", help="排除两种 A14B 双卡场景，续测时保持一致"
        )
        if name == "run":
            sub.add_argument("--root", type=Path, required=True)
            sub.add_argument("--devices", type=int, nargs="+", required=True)
    read = commands.add_parser("report")
    read.add_argument("--root", type=Path, required=True)
    read.add_argument("--phase", choices=("p0", "p1", "p2", "p3"))
    args = parser.parse_args()
    try:
        if args.command == "report":
            with (args.root / "lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                report(args.root.resolve(), args.phase)
            return
        groups = matrix(args.phase == "p3", args.cases, args.skip_a14b_2)
        selected = [g for g in groups if args.phase == "screen" or g["phase"] == args.phase]
        if not selected:
            raise ValueError("此阶段无匹配场景")
        if args.command == "plan":
            print(json.dumps(plan(selected), indent=2))
        else:
            run(args, groups, selected)
    except (ValueError, OSError, KeyError, TypeError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
