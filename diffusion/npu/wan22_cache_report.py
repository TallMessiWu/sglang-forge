#!/usr/bin/env python3
"""Report Wan2.2 NPU cache decisions, RGB quality and repeated request timings."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

from wan22_cache_env import validate_stack
from wan22_cache_image import verify_input
from wan22_cache_probe import branch_ranks, validate
from wan22_usp import compare_pixels, timing_ms

READ_ERRORS = (OSError, KeyError, ValueError, TypeError, EOFError)
A14B_SOURCES = {"t2v": "online", "i2v": "offline"}


def session_dir(root: Path, group: dict) -> Path:
    return (
        root / "{task}-{precision}-{source}-{cards}p".format(**group) / group["phase"]
    )


def request_dir(session: Path, request: dict) -> Path:
    return session / "{trial}-{cache}".format(**request)


def weight_args(precision: str, source: str) -> dict[str, str]:
    """Only request runtime quantization on original high-precision weights."""
    methods = {"mxfp4": "mxfp4_npu", "mxfp8": "mxfp8"}
    if (precision, source) == ("bf16", "bf16"):
        return {}
    if precision not in methods or source not in ("online", "offline"):
        raise ValueError(f"无效的精度与权重来源组合 {precision}/{source}")
    # Let ModelSlim discover the serialized scheme from the checkpoint.
    return {"quantization": methods[precision]} if source == "online" else {}


def quality(reference: Path, candidate: Path) -> dict:
    """Compare unencoded RGB, including frame-to-frame change in pixel units."""
    import numpy as np

    result = compare_pixels(reference, candidate)
    original = np.load(reference / "frames.npy", mmap_mode="r")
    actual = np.load(candidate / "frames.npy", mmap_mode="r")
    if len(original) < 2:
        raise ValueError("时序对照至少需要两帧")
    # Keep only one previous signed residual. Its first difference is the
    # difference between the two videos' temporal gradients.
    previous = None
    frozen, flat, errors, motion = [], [], [], []
    for i, (a, b) in enumerate(zip(original, actual, strict=True)):
        error = b.astype(np.int16) - a
        errors.append(float(np.abs(error).mean()))
        if b.min() == b.max() and a.min() != a.max():
            flat.append(i)
        if previous is not None:
            motion.append(float(np.abs(error - previous).mean()))
            if np.array_equal(b, actual[i - 1]) and not np.array_equal(
                a, original[i - 1]
            ):
                frozen.append(i)
        previous = error
    return dict(
        result,
        temporal_mae=sum(motion) / len(motion),
        worst_frame_mae=max(errors),
        worst_frame=errors.index(max(errors)),
        frozen_at=frozen,
        flat_at=flat,
    )


def _stats(values: list[float]) -> dict:
    return {"min": min(values), "median": median(values), "max": max(values)}


def _performance(before: dict, after: dict) -> dict:
    # A single fast run or overlapping intervals do not establish stable gains.
    status = "overlap"
    if before["min"] > after["max"]:
        status = "faster"
    elif before["max"] < after["min"]:
        status = "slower"
    return {
        "status": status,
        "saved_pct": 100 * (1 - after["median"] / before["median"]),
    }


def _inspect(
    path: Path, group: dict, request: dict, case: dict, errors: list[str]
) -> tuple[dict, dict]:
    import numpy as np

    record = json.loads((path / "result.json").read_text())
    keys = ("task", "precision", "source", "cards", "phase", "devices", "server")
    if any(record[k] != group[k] for k in keys) or any(
        record[k] != v for k, v in request.items()
    ):
        raise ValueError(f"{path} 实际运行或权重配置与计划不符")
    mode = request["cache"]
    sample = record["sample"].copy()
    if sample.pop("enable_cache_dit") != (mode == "cache_dit") or sample.pop(
        "enable_teacache"
    ) != (mode == "teacache"):
        raise ValueError(f"{path} 缓存开关不符")
    if mode == "cache_dit" and sample.pop("cache_dit_params") != {
        "residual_diff_threshold": group["rdt"]
    }:
        raise ValueError(f"{path} 残差阈值不符")
    if mode == "teacache":
        params = sample.pop("teacache_params")
        if case.setdefault("teacache_params", params) != params:
            raise ValueError(f"{path} TeaCache 参数不一致")
    if sample != group["sample"]:
        raise ValueError(f"{path} 输入与计划不符")
    stack = record["versions"]
    validate_stack(stack, group["cards"], cache_dit=mode == "cache_dit")
    for field in ("versions", "devices", "server", "sample"):
        value = record[field] if field != "sample" else sample
        if value != case.setdefault(field, value):
            raise ValueError(f"{path} 两轮运行的 {field} 不同")
    evidence = validate(record, record["evidence"]["ranks"])
    if not evidence["valid"] or record["evidence"]["valid"] is not True:
        reasons = evidence["reasons"] or record["evidence"]["reasons"]
        errors.append(f"{group['phase']}/{path.name} {reasons}")
    frames = np.load(path / "frames.npy", mmap_mode="r")
    expected = (sample["num_frames"], sample["height"], sample["width"], 3)
    if frames.shape != expected or frames.dtype != np.uint8:
        raise ValueError(f"{path} RGB 尺寸或类型不符")
    flat = [i for i, frame in enumerate(frames) if frame.min() == frame.max()]
    if flat:
        errors.append(f"{group['phase']}/{path.name} 单色异常帧 {flat}，需复查")
    return record, evidence


def _probe_details(evidence: dict) -> dict:
    experts: dict[str, dict] = {}
    attention = set()
    for rank in branch_ranks(evidence["ranks"]):
        attention.update(rank.get("attention", []))
        for row in rank["rows"]:
            expert = experts.setdefault(
                row["expert"], {"methods": set(), "positive": [], "negative": []}
            )
            expert["methods"].update(row["methods"])
            if row["blocks"] < row["total"]:
                branch = "negative" if row["negative"] else "positive"
                expert[branch].append(row["step"])
    for expert in experts.values():
        expert["methods"] = sorted(expert["methods"])
    return {
        "hits": evidence["hits"],
        "forwards": evidence["forwards"],
        "hit_rate": evidence["hits"] / evidence["forwards"]
        if evidence["forwards"]
        else None,
        "experts": experts,
        "attention_dtypes": sorted(attention),
    }


def _timing(path: Path, record: dict, evidence: dict) -> dict:
    warmup = record["warmup"]
    if any(not math.isfinite(warmup[k]) or warmup[k] <= 0 for k in ("e2e", "denoise")):
        raise ValueError(f"{path} 预热无效")
    metrics = record["metrics"]
    if (
        timing_ms(metrics) != record["timing_ms"]
        or metrics["warmup_failed"] is not False
    ):
        raise ValueError(f"{path} 正式计时不符")
    steps = metrics["steps"]
    if len(steps) != record["sample"]["num_inference_steps"] or any(
        not math.isfinite(t) or t < 0 for t in steps
    ):
        raise ValueError(f"{path} 去噪步计时不完整")
    return {
        "e2e": record["timing_ms"]["e2e"],
        "denoise": evidence["denoise_ms"],
        "peak_mb": evidence["peak_mb"],
    }


def _identical(first: Path, second: Path) -> bool:
    import numpy as np

    a, b = (np.load(p / "frames.npy", mmap_mode="r") for p in (first, second))
    return all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def _read_case(root: Path, phases: dict, case: dict) -> dict[str, Path]:
    """Read probe and timing sessions separately, recording probe RGB paths."""
    if case["task"] == "i2v":
        verify_input(root)
        if any(
            Path(g["sample"]["image_path"]).name != "input.png" for g in phases.values()
        ):
            raise ValueError("I2V 必须使用本次运行保存的 input.png")
    probes: dict[str, Path] = {}
    times: dict[str, list[dict]] = {}
    for phase in ("probe", "timing"):
        group = phases[phase]
        session = session_dir(root, group)
        if not (session / "run.log").stat().st_size:
            raise ValueError(f"{session} 缺少运行日志")
        if phase == "probe":
            sequence = [r["cache"] for r in group["requests"]]
            if sequence not in (
                ["off", "cache_dit", "off"],
                ["off", "teacache", "off"],
                ["off", "cache_dit", "off", "teacache", "off"],
            ):
                raise ValueError(f"{session} 缓存切换与重置探针不完整")
        counts: Counter[str] = Counter()
        for request in group["requests"]:
            mode = request["cache"]
            counts[mode] += 1
            if counts[mode] != request["trial"]:
                raise ValueError(f"{session} {mode} 试验编号重复或缺失")
            path = request_dir(session, request)
            result = case["modes"].setdefault(mode, {"errors": []})
            errors = result["errors"]
            try:
                record, evidence = _inspect(path, group, request, case, errors)
                if phase == "timing":
                    if not _identical(probes[mode], path):
                        errors.append(f"{path.name} 与同配置探针输出不同，需复查")
                    times.setdefault(mode, []).append(_timing(path, record, evidence))
                elif mode in probes:
                    if not _identical(probes[mode], path):
                        errors.append(f"{path.name} 输出变化，无法确认缓存重置")
                else:
                    probes[mode] = path
                    result.update(_probe_details(evidence))
                    if mode == "cache_dit":
                        result["threshold"] = group["rdt"]
                    if mode == "teacache":
                        result["threshold"] = case["teacache_params"]["teacache_thresh"]
            except READ_ERRORS as exc:
                errors.append(f"{phase}/{path.name} {exc}")
    for mode, result in case["modes"].items():
        measurements = times.get(mode, [])
        if len(measurements) < 2 or len(measurements) != len(times.get("off", [])):
            result["errors"].append(f"{mode} 重复计时次数不足或不一致")
        if result["errors"]:
            case["errors"].extend(result["errors"])
            continue
        result["timing"] = {
            name: _stats([run[name] for run in measurements])
            for name in ("denoise", "e2e", "peak_mb")
        }
        result["repeats"] = len(measurements)
    return probes


def _compare_cache(case: dict, probes: dict) -> None:
    """Preserve same-precision results even when another model load failed."""
    baseline = case["modes"]["off"]["timing"]
    for mode, metrics in case["modes"].items():
        if mode == "off" or metrics["errors"]:
            continue
        metrics["vs_off"] = quality(probes["off"], probes[mode])
        for name in ("e2e", "denoise"):
            metrics[name] = _performance(baseline[name], metrics["timing"][name])


def _compare_bf16(
    case: dict, probes: dict, bf16: dict, refs: dict, *, separate: bool
) -> None:
    sample = case["sample"].copy()
    if separate and case["task"] == "i2v":
        # _read_case has verified both bundled input.png files pixel by pixel.
        sample["image_path"] = bf16["sample"]["image_path"]
    if sample != bf16["sample"] or any(
        case[k] != bf16[k] for k in ("devices", "versions")
    ):
        raise ValueError("BF16 参考无效或输入、设备、环境不一致")
    server = case["server"].copy()
    server.pop("quantization", None)
    if case["source"] == "offline":
        server["model_path"] = bf16["server"]["model_path"]
    if case["cards"] == 8:
        # Compare pixels across deployment policies, never infer a pure
        # quantization speedup from a change in expert residency.
        if (
            server["dit_cpu_offload"] is not False
            or bf16["server"]["dit_cpu_offload"] is not True
        ):
            raise ValueError("八卡对照需要 BF16 卸载、MXFP8 常驻")
        server["dit_cpu_offload"] = True
        case["bf16_comparison"] = (
            "BF16 双专家卸载，MXFP8 常驻，跨精度耗时包含驻留策略差异"
        )
    if server != bf16["server"]:
        raise ValueError("BF16 对照的加载或并行配置不匹配")
    for mode, metrics in case["modes"].items():
        if metrics["errors"]:
            continue
        metrics["vs_bf16"] = quality(refs["off"], probes[mode])
        ref = bf16["modes"].get(mode)
        if mode != "off" and ref and not ref["errors"]:
            metrics["hit_rate_delta_vs_bf16"] = metrics["hit_rate"] - ref["hit_rate"]
            metrics["threshold_delta_vs_bf16"] = metrics["threshold"] - ref["threshold"]


def _load_plan(root: Path) -> tuple[str | None, list[dict]]:
    plan = json.loads((root / "plan.json").read_text())
    only = plan.get("only")
    groups = plan["groups"]
    if only is not None and (
        only not in ("mxfp8", "bf16")
        or any(
            g["cards"] != 8
            or g["task"] not in A14B_SOURCES
            or g["precision"] != only
            or g["source"] != ("bf16" if only == "bf16" else A14B_SOURCES[g["task"]])
            or g["server"].get("quantization")
            != weight_args(only, g["source"]).get("quantization")
            or g["server"]["dit_cpu_offload"] is not (only == "bf16")
            for g in groups
        )
    ):
        raise ValueError("独立验收精度与八卡 A14B 计划不一致")
    return only, groups


def report(root: Path, *, bf16_root: Path | None = None) -> dict:
    """Audit planned sessions, keeping failures visible even in a partial run."""
    only, groups = _load_plan(root)
    if bf16_root is not None:
        reference_only, reference_groups = _load_plan(bf16_root)
        if only != "mxfp8" or reference_only != "bf16":
            raise ValueError("--bf16-root 须将独立 MXFP8 结果与独立 BF16 结果配对")
        if {g["task"] for g in groups} != {g["task"] for g in reference_groups}:
            raise ValueError("两次独立验收的模型不一致")
        groups = groups + reference_groups
        only = None
    sessions: dict[tuple, dict] = {}
    cases: dict[tuple, dict] = {}
    probes: dict[tuple, dict[str, Path]] = {}
    fields = ("task", "cards", "precision", "source")
    for group in groups:
        if group["phase"] == "calibration":
            continue
        key = tuple(group[k] for k in fields)
        phases = sessions.setdefault(key, {})
        if group["phase"] in phases:
            raise ValueError(f"{key} 的 {group['phase']} 重复")
        phases[group["phase"]] = group
    for key, phases in sessions.items():
        case: dict = dict(zip(fields, key), errors=[], modes={})
        cases[key] = case
        try:
            directory = (
                bf16_root
                if bf16_root is not None and case["precision"] == "bf16"
                else root
            )
            probes[key] = _read_case(directory, phases, case)
        except READ_ERRORS as exc:
            case["errors"].append(str(exc))
    for key, case in cases.items():
        ref = (*key[:2], "bf16", "bf16")
        if key not in probes or case["modes"]["off"]["errors"]:
            continue
        try:
            _compare_cache(case, probes[key])
            if key == ref:
                if (
                    case["cards"] == 8
                    and only is None
                    and (*key[:2], "mxfp8", A14B_SOURCES[case["task"]]) not in cases
                ):
                    case["errors"].append("八卡双精度计划缺少 MXFP8")
                continue
            if ref not in probes or cases[ref]["modes"]["off"]["errors"]:
                case["bf16_comparison"] = "BF16 参考不可用"
                for metrics in case["modes"].values():
                    metrics["vs_bf16"] = None
                if only != "mxfp8":
                    case["errors"].append("对照不完整，缺少有效的 BF16 参考")
                continue
            _compare_bf16(
                case,
                probes[key],
                cases[ref],
                probes[ref],
                separate=bf16_root is not None,
            )
        except READ_ERRORS as exc:
            case["errors"].append(f"对照不完整 {exc}")
    complete = bool(cases) and not any(case["errors"] for case in cases.values())
    return {
        "only": only,
        "complete": complete,
        "paired_complete": complete and only is None,
        "cases": list(cases.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="含 plan.json 的 Wan2.2 缓存运行目录")
    parser.add_argument(
        "--bf16-root", type=Path, help="给独立 MXFP8 报告配对同模型独立 BF16 结果目录"
    )
    args = parser.parse_args()
    try:
        summary = report(args.root, bf16_root=args.bf16_root)
        print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
    raise SystemExit(0 if summary["complete"] else 1)
