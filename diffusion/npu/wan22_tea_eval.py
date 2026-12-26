#!/usr/bin/env python3
"""Validate native TI2V TeaCache and BF16 parameter transfer on held-out prompts."""

import argparse
import json
from pathlib import Path

from wan22_cache import configuration, launch, preflight
from wan22_cache_env import validate_stack
from wan22_cache_probe import validate
from wan22_cache_report import quality, request_dir, session_dir

INPUTS = (
    (
        "A red kite spins above a sandy beach, a child runs underneath, tracking shot.",
        201,
    ),
    ("A silver train emerges from a tunnel into bright snow, wide static shot.", 202),
    ("Macro view of ice melting in a glass, droplets slide down the sides.", 203),
    ("A violinist plays under warm stage lighting, close view of moving fingers.", 204),
    (
        "An otter dives through reeds and splashes underwater, detailed fur and bubbles.",
        205,
    ),
    ("A drone flies over terraced rice fields, clouds cast moving shadows.", 206),
)


def plan(devices, precisions, port):
    groups: list[dict] = []
    for precision in ["bf16", *precisions]:
        source = "bf16" if precision == "bf16" else "online"
        variants = (
            ["off", "native"] if precision == "bf16" else ["off", "native", "shared"]
        )
        for cards in range(1, len(devices) + 1):
            server, sample = configuration(precision, source, cards)
            if port:
                server.update(port=port, scheduler_port=port + 2, master_port=port + 3)
            groups.append(
                {
                    "task": "ti2v",
                    "precision": precision,
                    "source": source,
                    "phase": "probe",
                    "cards": cards,
                    "devices": ",".join(map(str, devices[:cards])),
                    "profiles": None,
                    "server": server,
                    "sample": sample,
                    "requests": [
                        {
                            "trial": 1 + i * len(variants) + j,
                            "cache": "off" if v == "off" else "teacache",
                            "variant": v,
                            "prompt": p,
                            "seed": s,
                        }
                        for i, (p, s) in enumerate(INPUTS)
                        for j, v in enumerate(variants)
                    ],
                }
            )
    return {
        "devices": devices,
        "precisions": precisions,
        "port_base": port,
        "inputs": INPUTS,
        "groups": groups,
        "generations": sum(len(g["requests"]) for g in groups),
    }


def _read(path, group, item):
    import numpy as np

    rec = json.loads((path / "result.json").read_text())
    for key in ("devices", "cards", "precision", "source", "task", "phase", "server"):
        if rec[key] != group[key]:
            raise ValueError(f"{key} 与计划不符")
    if any(rec[k] != v for k, v in item.items()):
        raise ValueError("请求次序或模式不符")
    sample = rec["sample"].copy()
    explicit = sample.pop("teacache_params", None)
    expected = dict(
        group["sample"],
        prompt=item["prompt"],
        seed=item["seed"],
        enable_cache_dit=False,
        enable_teacache=item["cache"] == "teacache",
    )
    if sample != expected or (explicit is not None) != (item["variant"] == "shared"):
        raise ValueError("采样配置或参数注入方式不符")
    stack = validate_stack(rec["versions"], group["cards"])
    ranks = rec["evidence"]["ranks"]
    evidence = validate(rec, ranks)
    if not evidence["valid"]:
        raise ValueError(evidence["reasons"])
    params = ranks[0]["teacache"]
    if any(rank["teacache"] != params for rank in ranks):
        raise ValueError("各 rank 采用了不同参数")
    if item["cache"] == "teacache":
        from dataclasses import asdict

        from sglang.multimodal_gen.configs.sample.wan import (
            Wan2_2_TI2V_5B_SamplingParam,
        )

        precision = "bf16" if explicit else group["server"].get("quantization", "bf16")
        target = Wan2_2_TI2V_5B_SamplingParam(**sample).resolve_teacache(precision)
        if (
            target is None
            or params != asdict(target)
            or (explicit and explicit != params)
        ):
            raise ValueError("实际 TeaCache 参数与指定来源不符")
    frames = np.load(path / "frames.npy", mmap_mode="r")
    if (
        frames.shape != (sample["num_frames"], sample["height"], sample["width"], 3)
        or frames.dtype != np.uint8
        or any(f.min() == f.max() for f in frames)
    ):
        raise ValueError("RGB 数据异常")
    skips = sorted(
        (row["step"], row["negative"])
        for rank in ranks
        for row in rank["rows"]
        if not row["blocks"]
    )
    return stack, skips


def report(root):
    cfg = json.loads((root / "plan.json").read_text())
    expected = plan(cfg["devices"], cfg["precisions"], cfg["port_base"])
    if (
        cfg["inputs"] != [list(row) for row in INPUTS]
        or cfg["generations"] != expected["generations"]
    ):
        raise ValueError("留出集或请求数量不匹配")
    for actual, target in zip(cfg["groups"], expected["groups"], strict=True):
        target["server"]["model_path"] = actual["server"]["model_path"]
        if target != actual:
            raise ValueError("计划缺失或包含不一致的对照")
    cases = []
    errors = []
    refs = {}
    stack = None
    for group in cfg["groups"]:
        for item in group["requests"]:
            path = request_dir(session_dir(root, group), item)
            precision = group["precision"]
            variant = item["variant"]
            key = (group["cards"], item["seed"])
            try:
                current, skips = _read(path, group, item)
                if stack is not None and current != stack:
                    raise ValueError("运行环境变化")
                stack = current
                refs[precision, key, variant] = (path, skips)
                if variant == "off":
                    continue
                row = {
                    "precision": precision,
                    "cards": group["cards"],
                    "seed": item["seed"],
                    "variant": variant,
                    "skips": skips,
                    "vs_off": quality(refs[precision, key, "off"][0], path),
                    "vs_bf16": quality(refs["bf16", key, "off"][0], path),
                }
                if variant == "shared":
                    native, steps = refs[precision, key, "native"]
                    row.update(
                        same_steps=steps == skips, vs_native=quality(native, path)
                    )
                cases.append(row)
            except (OSError, ValueError, KeyError, TypeError, EOFError) as exc:
                errors.append(f"{path}: {exc}")
    return {"complete": bool(cases) and not errors, "errors": errors, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["plan", "run", "report"])
    parser.add_argument("root", type=Path, nargs="?")
    parser.add_argument("--devices", type=int, nargs="+")
    parser.add_argument(
        "--precision", nargs="+", choices=["mxfp8", "mxfp4"], default=["mxfp8", "mxfp4"]
    )
    parser.add_argument("--port-base", type=int)
    args = parser.parse_args()
    if args.command != "plan" and not args.root:
        parser.error("指定结果目录")
    if args.command == "report":
        result = report(args.root)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        raise SystemExit(0 if result["complete"] else 1)
    devices = args.devices
    if (
        not devices
        or len(devices) > 2
        or min(devices) < 0
        or len(set(devices)) != len(devices)
    ):
        parser.error("--devices 需要一到两张不同的已预留设备")
    if len(set(args.precision)) != len(args.precision):
        parser.error("精度重复")
    if args.port_base is not None and not 1024 <= args.port_base <= 65532:
        parser.error("端口范围无效")
    cfg = plan(devices, args.precision, args.port_base)
    manifest = json.dumps(cfg, indent=2)
    if args.command == "plan":
        print(manifest)
        return
    root = args.root.resolve()
    preflight(cfg["groups"])
    root.mkdir(parents=True)
    (root / "plan.json").write_text(manifest)
    for group in cfg["groups"]:
        launch(root, group, 3600)


if __name__ == "__main__":
    main()
