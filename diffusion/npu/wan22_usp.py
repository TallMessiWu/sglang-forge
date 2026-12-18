#!/usr/bin/env python3
"""Run Wan2.2 via DiffGenerator so comparisons see RGB before video encoding."""

import argparse
import json
import math
import os
import platform
from importlib import metadata
from pathlib import Path
from statistics import median


def versions() -> dict[str, str]:
    stack = {"python": platform.python_version()}
    for name in ("sglang", "torch", "torch-npu", "mindiesd", "numpy", "Pillow"):
        try:
            stack[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            stack[name] = "unknown"
    for key in ("SGLANG_REV", "MINDIESD_REV", "CANN_VERSION"):
        stack[key] = os.environ.get(key, "unknown")
    return stack


def timing_ms(metrics: dict) -> dict[str, float]:
    if metrics.get("warmup_failed"):
        raise ValueError("预热失败，本次结果不能作为预热后的耗时")
    stages = metrics["stages"]
    names = metrics.get("denoising_stages") or ["DenoisingStage"]
    timing = {
        "denoise": sum(stages[name] for name in names),
        "e2e": metrics["total_duration_ms"],
    }
    if any(not math.isfinite(value) or value <= 0 for value in timing.values()):
        raise ValueError("去噪或端到端耗时无效")
    return timing


def configuration(args: argparse.Namespace, cards: int) -> tuple[dict, dict]:
    config = {"precision": args.precision}
    if args.comm != "none":
        config["comm_dtype"] = args.comm
    server = {
        "model_path": args.model_path,
        "num_gpus": cards,
        "ulysses_degree": cards,
        "cfg_parallel_degree": 1,
        "attention_backend": "fa",
        "attention_backend_config": config,
        "warmup_mode": "request",
        "warmup_steps": 4,
    }
    height, width = (512, 1024) if args.aligned else (704, 1280)
    sample = {
        "prompt": "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage.",
        "height": height,
        "width": width,
        "num_frames": 81,
        "adjust_frames": False,
        "num_inference_steps": 10,
        "seed": 42,
        "return_frames": True,
        "return_file_paths_only": False,
        "save_output": False,
    }
    if args.task == "i2v":
        sample.update(
            image_path=str(args.out / "input.png"),
            prompt="A man slowly blinks, his hair and clothes move gently in the wind, raindrops fall, subtle natural motion, stable camera.",
            guidance_scale=5.0,
            fps=24,
        )
    if args.weights == "online":
        server["quantization"] = "mxfp8"
    return server, sample


def run(args: argparse.Namespace) -> None:
    from sglang.multimodal_gen import DiffGenerator

    cards = len(os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(","))
    server, sample = configuration(args, cards)
    if args.task == "i2v":
        height, width = sample["height"], sample["width"]
        from PIL import Image, ImageOps

        # Wan I2V derives the output aspect ratio from the input, even for explicit sizes.
        image_path = args.out / "input.png"
        with Image.open(
            Path(__file__).resolve().parents[1] / "assets/gyro.jpg"
        ) as image:
            ImageOps.pad(image, (width, height)).save(image_path)
    record = {
        "task": args.task,
        "variant": args.variant,
        "weights": args.weights,
        "devices": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        "server": server,
        "sample": sample,
        "versions": versions(),
    }
    if os.environ.get("WAN22_TRIAL_DIR"):
        from inspect import signature

        import torch
        import torch_npu
        from mindiesd.layers import usp

        if not torch.npu.is_available() or torch.npu.device_count() != cards:
            raise RuntimeError("可见 NPU 数量与验收卡数不符")
        algorithm = getattr(usp, "MXFP8_USP_REUSE_ALGORITHM", None)
        native = "precision" in signature(usp.usp_attention).parameters
        build = algorithm or ("baseline" if native else "legacy")
        if build != args.variant:
            raise RuntimeError(
                f"运行时 MindIE-SD 构建 {build} 与请求 {args.variant} 不符"
            )
        record["evidence"] = "npu"
        record["build"] = build
        record["hardware"] = [torch.npu.get_device_name(i) for i in range(cards)]
        record["versions"]["torch"] = str(torch.__version__)
        record["versions"]["torch-npu"] = str(torch_npu.__version__)
    print(json.dumps(record, ensure_ascii=False))
    generator = DiffGenerator.from_pretrained(**server)
    try:
        result = generator.generate(sampling_params_kwargs=sample)
        if result is None:
            raise RuntimeError("生成失败，详见 run.log")
    finally:
        generator.shutdown()

    import numpy as np

    record["timing_ms"] = timing_ms(result.metrics)
    record["metrics"] = result.metrics
    frames = np.asarray(result.frames)
    if (
        frames.shape != (81, sample["height"], sample["width"], 3)
        or frames.dtype != np.uint8
    ):
        raise ValueError(f"返回的 RGB 帧与请求不符: {frames.shape} {frames.dtype}")
    np.save(args.out / "frames.npy", frames, allow_pickle=False)
    (args.out / "result.json").write_text(json.dumps(record, indent=2))
    print(record["timing_ms"])


def observed_paths(path: Path) -> list[str]:
    # Only a USP diagnostic identifies the exchange. The FA provider alone cannot.
    lines = (path / "run.log").read_text(errors="replace").splitlines()
    return sorted(
        {
            line[line.index("USP backend=") :].strip()
            for line in lines
            if "USP backend=" in line
        }
    ) or ["unknown"]


def scenario(path: Path, data: dict) -> tuple:
    sample = data["sample"].copy()
    image = (
        (path / "input.png").read_bytes() if sample.pop("image_path", None) else None
    )
    server = data["server"].copy()
    attention = server.pop("attention_backend_config").copy()
    attention.pop("comm_dtype", None)
    versions = {
        k: v
        for k, v in data["versions"].items()
        if k not in ("mindiesd", "MINDIESD_REV")
    }
    return (
        data["task"],
        data["weights"],
        data["devices"],
        server,
        attention,
        sample,
        image,
        versions,
    )


def compare_pixels(reference: Path, path: Path) -> dict:
    import numpy as np
    from skimage.metrics import structural_similarity

    ref = np.load(reference / "frames.npy", mmap_mode="r")
    frames = np.load(path / "frames.npy", mmap_mode="r")
    if (
        frames.shape != ref.shape
        or ref.ndim != 4
        or not ref.size
        or ref.shape[-1] != 3
        or ref.dtype != np.uint8
        or frames.dtype != np.uint8
    ):
        raise ValueError(f"{path}: 逐帧比较要求相同形状的 uint8 RGB 数据")
    peak = squared_error = 0
    ssim = 0.0
    for a, b in zip(ref, frames, strict=True):
        diff = np.abs(a.astype(np.int16) - b)
        largest = int(diff.max())
        peak = max(peak, largest)
        if largest:
            squared_error += int(np.square(diff, dtype=np.int32).sum())
            ssim += float(structural_similarity(a, b, data_range=255, channel_axis=-1))
        else:
            ssim += 1
    psnr = (
        10 * math.log10(255**2 * ref.size / squared_error) if squared_error else "inf"
    )
    return {"MaxDiff": peak, "PSNR": psnr, "SSIM": ssim / len(ref)}


def summary(args: argparse.Namespace) -> None:
    groups: dict[str, dict] = {}
    expected = None
    if args.reference:
        baseline = json.loads((args.reference / "result.json").read_text())
        if baseline["variant"] != "baseline":
            raise ValueError("--reference 要求原精度通信的 baseline 目录")
        expected = scenario(args.reference, baseline)
    for path in args.paths:
        data = json.loads((path / "result.json").read_text())
        current = scenario(path, data)
        if expected is None:
            expected = current
        if current != expected:
            raise ValueError(f"{path}: 输入、设备、精度或运行环境不一致")
        label = {
            "variant": data["variant"],
            "requested": data["server"]["attention_backend_config"],
            "observed": observed_paths(path),
            "versions": data["versions"],
        }
        key = json.dumps(label, sort_keys=True)
        group = groups.setdefault(key, {**label, "runs": []})
        trial = {"path": str(path), "timing_ms": data["timing_ms"]}
        if args.reference:
            trial["pixels"] = compare_pixels(args.reference, path)
        group["runs"].append(trial)

    for group in groups.values():
        group["timing_ms"] = {}
        for name in ("denoise", "e2e"):
            times = [run["timing_ms"][name] for run in group["runs"]]
            group["timing_ms"][name] = {
                "median": median(times),
                "min": min(times),
                "max": max(times),
            }
    print(json.dumps(list(groups.values()), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("run")
    launch.add_argument("out", type=Path)
    launch.add_argument("model_path")
    launch.add_argument("task")
    launch.add_argument("variant")
    launch.add_argument("weights")
    launch.add_argument("precision")
    launch.add_argument("comm")
    launch.add_argument("aligned", type=int)
    report = commands.add_parser("summary")
    report.add_argument("--reference", type=Path)
    report.add_argument("paths", type=Path, nargs="+")
    options = parser.parse_args()
    if options.command == "run":
        run(options)
    else:
        summary(options)
