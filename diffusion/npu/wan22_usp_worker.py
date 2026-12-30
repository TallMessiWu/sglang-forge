"""Run one Wan model/configuration in a disposable process, reusing it across shapes."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

from wan22_usp import configuration, timing_ms, versions

SGLANG = "28e3d3a68b46a61a9f7e13abb705584acd40accd"
MINDIESD = "0cb876f5663192ec2e13c32cd7629dea7cd7c0c1"
# Historical runs remain readable only with the exact pair used for that run.
PREVIOUS_PARALLEL = (
    ("165c989673205a85182410bf9f1c0558ac99819f", "0cb876f5663192ec2e13c32cd7629dea7cd7c0c1"),
    ("df880e91a779bb12e7250483a803de4d42083a18", "42b32399b7fb53403bc555e0692cb54618435141"),
    ("ccfc097948258aa677a8fdcac1617fa1dea98a6a", "9464e83dc9c017784731fdbcc3e9e7b6b2b97a29"),
    ("ccfc097948258aa677a8fdcac1617fa1dea98a6a", "b42169acf8b93ceaf8a93cda433c2c9819e72db9"),
)
LEGACY_BUILDS = (
    "760bdbf7bac337f9154d7e0598b2e2496e9f07dc",
    "aeacb8787704c0be7967e48aff2aaf14bc70aa9f",
)
HERE = Path(__file__).resolve().parent


def settings(group, name, model, out):
    task, variant = group["task"], group["variant"]
    _, _, resolution, frames = name.split("-")
    weights = "offline" if task == "i2v" else ("bf16" if variant == "Ref" else "online")
    options = argparse.Namespace(
        task=task,
        out=out,
        model_path=model,
        weights=weights,
        precision="mxfp8" if variant in ("C1", "C2") else "bf16",
        comm="mxfp8" if variant == "C2" else "none",
        aligned=resolution == "512x1024",
    )
    server, sample = configuration(options, group["cards"])
    # Request-mode server warmup only runs on the first request of a generator.
    server.update(warmup_mode="off", disable_conditioning_cache=True)
    sample["num_frames"] = int(frames[:-1])
    return server, sample


def qkv_shape(task, cards, sample):
    stride, heads = (32, 24) if task == "ti2v" else (16, 40)
    tokens = (
        ((sample["num_frames"] - 1) // 4 + 1)
        * (sample["height"] // stride)
        * (sample["width"] // stride)
    )
    return [1, tokens // cards, heads, 128]


def check_route(variant, shape, log, *, legacy=False):
    # info_once logs one message per formatted text (including QKV shape).
    if "MXFP8 QKV reuse unavailable" in log or "exchange=dequant" in log:
        raise ValueError("检测到通信回退")
    if variant != "C2" and "USP backend=" in log:
        raise ValueError("对照组意外接管 USP")
    if variant in ("C1", "C2"):
        if "Using Ascend FA: provider=mindiesd, precision=mxfp8," not in log:
            raise ValueError("缺少 MXFP8 计算路径证据")
    elif "Using Ascend FA: provider=mindiesd" in log:
        raise ValueError("BF16 对照出现量化 FA")
    if variant == "C2":
        geometry = "x".join(map(str, shape))
        expected = (
            f"USP backend=mindiesd precision=mxfp8 comm_dtype=mxfp8 qkv_shape={geometry} "
            "reason=none exchange=reuse"
        )
        if legacy:
            expected += " algorithm=B"
        clean = re.sub(r"\x1b\[[0-9;]*m", "", log)
        if not any(line.rstrip().endswith(expected) for line in clean.splitlines()):
            raise ValueError(f"缺少 MXFP8 复用证据 {geometry}")
        return "reuse-B" if legacy else "parallel-reuse"
    return "original+mx-compute" if variant == "C1" else "bf16-config"


def verify_package(module, root, revision, files, prefix=""):
    package = Path(module.__file__).resolve().parent
    for rel in files:
        expected = subprocess.check_output(
            ["git", "-C", root, "show", f"{revision}:{prefix}{package.name}/{rel}"]
        )
        if (package / rel).read_bytes() != expected:
            raise ValueError(f"{package.name}/{rel} 与固定提交 {revision[:10]} 不符")


def verify_parallel(root):
    import mindiesd
    from mindiesd import parallel

    for name in ("ParallelState", "supports_mxfp8_usp_reuse", "distributed_mxfp8_attention"):
        if not callable(getattr(parallel, name, None)):
            raise TypeError(f"缺少 mindiesd.parallel.{name}")
    verify_package(
        mindiesd,
        root,
        MINDIESD,
        (
            "parallel/__init__.py",
            "parallel/distributed_mxfp8_attention.py",
            "parallel/state.py",
            "parallel/topology.py",
            "parallel/_layers.py",
            "parallel/_native_mxfp8.py",
            "parallel/quantized_attention_wire.py",
            "layers/flash_attn/quant_flash_attn.py",
            "layers/flash_attn/fused_infer_attention_score.py",
        ),
    )
    return parallel


def verify_sources():
    import sglang

    verify_parallel(os.environ["MINDIESD_SRC"])
    verify_package(
        sglang,
        os.environ["SGLANG_SRC"],
        SGLANG,
        (
            "multimodal_gen/runtime/layers/attention/backends/ascend_fa.py",
            "multimodal_gen/runtime/layers/attention/layer.py",
            "multimodal_gen/runtime/layers/attention/parallel/usp.py",
            "multimodal_gen/runtime/loader/fsdp_load.py",
            "multimodal_gen/runtime/models/dits/wanvideo.py",
        ),
        prefix="python/",
    )


def runtime(cards):
    import torch
    import torch_npu

    if not torch.npu.is_available() or torch.npu.device_count() != cards:
        raise ValueError("可见 NPU 数量不符")
    verify_sources()
    stack = versions()
    stack["scikit-image"] = version("scikit-image")
    stack.update(
        {
            "torch": str(torch.__version__),
            "torch-npu": str(torch_npu.__version__),
            "hardware": [torch.npu.get_device_name(i) for i in range(cards)],
        }
    )
    return stack


def validate_stack(versions, cards, cann, builds=(SGLANG, MINDIESD)):
    stack = versions.copy()
    hardware = stack.pop("hardware")
    if len(hardware) != cards or any("950DT" not in d.upper().replace(" ", "") for d in hardware):
        raise ValueError("当前批次仅对照 Ascend 950DT")
    required = (
        "sglang",
        "mindiesd",
        "torch",
        "torch-npu",
        "numpy",
        "scikit-image",
        "Pillow",
        "python",
    )
    if any(not stack.get(k) or stack[k] in ("mock", "unknown") for k in required):
        raise ValueError("请核对安装包和运行栈版本")
    if (stack["SGLANG_REV"], stack["MINDIESD_REV"]) != builds or stack["CANN_VERSION"] != cann:
        raise ValueError("软件版本与计划不一致")
    return stack


def request(generator, sample):
    import numpy as np

    result = generator.generate(sampling_params_kwargs=dict(sample))
    if result is None or isinstance(result, list):
        raise ValueError("未返回单条视频")
    metrics = result.metrics
    timing = timing_ms(metrics)
    steps = metrics["steps"]
    if (
        metrics.get("warmup_failed") is not False
        or len(steps) != sample["num_inference_steps"]
        or not all(math.isfinite(t) and t >= 0 for t in steps)
    ):
        raise ValueError("预热失败或逐步计时不完整")
    rgb = np.asarray(result.frames)
    if (
        rgb.shape != (sample["num_frames"], sample["height"], sample["width"], 3)
        or rgb.dtype != np.uint8
    ):
        raise ValueError(f"实际 RGB 尺寸或类型不符 {rgb.shape} {rgb.dtype}")
    return rgb, metrics, timing


def run(session):
    import numpy as np

    job = json.loads((session / "job.json").read_text())
    group, pending, model = job["group"], job["pending"], job["model"]
    stack = runtime(group["cards"])
    # Pin runtime dependencies before loading weights or resuming a group.
    fingerprint = session.parents[2] / "versions.json"
    current = validate_stack(stack, group["cards"], os.environ["CANN_VERSION"])
    if fingerprint.exists():
        if json.loads(fingerprint.read_text()) != current:
            raise ValueError("续测时软件栈变更")
    else:
        temp = fingerprint.with_suffix(".tmp")
        temp.write_text(json.dumps(current))
        temp.replace(fingerprint)
    from sglang.multimodal_gen import DiffGenerator

    server, _ = settings(group, next(iter(pending)), model, session)
    start = time.monotonic()
    generator = DiffGenerator.from_pretrained(**copy.deepcopy(server))
    load_s = time.monotonic() - start
    try:
        for name, trials in pending.items():
            folder = session / name
            folder.mkdir()
            _, sample = settings(group, name, model, folder)
            if group["task"] == "i2v":
                from PIL import Image, ImageOps

                with Image.open(HERE.parent / "assets/gyro.jpg") as im:
                    ImageOps.pad(im, (sample["width"], sample["height"])).save(sample["image_path"])
            shape = qkv_shape(group["task"], group["cards"], sample)
            print("warmup", name, flush=True)
            warmup = request(generator, dict(sample, num_inference_steps=server["warmup_steps"]))[2]
            for trial in trials:
                out = folder / str(trial)
                out.mkdir()
                rgb, metrics, timing = request(generator, sample)
                sys.stdout.flush()
                sys.stderr.flush()
                log = (session / "run.log").read_bytes()
                route = check_route(group["variant"], shape, log.decode(errors="replace"))
                np.save(out / "frames.npy", rgb, allow_pickle=False)
                del rgb
                record = {
                    "evidence": "npu",
                    "log_bytes": len(log),
                    "case": name,
                    "trial": trial,
                    "group": group,
                    "devices": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                    "server": server,
                    "sample": sample,
                    "versions": stack,
                    "warmup": warmup,
                    "load_s": load_s,
                    "timing_ms": timing,
                    "metrics": metrics,
                    "shape": shape,
                    "route": route,
                }
                (out / "result.json").write_text(
                    json.dumps(record, ensure_ascii=False, allow_nan=False)
                )
                print("completed", name, trial, timing, flush=True)
                (out / "completed").touch()
    finally:
        generator.shutdown()


if __name__ == "__main__":
    run(Path(sys.argv[1]))
