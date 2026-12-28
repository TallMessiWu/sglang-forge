"""One Wan2.2 model load per CFG topology and measurement phase."""

from __future__ import annotations

import copy
import json
import os
import sys
from dataclasses import asdict
from importlib import import_module, metadata
from pathlib import Path

import wan22_cache_probe as probe
from wan22_cache_env import validate_stack
from wan22_cache_report import request_dir
from wan22_teacache import calibration_samples, teacache_args
from wan22_usp import versions
from wan22_usp_worker import request


def sampling_params(
    group: dict,
    trial: int,
    cache: str,
    versions: dict,
    *,
    variant=None,
    prompt=None,
    seed=None,
) -> dict:
    sample: dict = dict(group["sample"], enable_cache_dit=False, enable_teacache=False)
    if variant is not None:
        sample.update(prompt=prompt, seed=seed, enable_teacache=cache == "teacache")
        if variant == "shared":
            from sglang.multimodal_gen.configs.sample.wan import (
                Wan2_2_TI2V_5B_SamplingParam,
            )

            params = Wan2_2_TI2V_5B_SamplingParam(**sample).resolve_teacache("bf16")
            if params is None:
                raise ValueError("缺少匹配的 BF16 TeaCache 参数")
            sample["teacache_params"] = params
        return sample
    if group["phase"] == "calibration":
        return calibration_samples(sample)[trial - 1]
    if cache == "cache_dit":
        sample.update(
            enable_cache_dit=True,
            cache_dit_params={"residual_diff_threshold": group["rdt"]},
        )
    elif cache == "teacache":
        sample.update(
            teacache_args(
                Path(group["profiles"]),
                group["precision"],
                group["source"],
                group["sample"],
                model_path=group["server"]["model_path"],
                versions=versions,
            )
        )
    return sample


def capture(session: Path, group: dict, generator, stack: dict) -> None:
    import numpy as np

    # Explicit eager warmup so the first probe measures one full request only.
    warm = dict(
        group["sample"],
        num_inference_steps=4,
        enable_cache_dit=False,
        enable_teacache=False,
    )
    warmup = request(generator, warm)[2]
    attributes = {
        key: group[key]
        for key in (
            "task",
            "precision",
            "source",
            "cards",
            "devices",
            "phase",
            "server",
        )
    }
    for item in group["requests"]:
        out = request_dir(session, item)
        out.mkdir()
        sample = sampling_params(group, versions=stack, **item)
        print("generate", out.name, flush=True)
        probe.begin(session, out)
        rgb, metrics, timing = request(generator, copy.deepcopy(sample))
        if "teacache_params" in sample:
            sample["teacache_params"] = asdict(sample["teacache_params"])
        record = dict(
            **attributes,
            **item,
            versions=stack,
            warmup=warmup,
            sample=sample,
            timing_ms=timing,
            metrics=metrics,
        )
        record["evidence"] = probe.finish(out, record)
        np.save(out / "frames.npy", rgb, allow_pickle=False)
        del rgb
        (out / "result.json").write_text(
            json.dumps(record, ensure_ascii=False, allow_nan=False)
        )
        print(out.name, timing, record["evidence"]["reasons"], flush=True)


def run(session: Path) -> None:
    group = json.loads((session / "job.json").read_text())
    probe.prepare(session, group["phase"], group["cards"])
    import torch

    torch_npu = import_module("torch_npu")
    from sglang.multimodal_gen import DiffGenerator

    cards = group["cards"]
    if (
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] != group["devices"]
        or not torch_npu.npu.is_available()
        or torch_npu.npu.device_count() != cards
    ):
        raise RuntimeError("实际可见 NPU 与计划不符")
    stack: dict = versions()
    hardware = [torch_npu.npu.get_device_name(i) for i in range(cards)]
    stack.update(
        {
            "hardware": hardware,
            "torch": str(torch.__version__),
            "torch-npu": str(torch_npu.__version__),
        }
    )
    try:
        stack["cache-dit"] = metadata.version("cache-dit")
    except metadata.PackageNotFoundError:
        stack["cache-dit"] = "unknown"
    validate_stack(
        stack,
        cards,
        cache_dit=any(r["cache"] == "cache_dit" for r in group["requests"]),
    )
    generator = DiffGenerator.from_pretrained(**copy.deepcopy(group["server"]))
    try:
        capture(session, group, generator, stack)
    finally:
        generator.shutdown()


if __name__ == "__main__":
    run(Path(sys.argv[1]))
