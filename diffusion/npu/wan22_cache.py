#!/usr/bin/env python3
"""Plan Wan2.2 feature-cache experiments and run each session on reserved NPUs."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import signal
import subprocess
import sys
from collections import Counter
from pathlib import Path

from wan22_cache_image import prepare_input, verify_input
from wan22_cache_report import A14B_SOURCES, request_dir, session_dir, weight_args
from wan22_teacache import calibration_samples, profile_parameters

HERE = Path(__file__).resolve().parent
COMMON = HERE.parents[1] / "llm/npu/common/npu-launch.sh"


def model_path(precision: str, source: str, task: str) -> str:
    size = "5B" if task == "ti2v" else "A14B"
    name = f"Wan2.2-{task.upper()}-{size}-Diffusers"
    key = f"{task.upper()}_MODEL_PATH"
    if source == "offline":
        name += "-MXFP8-G2" if task == "i2v" else f"-{precision}"
        key = f"{task.upper()}_{precision.upper()}_MODEL_PATH"
    return str(Path(os.environ.get(key, f"/mnt/share/weight/{name}")).resolve())


def configuration(
    precision: str, source: str, cards: int, task: str = "ti2v"
) -> tuple[dict, dict]:
    server = dict(
        model_path=model_path(precision, source, task),
        num_gpus=cards,
        cfg_parallel_degree=2 if cards == 8 else cards,
        tp_size=1,
        sp_degree=4 if cards == 8 else 1,
        attention_backend="fa",
        attention_backend_config={"precision": "bf16"},
        # Streaming layers can batch both serial CFG branches into one forward.
        performance_mode="manual",
        dit_layerwise_offload=False,
        use_fsdp_inference=False,
        enable_breakable_cuda_graph=False,
        enable_torch_compile=False,
        warmup_mode="off",
        **weight_args(precision, source),
    )
    if cards == 8:
        # SP shards activations, not weights. Stage BF16 experts at their use
        # sites without wrapping Cache-DiT blocks or moving MXFP8 weights.
        server.update(
            ulysses_degree=4,
            dit_cpu_offload=precision == "bf16",
            text_encoder_cpu_offload=True,
            image_encoder_cpu_offload=True,
            vae_cpu_offload=True,
        )
    sample = {
        "prompt": "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage.",
        "negative_prompt": "blurry, static, distorted, captions, watermark",
        "guidance_scale": 5.0,
        "cfg_gate_step": 1.0,
        "height": 704,
        "width": 1280,
        "num_frames": 81,
        "num_inference_steps": 40,
        "seed": 42,
        "adjust_frames": False,
        "return_frames": True,
        "return_file_paths_only": False,
        "save_output": False,
    }
    if task in A14B_SOURCES:
        high, low = (4.0, 3.0) if task == "t2v" else (3.5, 3.5)
        sample.update(height=720, fps=16, guidance_scale=high, guidance_scale_2=low)
    return server, sample


def schedule(
    args: argparse.Namespace, phase: str, sample: dict, profiles: Path | None
) -> list[dict]:
    if phase == "calibration":
        sequence = ["off"] * len(calibration_samples(sample))
    else:
        modes = [] if args.tea_only else ["cache_dit"]
        if profiles:
            modes.append("teacache")
        if phase == "probe":
            # Toggle caches on the same generator and re-check the baseline after each.
            sequence = ["off"]
            for mode in modes:
                sequence.extend([mode, "off"])
        else:
            sequence = ["off", *modes] * args.repeat
    counts: Counter[str] = Counter()
    requests = []
    for mode in sequence:
        counts[mode] += 1
        requests.append({"trial": counts[mode], "cache": mode})
    return requests


def model_groups(args: argparse.Namespace, task: str):
    profiles = args.profiles if task == "ti2v" else None
    weights = [] if args.only == "mxfp8" else [("bf16", "bf16")]
    if task == "ti2v":
        weights.extend(itertools.product(args.precision, args.source))
    elif args.only != "bf16":
        weights.append(("mxfp8", A14B_SOURCES[task]))
    counts = (8,) if len(args.devices) == 8 else range(1, len(args.devices) + 1)
    for (precision, source), cards in itertools.product(weights, counts):
        server, sample = configuration(precision, source, cards, task)
        if task == "i2v":
            sample.update(
                image_path=str(args.root.resolve() / "input.png")
                if args.root
                else "input.png",
                prompt="A man slowly blinks, his hair and clothes move gently in the wind, raindrops fall, subtle natural motion, stable camera.",
            )
        for phase in ("calibration",) if args.calibration else ("probe", "timing"):
            yield {
                "task": task,
                "precision": precision,
                "source": source,
                "cards": cards,
                "devices": ",".join(map(str, args.devices[:cards])),
                "phase": phase,
                "server": server,
                "sample": sample,
                "rdt": args.rdt,
                "profiles": str(profiles.resolve()) if profiles else None,
                "requests": schedule(args, phase, sample, profiles),
            }


def plan(args: argparse.Namespace) -> dict:
    groups = [group for task in args.tasks for group in model_groups(args, task)]
    return {
        "only": args.only,
        "groups": groups,
        "generations": sum(len(g["requests"]) for g in groups),
    }


def preflight(groups: list[dict]) -> None:
    """Validate only the selected checkpoints before starting any session."""
    checked = set()
    for group in groups:
        model = group["server"]["model_path"]
        key = model, group["precision"], group["source"]
        if key in checked:
            continue
        subprocess.run(
            [
                "bash",
                "-c",
                """
                set -euo pipefail
                source "$1"
                if [[ "$2" == offline ]]; then
                    npu_check_offline_model_path
                else
                    npu_check_online_model_path
                fi
            """,
                "wan22-cache",
                str(COMMON),
                group["source"],
            ],
            env=dict(os.environ, MODEL_PATH=model),
            check=True,
        )
        if group["profiles"]:
            profile_parameters(
                Path(group["profiles"]),
                group["precision"],
                group["source"],
                group["sample"],
                model_path=model,
            )
        checked.add(key)


def launch(root: Path, group: dict, timeout: int) -> None:
    if group["task"] == "i2v":
        verify_input(root)
    session = session_dir(root, group)
    session.mkdir(parents=True)
    (session / "job.json").write_text(json.dumps(group, ensure_ascii=False))
    cache = root / "cache"
    for folder in (
        session / "tmp",
        session / "logs",
        session / "ascend",
        cache / "ascend",
    ):
        folder.mkdir(parents=True, exist_ok=True)
    # Remove inherited cache knobs, including secondary-expert overrides.
    env = {k: v for k, v in os.environ.items() if not k.startswith("SGLANG_CACHE_DIT_")}
    env.update(
        TMPDIR=str(session / "tmp"),
        TORCH_HOME=str(cache / "torch"),
        TRITON_CACHE_DIR=str(cache / "triton"),
        ASCEND_CACHE_PATH=str(cache / "ascend"),
        ASCEND_WORK_PATH=str(session / "ascend"),
        MINDIE_LOG_PATH=str(session / "logs"),
        XDG_CACHE_HOME=str(cache),
        SGLANG_DIFFUSION_CACHE_ROOT=str(cache / "sgl_diffusion"),
        SGLANG_CACHE_DIT_ENABLED="0",
        SGLANG_DIFFUSION_ENABLE_MXFP8_ATTENTION="0",
        SGLANG_DIFFUSION_STAGE_LOGGING="1",
        SGLANG_DIFFUSION_SYNC_STAGE_PROFILING="0",
        PYTHONUNBUFFERED="1",
    )
    command = [
        "bash",
        "-c",
        """
            set -euo pipefail
            source "$1"
            shift
            npu_resolve_devices 1 "${@:4}"
            exec "$1" "$2" "$3"
        """,
        "wan22-cache",
        str(COMMON),
        sys.executable,
        str(HERE / "wan22_cache_worker.py"),
        str(session),
        *group["devices"].split(","),
    ]
    log_path = session / "run.log"
    print(session, group["devices"], flush=True)
    with (
        log_path.open("x") as log,
        subprocess.Popen(
            command,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as worker,
    ):
        try:
            rc = worker.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            # Only stop the process group created here, including blocked CFG peers.
            if worker.poll() is None:
                os.killpg(worker.pid, signal.SIGKILL)
            raise RuntimeError(f"运行超时或已中断，详见 {log_path}") from None
    if group.get("offload_experiment"):
        (session / "exit.json").write_text(
            json.dumps({"pid": worker.pid, "returncode": rc})
        )
    if rc or any(
        not (request_dir(session, item) / "result.json").is_file()
        for item in group["requests"]
    ):
        raise RuntimeError(f"生成未完成，详见 {log_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["plan", "calibrate", "run"])
    parser.add_argument("root", nargs="?", type=Path, help="新的结果目录")
    parser.add_argument(
        "--tasks",
        choices=["ti2v", "t2v", "i2v"],
        nargs="+",
        default=["ti2v"],
        help="默认仅 TI2V-5B。T2V-A14B 验证运行时 MXFP8，I2V-A14B 验证离线 MXFP8",
    )
    parser.add_argument("--timeout", type=int, default=3600, help="每个进程的超时秒数")
    parser.add_argument(
        "--devices",
        type=int,
        nargs="+",
        help="1/2 卡逐级测 CFG，A14B 指定八卡时仅测 SP4 × CFG2",
    )
    parser.add_argument(
        "--calibration", action="store_true", help="预览单卡无缓存校准计划"
    )
    parser.add_argument(
        "--tea-only", action="store_true", help="只对照 TeaCache 和关缓存基线"
    )
    parser.add_argument(
        "--profiles", type=Path, help="指定已拟合的参数以加入 TeaCache 对照"
    )
    parser.add_argument(
        "--only",
        choices=["bf16", "mxfp8"],
        help="八卡 A14B 仅运行指定精度的关缓存与 Cache-DiT 对照，默认两种精度都运行",
    )
    parser.add_argument("--precision", choices=["mxfp8", "mxfp4"], nargs="+")
    parser.add_argument("--source", choices=["online", "offline"], nargs="+")
    parser.add_argument(
        "--repeat", type=int, default=3, help="每种模式的计时轮数，默认 3"
    )
    parser.add_argument(
        "--rdt", type=float, default=0.24, help="Cache-DiT 残差阈值，默认 0.24"
    )
    args = parser.parse_args()
    if args.command != "plan":
        if args.root is None or args.devices is None:
            parser.error("运行时需要新的结果目录和 --devices 指定已预留的设备")
        if args.calibration:
            parser.error("--calibration 仅用于预览，采集轨迹请用 calibrate")
        args.calibration = args.command == "calibrate"
    if args.timeout <= 0:
        parser.error("--timeout 必须是正数")
    if args.devices is None:
        args.devices = [0] if args.calibration else [0, 1]
    if args.only and len(args.devices) != 8:
        parser.error("--only 仅适用于八卡 A14B")
    if args.only == "bf16" and (args.precision or args.source):
        parser.error("--only bf16 不接受量化选项 --precision 或 --source")
    args.precision = args.precision or ["mxfp8", "mxfp4"]
    args.source = args.source or ["online", "offline"]
    for name in ("devices", "precision", "source", "tasks"):
        values = getattr(args, name)
        if len(set(values)) != len(values):
            parser.error(f"--{name} 有重复项")
    allowed = {1} if args.calibration else {1, 2}
    if not args.calibration and "ti2v" not in args.tasks:
        allowed.add(8)
    if min(args.devices) < 0 or len(args.devices) not in allowed:
        parser.error("设备号须非负，支持单卡或双卡，校准限单卡，纯 A14B 可指定八卡")
    if args.repeat < 1 or not math.isfinite(args.rdt) or args.rdt <= 0:
        parser.error("重复次数和残差阈值须为有限正值")
    if args.tea_only and not args.profiles:
        parser.error("--tea-only 需要 --profiles 指定已校准参数")
    if args.calibration and args.profiles:
        parser.error("采集校准轨迹时请关闭所有缓存，省略 --profiles")
    if args.tasks != ["ti2v"] and (args.calibration or args.tea_only):
        parser.error("TeaCache 校准与 --tea-only 仅适用于 TI2V-5B")
    if args.profiles and "ti2v" not in args.tasks:
        parser.error("A14B 尚未校准，不能使用 TI2V-5B 的 --profiles")
    for task in args.tasks:
        if task in A14B_SOURCES:
            source = A14B_SOURCES[task]
            if "mxfp8" not in args.precision or source not in args.source:
                parser.error(f"{task.upper()}-A14B 要求包含 mxfp8/{source} 对照")
    cfg = plan(args)
    manifest = json.dumps(cfg, indent=2, ensure_ascii=False)
    if args.command == "plan":
        print(manifest)
        return
    root = args.root.resolve()
    try:
        preflight(cfg["groups"])
        root.mkdir(parents=True)
        if "i2v" in args.tasks:
            prepare_input(root)
        (root / "plan.json").write_text(manifest)
        for group in cfg["groups"]:
            launch(root, group, args.timeout)
    except subprocess.CalledProcessError:
        parser.error("权重目录校验失败，请检查模型路径与量化来源")
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
