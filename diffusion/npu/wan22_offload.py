"""Eight-rank Wan2.2 offload experiment. No model-sized asynchronous D2H."""

import argparse
import json
import math
import multiprocessing
import os
import subprocess
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from importlib import import_module
from pathlib import Path
from statistics import median

from wan22_cache import model_groups as cache_groups
from wan22_cache_env import validate_stack
from wan22_offload_hooks import COPY_FLAGS


def plan(devices, task):
    if len(devices) != 8 or len(set(devices)) != 8 or min(devices) < 0:
        raise ValueError("请指定八张互不重复的物理卡")
    return {
        "devices": ",".join(map(str, devices)),
        "task": task,
        "micro": ["sync", "async", "snapshot"],
        "sizes_mib": [64, 256, 1024],
        "micro_repeats": 5,
        "model": ["sync", "snapshot", "snapshot", "sync"],
        "model_repeats": 2,
    }


def check_headroom(host_bytes, cgroup_bytes, minimum_gib):
    available = host_bytes if cgroup_bytes is None else min(host_bytes, cgroup_bytes)
    if available < minimum_gib * 1024**3:
        raise RuntimeError(
            f"可用主机内存 {available / 1024**3:.1f} GiB，低于实验门槛 {minimum_gib} GiB"
        )


def check_runtime():
    import sglang

    base = Path(sglang.__file__).resolve().parent
    revision = subprocess.check_output(
        ["git", "-C", str(base), "rev-parse", "HEAD"], text=True
    ).strip()
    if (
        revision != "1fab828f01dfc7609934ceddec05911211140b66"
        or os.environ.get("SGLANG_REV") != revision
    ):
        raise RuntimeError("实验需要从指定同步卸载提交 1fab828f 导入 SGLang")
    subprocess.run(
        ["git", "-C", str(base), "diff", "--quiet", "HEAD", "--", "multimodal_gen"],
        check=True,
    )


def guard(minimum_gib):
    import psutil
    from sglang.multimodal_gen.runtime.managers.memory_managers.budget.host import (
        cgroup_memory_limit_bytes,
    )

    cap = cgroup_memory_limit_bytes(exclude_file_cache=True)
    check_headroom(
        psutil.virtual_memory().available, cap[0] - cap[1] if cap else None, minimum_gib
    )


def stats(values):
    return {"min": min(values), "median": median(values), "max": max(values)}


def summarize(rows, mode, mib, repeats):
    keys = {(r["rank"], r["trial"]) for r in rows}
    expected = {(rank, t) for rank in range(8) for t in range(1, repeats + 1)}
    if keys != expected or len(rows) != len(keys):
        raise ValueError("缺少或重复 rank / 轮次")
    flag = COPY_FLAGS[mode]
    metrics = (
        "load_ms",
        "release_ms",
        "submit_ms",
        "serial_ms",
        "concurrent_ms",
        "peak_bytes",
        "rss_peak_kib",
    )
    for row in rows:
        if (
            row["valid"] is not True
            or row["mode"] != mode
            or row["copy_flag"] is not flag
            or row["submit_ms"] > row["release_ms"]
            or any(not math.isfinite(row[k]) or row[k] <= 0 for k in metrics)
        ):
            raise ValueError("策略、计时或数据校验失败")
    # Take the slowest rank per trial before computing quantiles.
    result = {
        k: stats(
            [max(r[k] for r in rows if r["trial"] == t) for t in range(1, repeats + 1)]
        )
        for k in metrics
    }
    result["gib_s"] = (
        None if flag is None else mib / 1024 * 1000 / result["release_ms"]["median"]
    )
    result["overlap_saved_pct"] = 100 * (
        1 - result["concurrent_ms"]["median"] / result["serial_ms"]["median"]
    )
    return result


def micro_report(root, config):
    result = {}
    stack = None
    for mode in config["micro"]:
        exits = json.loads((root / mode / "processes.json").read_text())
        if (
            len(exits) != 8
            or len({pid for pid, _ in exits}) != 8
            or any(rc != 0 for _, rc in exits)
        ):
            raise ValueError(f"{mode} 子进程退出记录不完整或失败")
        rows = []
        for rank, device in enumerate(config["devices"].split(",")):
            path = root / mode / str(rank) / "samples.jsonl"
            samples = [json.loads(line) for line in path.read_text().splitlines()]
            expected = [
                (size, t)
                for size in config["sizes_mib"]
                for t in range(config["micro_repeats"] + 1)
            ]
            if [(s["mib"], s["trial"]) for s in samples] != expected:
                raise ValueError(f"{path} 预热或正式轮次不完整")
            for s in samples:
                current = dict(s["versions"], hardware=[s["hardware"]])
                validate_stack(current, 1)
                if stack is None:
                    stack = current
                if (s["rank"], s["device"], s["mode"], current) != (
                    rank,
                    device,
                    mode,
                    stack,
                ):
                    raise ValueError(f"{path} 设备、策略或运行环境不一致")
                if s["trial"]:
                    rows.append(s)
        result[mode] = {
            str(mib): summarize(
                [r for r in rows if r["mib"] == mib], mode, mib, config["micro_repeats"]
            )
            for mib in config["sizes_mib"]
        }
    return {"stack": stack, "results": result}


def rank_main(folder, mode, rank, config, barrier):
    with (
        (folder / "run.log").open("x") as log,
        redirect_stdout(log),
        redirect_stderr(log),
    ):
        try:
            isolate(folder, config["devices"].split(",")[rank])
            os.environ["LOCAL_RANK"] = "0"
            import_module("torch_npu")
            from wan22_offload_micro import run_rank

            run_rank(folder, mode, rank, config, barrier)
        except BaseException:
            barrier.abort()
            traceback.print_exc()
            raise


def isolate(folder, devices):
    os.environ.update(
        ASCEND_RT_VISIBLE_DEVICES=devices,
        TMPDIR=str(folder),
        XDG_CACHE_HOME=str(folder),
        ASCEND_WORK_PATH=str(folder),
        TRITON_CACHE_DIR=str(folder / "triton"),
        ASCEND_CACHE_PATH=str(folder / "ascend"),
    )


def run_micro(root, config):
    ctx = multiprocessing.get_context("spawn")
    for mode in config["micro"]:
        guard(32)
        barrier = ctx.Barrier(8, timeout=180)
        workers = []
        try:
            for rank in range(8):
                folder = root / mode / str(rank)
                folder.mkdir(parents=True)
                proc = ctx.Process(
                    target=rank_main, args=(folder, mode, rank, config, barrier)
                )
                proc.start()
                workers.append(proc)
            deadline = time.monotonic() + 1200
            while any(p.is_alive() for p in workers):
                if time.monotonic() > deadline or any(
                    p.exitcode not in (None, 0) for p in workers
                ):
                    raise RuntimeError(f"{mode} 超时或失败，请检查各 rank 的 run.log")
                time.sleep(0.5)
        finally:
            for p in workers:
                if p.is_alive():
                    p.kill()
                p.join()
            save(root / mode / "processes.json", [(p.pid, p.exitcode) for p in workers])
        if any(p.exitcode for p in workers):
            raise RuntimeError(f"{mode} 执行失败")
    return micro_report(root, config)


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False))


def check_experts(ranks, mode):
    expected = dict.fromkeys(("transformer", "transformer_2"), mode)
    if len(ranks) != 8 or any(r.get("offload") != expected for r in ranks):
        raise ValueError("缺少两个专家的实际卸载证据")


def paired(blocks):
    return [
        round(100 * (1 - b / a), 6)
        for i, j in ((0, 1), (3, 2))
        for a, b in zip(blocks[i], blocks[j], strict=True)
    ]


def model_groups(root, config):

    args = argparse.Namespace(
        root=root,
        devices=list(map(int, config["devices"].split(","))),
        only="bf16",
        repeat=config["model_repeats"],
        rdt=0.24,
        calibration=False,
        tea_only=False,
    )
    group = next(
        g for g in cache_groups(args, config["task"]) if g["phase"] == "timing"
    )
    group["requests"] = [r for r in group["requests"] if r["cache"] == "off"]
    for i, mode in enumerate(config["model"]):
        yield root / f"{i + 1}-{mode}", dict(group, offload_experiment=mode)


def check_exit(session):
    status = json.loads((session / "exit.json").read_text())
    if status["returncode"] != 0 or status["pid"] <= 0:
        raise ValueError(f"{session} 模型进程退出异常 {status}")


def model_report(root, config, stack, count=4):
    import wan22_cache_report as audit
    from wan22_cache_image import verify_input

    if config["task"] == "i2v":
        verify_input(root)
    reference = None
    case = {}
    blocks = []
    for folder, group in list(model_groups(root, config))[:count]:
        session = audit.session_dir(folder, group)
        check_exit(session)
        if json.loads((session / "job.json").read_text()) != group:
            raise ValueError(f"{session} 运行计划或路径不匹配")
        measurements = []
        for request in group["requests"]:
            path = audit.request_dir(session, request)
            errors = []
            rec, evidence = audit._inspect(path, group, request, case, errors)
            check_experts(evidence["ranks"], group["offload_experiment"])
            if errors or any(
                rec["versions"][k] != stack[k] for k in ("CANN_VERSION", "SGLANG_REV")
            ):
                raise ValueError(f"{path} 运行栈或观测不符 {errors}")
            if reference is None:
                reference = path
            elif not audit._identical(reference, path):
                raise ValueError(f"{path} 编码前 RGB 与首轮同步基线不一致")
            measurements.append(audit._timing(path, rec, evidence))
        blocks.append(measurements)
    if count != 4:
        return None
    result = {}
    for key in ("e2e", "denoise", "peak_mb"):
        series = [[r[key] for r in block] for block in blocks]
        result[key] = {
            "sync": stats(series[0] + series[3]),
            "snapshot": stats(series[1] + series[2]),
            "paired_saved_pct": paired(series),
        }
    return {"rgb_identical": True, "blocks": blocks, "summary": result}


def run_model(root, config, stack):
    from wan22_cache import launch, preflight
    from wan22_cache_image import prepare_input

    groups = list(model_groups(root, config))
    preflight([groups[0][1]])
    if config["task"] == "i2v":
        prepare_input(root)
    for count, (folder, group) in enumerate(groups, 1):
        guard(1024)
        # Use the same verified fixed input at the root of each I2V block.
        if config["task"] == "i2v":
            folder.mkdir()
            os.link(root / "input.png", folder / "input.png")
        launch(folder, group, 7200)
        result = model_report(root, config, stack, count)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["plan", "micro", "model", "report"])
    parser.add_argument("root", type=Path, nargs="?")
    parser.add_argument("--task", choices=["t2v", "i2v"], default="t2v")
    parser.add_argument("--devices", type=int, nargs=8, required=True)
    args = parser.parse_args()
    try:
        config = plan(args.devices, args.task)
        if args.command == "plan":
            print(json.dumps(config, indent=2))
            return
        if not args.root:
            parser.error("需要实验目录")
        root = args.root.resolve()
        if args.command == "micro":
            root.mkdir(parents=True)
            save(root / "plan.json", config)
        elif json.loads((root / "plan.json").read_text()) != config:
            parser.error("卡序、任务或实验参数与首轮不符")
        if args.command != "report":
            isolate(root, config["devices"])
            check_runtime()
        result = (
            run_micro(root, config)
            if args.command == "micro"
            else micro_report(root, config)
        )
        if args.command == "micro":
            save(root / "micro.json", result)
        elif args.command == "model":
            from wan22_usp import versions

            if any(
                versions()[k] != result["stack"][k]
                for k in ("SGLANG_REV", "CANN_VERSION")
            ):
                parser.error("运行栈与组件实验不符")
            result["model"] = run_model(root, config, result["stack"])
            save(root / "report.json", result)
        elif (root / "1-sync").exists():
            result["model"] = model_report(root, config, result["stack"])
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
