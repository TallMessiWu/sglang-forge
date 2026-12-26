#!/usr/bin/env python3
"""Record uncached Wan2.2 TI2V branch trajectories and fit TeaCache profiles."""

import argparse
import json
import math
from pathlib import Path

from wan22_cache_env import validate_stack

CALIBRATION_INPUTS = (
    ("A paper boat drifts down a canal beneath a stone bridge at sunset.", 101),
    ("A busy intersection in the rain, neon signs reflected in the road.", 102),
    ("A hummingbird hovers beside a red flower, detailed slow motion.", 103),
    ("A potter shapes a clay bowl on a spinning wheel, close-up.", 104),
    ("A skier descends a snowy mountain, the camera follows from above.", 105),
    ("Two dancers turn on a wooden floor in soft window light.", 106),
)


def calibration_samples(sample: dict) -> list[dict]:
    """Keep the comparison prompt and seed outside the calibration set."""
    if sample.get("image_path"):
        raise ValueError("TI2V-5B 仅校准纯文本输入")
    if any(
        sample["prompt"].strip() == prompt or sample["seed"] == seed
        for prompt, seed in CALIBRATION_INPUTS
    ):
        raise ValueError("验证集与校准集的提示词或 seed 重合")
    return [
        dict(
            sample,
            prompt=prompt,
            seed=seed,
            enable_teacache=False,
            enable_cache_dit=False,
        )
        for prompt, seed in CALIBRATION_INPUTS
    ]


class Recorder:
    """One per request and DiT. Never install in a timed generation."""

    def __init__(self):
        self.rows = []
        self.previous = {}

    def observe(self, step: int, negative: bool, modulated_input, output) -> None:
        """Compare temb and the last block output against the same CFG branch."""
        expected, prev_in, prev_out = self.previous.get(negative, (0, None, None))
        if step != expected:
            raise ValueError(f"CFG 分支 {negative} 期望第 {expected} 步，收到 {step}")

        def distance(current, previous):
            if previous is None:
                return None
            # Match TeaCacheMixin's relative L1 in the original inference dtype.
            value = ((current - previous).abs().mean() / previous.abs().mean()).item()
            if not math.isfinite(value):
                raise ValueError(f"第 {step} 步的相对 L1 非有限值，请检查轨迹")
            return value

        self.rows.append(
            {
                "step": step,
                "negative": negative,
                "input_l1": distance(modulated_input, prev_in),
                "output_l1": distance(output, prev_out),
            }
        )
        self.previous[negative] = (
            step + 1,
            modulated_input.detach().clone(),
            output.detach().clone(),
        )


def _fit(trajectories: list, steps: int, target: float) -> dict:
    """Fit against the actual skip window and replay each branch separately."""
    import numpy as np

    start, end = 5, steps - 1  # Wan TeaCache defaults; end is exclusive.
    pairs = np.asarray(trajectories, dtype=float)[:, start:end, :]
    x, y = pairs[..., 0], pairs[..., 1]
    if len(np.unique(x)) < 5:
        raise ValueError("跳步窗口内的相对 L1 样本不足以拟合四次多项式")
    # Fit on a normalized domain, export descending powers for np.poly1d.
    poly = np.polynomial.Polynomial.fit(x.ravel(), y.ravel(), 4)
    coefficients = np.asarray(poly.convert().coef[::-1], dtype=float)
    predicted = np.polyval(coefficients, x)
    if not np.isfinite(predicted).all() or (predicted <= 0).any():
        raise ValueError("拟合出的距离不是有限正数，无法安全累计")

    def replay(threshold):
        skipped = 0
        for branch in predicted:
            total = 0.0
            for distance in branch:
                total += distance
                if total >= threshold:
                    total = 0.0
                else:
                    skipped += 1
        return skipped / predicted.size

    # Each possible change of decision is a contiguous sum of distances.
    # Probe between changes to avoid placing the threshold exactly on a tie.
    sums = np.unique(
        np.concatenate(
            [np.cumsum(predicted[:, i:], axis=1).ravel() for i in range(end - start)]
        )
    )
    low, high = 0, len(sums) - 1
    while low + 1 < high:
        mid = (low + high) // 2
        if replay(sums[mid]) < target:
            low = mid
        else:
            high = mid
    threshold = float((sums[low] + sums[high]) / 2)
    return {
        "parameters": {
            "coefficients": coefficients.tolist(),
            "teacache_thresh": threshold,
            "start_skipping": start,
            "end_skipping": end,
            "use_ret_steps": False,
        },
        "target_skip_fraction": target,
        "replay_skip_fraction": replay(threshold),
        "fit_mae": float(np.abs(predicted - y).mean()),
    }


def _settings(sample: dict) -> dict:
    return {
        key: sample[key]
        for key in (
            "height",
            "width",
            "num_frames",
            "num_inference_steps",
            "guidance_scale",
            "negative_prompt",
        )
    }


def fit_profiles(root: Path, target: float) -> dict:
    from wan22_cache_probe import validate
    from wan22_cache_report import request_dir, session_dir, weight_args

    if not 0 < target < 1:
        raise ValueError("目标跳步比例需在 0 和 1 之间")
    profiles = {}
    for group in json.loads((root / "plan.json").read_text())["groups"]:
        if (group["task"], group["phase"], group["cards"]) != (
            "ti2v",
            "calibration",
            1,
        ):
            raise ValueError("仅支持 TI2V-5B 单卡串行 CFG 无缓存校准")
        weight_args(group["precision"], group["source"])
        key = f"{group['precision']}/{group['source']}"
        if key in profiles:
            raise ValueError(f"重复的校准组 {key}")
        samples = calibration_samples(group["sample"])
        steps = group["sample"]["num_inference_steps"]
        trajectories = []
        versions = None
        for request, sample in zip(group["requests"], samples, strict=True):
            path = request_dir(session_dir(root, group), request) / "result.json"
            record = json.loads(path.read_text())
            validate_stack(record["versions"], group["cards"])
            if (
                any(
                    record[k] != group[k]
                    for k in (
                        "phase",
                        "task",
                        "cards",
                        "devices",
                        "source",
                        "precision",
                        "server",
                    )
                )
                or record["trial"] != request["trial"]
                or record["cache"] != "off"
                or record["sample"] != sample
                or record["evidence"]["valid"] is not True
                or not validate(record, record["evidence"]["ranks"])["valid"]
                or (versions is not None and record["versions"] != versions)
            ):
                raise ValueError(f"{path} 缺少有效的无缓存证据或与校准计划不符")
            versions = record["versions"]
            (rank,) = record["evidence"]["ranks"]
            rows = rank["trajectory"]
            if rank["rank"] != 0 or len(rows) != 2 * steps:
                raise ValueError(f"{path} 单卡 CFG 轨迹不完整")
            for negative in (False, True):
                branch = [r for r in rows if r["negative"] is negative]
                if [r["step"] for r in branch] != list(range(steps)):
                    raise ValueError(f"{path} CFG 分支轨迹不连续")
                pairs = [(r["input_l1"], r["output_l1"]) for r in branch]
                if pairs[0] != (None, None) or any(
                    not math.isfinite(v) or v < 0 for pair in pairs[1:] for v in pair
                ):
                    raise ValueError(f"{path} 轨迹包含非法距离")
                trajectories.append(pairs)
        profiles[key] = {
            "model_path": group["server"]["model_path"],
            "settings": _settings(group["sample"]),
            "versions": versions,
            **_fit(trajectories, steps, target),
        }
    if not profiles:
        raise ValueError("缺少校准记录")
    return {"task": "ti2v", "inputs": CALIBRATION_INPUTS, "profiles": profiles}


def profile_parameters(
    calibration_path: Path,
    precision: str,
    source: str,
    sample: dict,
    *,
    model_path: str,
    versions: dict | None = None,
) -> dict:
    """Reject stale or incompatible profiles before dispatching the request."""
    calibration_samples(sample)  # Includes disjoint prompt and seed checks.
    key = f"{precision}/{source}"
    try:
        data = json.loads(Path(calibration_path).read_text())
        profile = data["profiles"][key]
        calibrated = validate_stack(profile["versions"], 1)
        if versions is not None and calibrated != validate_stack(
            versions, len(versions["hardware"])
        ):
            raise ValueError("校准与当前运行的设备型号或软件版本不一致")
        params = profile["parameters"]
        threshold = params["teacache_thresh"]
        coefficients = params["coefficients"]
        if (
            data["task"] != "ti2v"
            or data["inputs"] != [list(pair) for pair in CALIBRATION_INPUTS]
            or profile["model_path"] != str(model_path)
            or profile["settings"] != _settings(sample)
            or params["use_ret_steps"] is not False
            or params["start_skipping"] != 5
            or params["end_skipping"] != sample["num_inference_steps"] - 1
            or params["end_skipping"] <= params["start_skipping"]
            or not math.isfinite(threshold)
            or threshold <= 0
            or len(coefficients) != 5
            or not all(map(math.isfinite, coefficients))
        ):
            raise ValueError("参数与当前模型或推理配置不匹配")
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise ValueError(
            f"缺少 {key} 的有效 TeaCache 校准参数，已停止本次请求。"
            f"请重新校准或显式关闭 TeaCache。{exc}"
        ) from exc
    return params


def teacache_args(
    calibration_path: Path,
    precision: str,
    source: str,
    sample: dict,
    *,
    model_path: str,
    versions: dict | None = None,
) -> dict:
    params = profile_parameters(
        calibration_path,
        precision,
        source,
        sample,
        model_path=model_path,
        versions=versions,
    )
    from sglang.multimodal_gen.configs.sample.teacache import TeaCacheParams

    return {
        "enable_teacache": True,
        "enable_cache_dit": False,
        "teacache_params": TeaCacheParams(**params),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["fit"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--target-skip",
        type=float,
        default=0.25,
        help="跳步窗口内的目标跳步比例，仅用于校准轨迹回放",
    )
    args = parser.parse_args()
    result = fit_profiles(args.root, args.target_skip)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
