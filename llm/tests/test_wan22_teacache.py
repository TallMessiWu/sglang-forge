"""Exercise the Wan2.2 TeaCache calibration boundary without an NPU."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import patch

CLI = Path(__file__).resolve().parents[2] / "diffusion/npu/wan22_teacache.py"
spec = importlib.util.spec_from_file_location("wan22_teacache", CLI)
assert spec and spec.loader
tea = importlib.util.module_from_spec(spec)
with patch.object(sys, "path", [str(CLI.parent), *sys.path]):
    spec.loader.exec_module(tea)

STACK = {
    "sglang": "1.0",
    "torch": "2.10",
    "torch-npu": "2.10",
    "hardware": ["Ascend950DT"],
    "CANN_VERSION": "9.2",
    "SGLANG_REV": "fixture",
}


class CalibrationTests(unittest.TestCase):
    sample: ClassVar = {
        "prompt": "Two cats boxing on stage",
        "negative_prompt": "blur",
        "seed": 42,
        "height": 704,
        "width": 1280,
        "num_frames": 81,
        "num_inference_steps": 16,
        "guidance_scale": 5.0,
    }

    def test_calibration_uses_distinct_pure_text_inputs_without_cache(self):
        samples = tea.calibration_samples(self.sample)
        self.assertGreater(len(samples), 1)
        self.assertEqual(samples, tea.calibration_samples(self.sample))
        for sample in samples:
            self.assertFalse(sample["enable_cache_dit"])
            self.assertFalse(sample["enable_teacache"])
            self.assertNotIn("image_path", sample)
            self.assertNotEqual(sample["prompt"], self.sample["prompt"])
            self.assertNotEqual(sample["seed"], self.sample["seed"])
        for key in ("prompt", "seed"):
            with self.assertRaises(ValueError):
                tea.calibration_samples({**self.sample, key: samples[0][key]})
        with self.assertRaises(ValueError):
            tea.calibration_samples(dict(self.sample, image_path="first.jpg"))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required")
    def test_cfg_branches_and_requests_have_separate_trajectory_baselines(self):
        import torch

        for _ in range(2):
            recorder = tea.Recorder()
            temb = torch.tensor([2.0, -2.0])
            recorder.observe(0, False, temb, torch.tensor([4.0]))
            recorder.observe(0, True, 2 * temb, torch.tensor([2.0]))
            temb.add_(1)
            recorder.observe(1, False, temb, torch.tensor([5.0]))
            recorder.observe(1, True, torch.tensor([3.0, -3.0]), torch.tensor([3.0]))
            self.assertEqual(
                [(row["input_l1"], row["output_l1"]) for row in recorder.rows],
                [(None, None), (None, None), (0.5, 0.25), (0.25, 0.5)],
            )
            with self.assertRaises(ValueError):
                recorder.observe(3, True, temb, torch.tensor([1.0]))
            with self.assertRaises(ValueError):
                recorder.observe(2, False, temb, torch.tensor([float("nan")]))

    def write_calibration(self, root: Path, source: str, factor: float) -> dict:
        samples = tea.calibration_samples(self.sample)
        group = {
            "task": "ti2v",
            "precision": "mxfp4",
            "source": source,
            "phase": "calibration",
            "cards": 1,
            "devices": "0",
            "server": {"model_path": f"/weights/{source}"},
            "sample": self.sample,
            "requests": [],
        }
        trajectory = [
            {
                "step": step,
                "negative": negative,
                "input_l1": step / 100 if step else None,
                "output_l1": factor * step / 100 if step else None,
            }
            for step in range(16)
            for negative in (False, True)
        ]
        method = (
            "NPUMXFP4DiffusionLinearMethod"
            if source == "online"
            else "ModelSlimMXFP4Scheme"
        )
        rank = {
            "rank": 0,
            "peak_mb": 1000,
            "attention": ["torch.bfloat16"],
            "trajectory": trajectory,
            "combined": list(range(16)),
            "rows": [
                {
                    "step": r["step"],
                    "negative": r["negative"],
                    "expert": "transformer",
                    "cache": "off",
                    "blocks": 20,
                    "total": 20,
                    "methods": [method],
                }
                for r in trajectory
            ],
        }
        for trial, sample in enumerate(samples, 1):
            request = {"trial": trial, "cache": "off"}
            group["requests"].append(request)
            directory = root / f"ti2v-mxfp4-{source}-1p/calibration/{trial}-off"
            directory.mkdir(parents=True)
            record = {
                **group,
                **request,
                "sample": sample,
                "versions": STACK,
                "evidence": {
                    "valid": True,
                    "ranks": [rank],
                },
            }
            (directory / "result.json").write_text(json.dumps(record))
        return group

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy required")
    def test_fit_from_recorded_trajectories_per_source_and_replay_boundaries(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root = Path(tmp)
            groups = [
                self.write_calibration(root, "online", 2.0),
                self.write_calibration(root, "offline", 3.0),
            ]
            (root / "plan.json").write_text(json.dumps({"groups": groups}))
            output = root / "profiles.json"
            subprocess.run(
                [sys.executable, CLI, "fit", root, "--output", output], check=True
            )
            profiles = json.loads(output.read_text())["profiles"]
            for source, factor in (("online", 2), ("offline", 3)):
                profile = profiles[f"mxfp4/{source}"]
                params = profile["parameters"]
                self.assertEqual(params["start_skipping"], 5)
                self.assertEqual(params["end_skipping"], 15)
                self.assertFalse(params["use_ret_steps"])
                self.assertAlmostEqual(params["coefficients"][-2], factor)
                self.assertGreater(params["teacache_thresh"], 0)
                self.assertGreater(profile["replay_skip_fraction"], 0)
                self.assertLess(profile["replay_skip_fraction"], 1)

            # A missing branch must invalidate the fit, not reduce the sample count.
            path = root / "ti2v-mxfp4-online-1p/calibration/1-off/result.json"
            record = json.loads(path.read_text())
            record["evidence"]["ranks"][0]["trajectory"][0]["negative"] = True
            path.write_text(json.dumps(record))
            failed = subprocess.run(
                [sys.executable, CLI, "fit", root, "--output", root / "bad.json"],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("CFG 分支", failed.stderr)
            self.assertFalse((root / "bad.json").exists())

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy required")
    def test_fit_rejects_unverified_versions_and_devices(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root = Path(tmp)
            group = self.write_calibration(root, "online", 2.0)
            (root / "plan.json").write_text(json.dumps({"groups": [group]}))
            files = list(root.rglob("result.json"))
            for override in (
                {"devices": "1"},
                {"versions": dict(STACK, CANN_VERSION="unknown")},
                {"versions": dict(STACK, hardware=["Ascend910B"])},
            ):
                with self.subTest(override=override):
                    for path in files:
                        data = json.loads(path.read_text())
                        data.update({"versions": STACK, "devices": "0", **override})
                        path.write_text(json.dumps(data))
                    failed = subprocess.run(
                        [
                            sys.executable,
                            CLI,
                            "fit",
                            root,
                            "--output",
                            root / "bad.json",
                        ],
                        check=False,
                        capture_output=True,
                        text=True,
                    )
                    self.assertNotEqual(failed.returncode, 0)
                    self.assertFalse((root / "bad.json").exists())

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy required")
    def test_fit_rechecks_execution_evidence_before_calibration(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root = Path(tmp)
            group = self.write_calibration(root, "online", 2.0)
            (root / "plan.json").write_text(json.dumps({"groups": [group]}))
            path = root / "ti2v-mxfp4-online-1p/calibration/1-off/result.json"
            data = json.loads(path.read_text())
            data["evidence"]["ranks"][0]["rows"][0]["methods"] = [
                "UnquantizedLinearMethod"
            ]
            path.write_text(json.dumps(data))
            failed = subprocess.run(
                [sys.executable, CLI, "fit", root, "--output", root / "bad.json"],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("证据", failed.stderr)
            self.assertFalse((root / "bad.json").exists())

    def test_runtime_requires_matching_profile_and_independent_validation_inputs(self):
        params = {
            "coefficients": [0, 0, 0, 1, 0],
            "teacache_thresh": 0.1,
            "start_skipping": 5,
            "end_skipping": 15,
            "use_ret_steps": False,
        }
        profile = {
            "model_path": "/weights/online",
            "settings": {
                k: v for k, v in self.sample.items() if k not in ("prompt", "seed")
            },
            "parameters": params,
            "versions": STACK,
        }
        data = {
            "task": "ti2v",
            "inputs": tea.CALIBRATION_INPUTS,
            "profiles": {"mxfp4/online": profile},
        }
        module = "sglang.multimodal_gen.configs.sample.teacache"
        with (
            tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp,
            patch.dict(
                sys.modules, {module: SimpleNamespace(TeaCacheParams=SimpleNamespace)}
            ),
        ):
            path = Path(tmp) / "profiles.json"

            def load(
                precision="mxfp4",
                source="online",
                model_path="/weights/online",
                versions=None,
                **kwargs,
            ):
                return tea.teacache_args(
                    path,
                    precision,
                    source,
                    {**self.sample, **kwargs},
                    model_path=model_path,
                    versions=versions,
                )

            with self.assertRaisesRegex(ValueError, "校准"):
                load()
            path.write_text(json.dumps(data))
            actual = load()
            self.assertEqual(vars(actual["teacache_params"]), params)
            self.assertTrue(actual["enable_teacache"])
            self.assertFalse(actual["enable_cache_dit"])
            parallel = dict(STACK, hardware=["Ascend 950DT"] * 2)
            self.assertTrue(load(versions=parallel)["enable_teacache"])
            for field in ("CANN_VERSION", "SGLANG_REV", "sglang", "torch", "torch-npu"):
                changed = {**parallel, field: "other"}
                with self.subTest(field=field), self.assertRaises(ValueError):
                    load(versions=changed)
            with self.assertRaises(ValueError):
                load(versions=dict(parallel, hardware=["Ascend950DT", "Ascend910B"]))
            for override in (
                {"precision": "mxfp8"},
                {"source": "offline"},
                {"model_path": "/weights/other"},
                {"num_inference_steps": 40},
                {"seed": tea.CALIBRATION_INPUTS[0][1]},
                {"prompt": tea.CALIBRATION_INPUTS[0][0]},
            ):
                with self.subTest(override=override), self.assertRaises(ValueError):
                    load(**override)
            params["teacache_thresh"] = 0
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load()
