"""Exercise the Wan2.2 cache launcher without requiring an NPU installation."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

CLI = Path(__file__).resolve().parents[2] / "diffusion/npu/wan22_cache.py"


def cli(*args, **env):
    return subprocess.run(
        [sys.executable, str(CLI), *args],
        text=True,
        capture_output=True,
        timeout=15,
        env={**os.environ, **env},
        check=False,
    )


class CachePlanTests(unittest.TestCase):
    def test_timeout_keeps_isolated_log_and_never_reuses_partial_session(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
            root = Path(temporary)
            output = root / "results"
            package = root / "sglang"
            package.mkdir()
            (package / "__init__.py").write_text("""
import json, os, time
print(json.dumps({k: os.environ.get(k) for k in (
    "ASCEND_RT_VISIBLE_DEVICES", "TMPDIR", "SGLANG_CACHE_DIT_ENABLED",
    "SGLANG_CACHE_DIT_SECONDARY_RDT")}), flush=True)
time.sleep(60)
""")
            args = (
                "run",
                str(output),
                "--timeout",
                "1",
                "--source",
                "online",
                "--devices",
                "5",
                "3",
            )
            env = {
                "PYTHONPATH": str(root),
                "TI2V_MODEL_PATH": str(root),
                "SGLANG_CACHE_DIT_ENABLED": "1",
                "SGLANG_CACHE_DIT_SECONDARY_RDT": "42",
            }
            result = cli(*args, **env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("超时", result.stderr)
            session = output / "ti2v-bf16-bf16-1p/probe"
            log = (session / "run.log").read_text()
            observed = json.loads(log.splitlines()[-1])
            self.assertEqual(observed["ASCEND_RT_VISIBLE_DEVICES"], "5")
            self.assertEqual(observed["TMPDIR"], str(session.resolve() / "tmp"))
            self.assertEqual(observed["SGLANG_CACHE_DIT_ENABLED"], "0")
            self.assertIsNone(observed["SGLANG_CACHE_DIT_SECONDARY_RDT"])
            self.assertFalse(list(output.rglob("result.json")))
            self.assertNotEqual(cli(*args, **env).returncode, 0)
            self.assertEqual((session / "run.log").read_text(), log)

    def test_launch_requires_reserved_devices_and_preflights_all_weight_sources(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
            root = Path(temporary)
            output = root / "results"
            for action in ("run", "calibrate"):
                result = cli(action, str(output), "--precision", "mxfp8")
                self.assertIn("--devices", result.stderr)
                self.assertFalse(output.exists())
                result = cli(
                    action,
                    str(output),
                    "--devices",
                    "6",
                    "--precision",
                    "mxfp8",
                    TI2V_MODEL_PATH=str(root),
                    TI2V_MXFP8_MODEL_PATH=str(root),
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("quant_model_description.json", result.stderr)
                self.assertFalse(output.exists())

    def test_invalid_requests_are_rejected_before_launch(self):
        for options in (
            ["--devices", "2", "2"],
            ["--devices", "-1"],
            ["--devices", "0", "1", "2"],
            ["--precision", "mxfp8", "mxfp8"],
            ["--rdt", "nan"],
            ["--repeat", "0"],
            ["--tea-only"],
            ["--calibration", "--profiles", "fitted.json"],
        ):
            with self.subTest(options=options):
                self.assertNotEqual(cli("plan", *options).returncode, 0)

    def test_tea_calibration_is_serial_and_validation_uses_distinct_cache_modes(self):
        calibration = cli("plan", "--calibration")
        self.assertEqual(calibration.returncode, 0, calibration.stderr)
        groups = json.loads(calibration.stdout)["groups"]
        self.assertEqual(len(groups), 5)
        for group in groups:
            self.assertEqual(group["phase"], "calibration")
            self.assertEqual(group["cards"], 1)
            self.assertTrue(all(r["cache"] == "off" for r in group["requests"]))
            self.assertGreater(len(group["requests"]), 1)
        tea = cli("plan", "--profiles", "fitted.json", "--tea-only")
        self.assertEqual(tea.returncode, 0, tea.stderr)
        for group in json.loads(tea.stdout)["groups"]:
            self.assertEqual(
                {r["cache"] for r in group["requests"]}, {"off", "teacache"}
            )
            self.assertEqual(group["sample"], groups[0]["sample"])
        combined = cli("plan", "--profiles", "fitted.json", "--precision", "mxfp4")
        self.assertEqual(combined.returncode, 0, combined.stderr)
        for group in json.loads(combined.stdout)["groups"]:
            if group["source"] == "online":
                self.assertEqual(group["server"]["quantization"], "mxfp4_npu")
            if group["phase"] == "probe":
                self.assertEqual(
                    [r["cache"] for r in group["requests"]],
                    ["off", "cache_dit", "off", "teacache", "off"],
                )
                self.assertEqual(
                    [r["trial"] for r in group["requests"]], [1, 1, 2, 1, 3]
                )

    def test_mxfp8_uses_the_same_text_for_bf16_both_sources_and_both_cfg_modes(self):
        result = cli("plan", "--precision", "mxfp8", "--devices", "3", "1")
        self.assertEqual(result.returncode, 0, result.stderr)
        groups = json.loads(result.stdout)["groups"]
        self.assertCountEqual(
            [(g["source"], g["cards"], g["phase"]) for g in groups],
            [
                (s, c, p)
                for s in ("bf16", "online", "offline")
                for c in (1, 2)
                for p in ("probe", "timing")
            ],
        )
        sample = groups[0]["sample"]
        self.assertNotIn("image_path", sample)
        self.assertTrue(sample["negative_prompt"])
        self.assertGreater(sample["guidance_scale"], 1)
        self.assertEqual(sample["cfg_gate_step"], 1.0)
        for group in groups:
            self.assertEqual(group["sample"], sample)
            server = group["server"]
            self.assertEqual(server["attention_backend_config"], {"precision": "bf16"})
            self.assertEqual(server["tp_size"], 1)
            self.assertEqual(server["sp_degree"], 1)
            self.assertEqual(server["performance_mode"], "manual")
            self.assertFalse(server["dit_layerwise_offload"])
            self.assertFalse(server["use_fsdp_inference"])
            self.assertFalse(server["enable_breakable_cuda_graph"])
            self.assertFalse(server["enable_torch_compile"])
            self.assertEqual(server["cfg_parallel_degree"], group["cards"])
            self.assertEqual(server["num_gpus"], group["cards"])
            self.assertEqual(group["devices"], "3" if group["cards"] == 1 else "3,1")
            if group["source"] == "online":
                self.assertEqual(server["quantization"], "mxfp8")
                self.assertEqual(
                    server["model_path"], groups[0]["server"]["model_path"]
                )
            else:
                self.assertNotIn("quantization", server)
            caches = [r["cache"] for r in group["requests"]]
            if group["phase"] == "probe":
                self.assertEqual(caches, ["off", "cache_dit", "off"])
            else:
                self.assertCountEqual(caches, ["off", "cache_dit"] * 3)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "RGB capture requires NumPy")
class CacheWorkerTests(unittest.TestCase):
    def test_same_generator_handles_interleaved_requests_with_independent_rgb(self):
        import numpy as np

        sys.path.insert(0, str(CLI.parent))
        try:
            from wan22_cache_worker import capture
        finally:
            sys.path.pop(0)

        temporary = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(temporary.cleanup)
        session = Path(temporary.name).resolve()
        result = cli("plan", "--repeat", "2", "--rdt", "0.4")
        group = next(
            g
            for g in json.loads(result.stdout)["groups"]
            if g["phase"] == "timing" and g["source"] == "online"
        )
        group["sample"].update(num_frames=5, width=8, height=8)
        calls = []

        def generate(sampling_params_kwargs):
            sample = sampling_params_kwargs
            calls.append(sample)
            if len(calls) > 1:
                out = Path((session / "current").read_text().strip())
                (out / "rank-0.json").write_text(
                    json.dumps({"rank": 0, "peak_mb": 128, "denoise_ms": 17})
                )
            return SimpleNamespace(
                frames=np.full((5, 8, 8, 3), len(calls), dtype=np.uint8),
                metrics={
                    "stages": {"DenoisingStage": 15},
                    "total_duration_ms": 20,
                    "warmup_failed": False,
                    "steps": [1] * sample["num_inference_steps"],
                },
            )

        capture(session, group, SimpleNamespace(generate=generate), {"sglang": "test"})
        self.assertEqual(
            [s["enable_cache_dit"] for s in calls], [False, False, True, False, True]
        )
        self.assertEqual(calls[0]["num_inference_steps"], 4)
        self.assertFalse(any(s["enable_teacache"] for s in calls))
        self.assertNotIn("cache_dit_params", calls[3])
        self.assertEqual(calls[2]["cache_dit_params"], {"residual_diff_threshold": 0.4})
        self.assertEqual(calls[1], calls[3])
        for i, label in enumerate(["1-off", "1-cache_dit", "2-off", "2-cache_dit"], 2):
            folder = session / label
            self.assertEqual(np.load(folder / "frames.npy")[0, 0, 0, 0], i)
            record = json.loads((folder / "result.json").read_text())
            self.assertEqual(record["sample"], calls[i - 1])
            self.assertEqual(record["evidence"]["peak_mb"], 128)
            self.assertEqual(record["timing_ms"], {"denoise": 15, "e2e": 20})
