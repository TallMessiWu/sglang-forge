"""Exercise the server launcher against the public DiffGenerator interface."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

NPU = Path(__file__).resolve().parents[2] / "diffusion/npu"
LAUNCH = NPU / "wan22_usp.sh"
REPORT = NPU / "wan22_usp.py"


class WanTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = self.root / "model path"
        self.model.mkdir()
        for name in ("npu-smi", "sleep"):
            script = self.root / name
            script.write_text("#!/bin/sh\nexit 0\n")
            script.chmod(0o755)
        python = self.root / "python3"
        python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        python.chmod(0o755)
        package = self.root / "sglang"
        package.mkdir()
        (package / "__init__.py").touch()
        (package / "multimodal_gen.py").write_text("""
import json, os

class DiffGenerator:
    @classmethod
    def from_pretrained(cls, **kwargs):
        instance = cls()
        instance.options = kwargs
        return instance

    def generate(self, sampling_params_kwargs):
        with open('call.json', 'w') as f:
            json.dump([self.options, sampling_params_kwargs, os.environ['ASCEND_RT_VISIBLE_DEVICES']], f)
        if not os.getenv("SAMPLE"):
            raise SystemExit(73)  # stop at the device boundary
        from types import SimpleNamespace
        import numpy as np
        print("USP backend=mindiesd precision=mxfp8 comm_dtype=none qkv_shape=1x5376x40x128 reason=none")
        return SimpleNamespace(
            frames=np.zeros((81, 512, 1024, 3), dtype=np.uint8),
            metrics=dict(stages={"DenoisingStage": 15, "Decode": 4}, denoising_stages=["DenoisingStage"],
                         warmup_failed=os.getenv("SAMPLE") == "cold", total_duration_ms=25),
        )

    def shutdown(self):
        pass
""")

    def launch(self, *args, **overrides):
        env = {
            "PATH": f"{self.root}:{os.environ['PATH']}",
            "PYTHONPATH": str(self.root),
            "MODEL_PATH": str(self.model),
            "HOME": str(self.root),
        }
        return subprocess.run(
            [str(LAUNCH), *args],
            cwd=self.root,
            check=False,
            env=env | overrides,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=15,
        )

    def call(self, *args, **overrides):
        result = self.launch(*args, **overrides)
        self.assertEqual(result.returncode, 73, result.stdout)
        return json.loads((self.root / "call.json").read_text())

    def test_t2v_baseline(self):
        server, sample, devices = self.call("t2v", "baseline", "2", "3", "4", "5")
        self.assertEqual(devices, "2,3,4,5")
        self.assertEqual(server["model_path"], str(self.model))
        self.assertEqual(server["quantization"], "mxfp8")
        self.assertEqual(server["attention_backend"], "fa")
        self.assertEqual(server["attention_backend_config"], {"precision": "mxfp8"})
        self.assertEqual(server["num_gpus"], 4)
        self.assertEqual(server["ulysses_degree"], 4)
        self.assertEqual(server["cfg_parallel_degree"], 1)
        self.assertEqual(server["warmup_mode"], "request")
        self.assertEqual(server["warmup_steps"], 4)
        self.assertEqual((sample["height"], sample["width"]), (704, 1280))
        self.assertEqual((sample["num_frames"], sample["seed"]), (81, 42))
        self.assertEqual(sample["num_inference_steps"], 10)
        self.assertFalse(sample["adjust_frames"])
        self.assertNotIn("image_path", sample)
        self.assertIn("cats", sample["prompt"])

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow required for I2V")
    def test_fixed_i2v_and_isolated_branches(self):
        from PIL import Image

        (self.model / "quant_model_description.json").write_text("{}")
        configs = []
        for variant in ("B", "A", "A"):
            server, sample, _ = self.call("i2v", variant, *"01234567", ALIGNED="1")
            self.assertNotIn("quantization", server)
            self.assertEqual(server["ulysses_degree"], 8)
            self.assertIn("blinks", sample["prompt"])
            self.assertEqual(
                server["attention_backend_config"],
                {"precision": "mxfp8", "comm_dtype": "mxfp8"},
            )
            path = Path(sample.pop("image_path"))
            self.assertEqual(path.parent.parent.name, variant)
            with Image.open(path) as image:
                self.assertEqual(image.size, (1024, 512))
            self.assertEqual((sample["width"], sample["height"]), (1024, 512))
            configs.append((server, sample, path.read_bytes()))
        self.assertEqual(configs[0], configs[1])
        root = self.root / "outputs_wan22_usp/i2v"
        self.assertEqual(len(list(root.glob("*/*/run.log"))), 3)

    def test_compute_and_wire_independent_from_weights(self):
        for precision, comm in (
            ("fp8", "fp8_e4m3"),
            ("bf16", "none"),
            ("mxfp8", "mxfp8"),
        ):
            server, _, _ = self.call(
                "ti2v",
                "control",
                "0",
                "1",
                WEIGHTS="bf16",
                PRECISION=precision,
                COMM_DTYPE=comm,
            )
            self.assertNotIn("quantization", server)
            self.assertEqual(server["ulysses_degree"], 2)
            config = server["attention_backend_config"]
            self.assertEqual(config["precision"], precision)
            self.assertEqual(config.get("comm_dtype", "none"), comm)

    def test_invalid_experiment_never_launches(self):
        for args, overrides in [
            (["t2v", "B", "0", "1"], {"COMM_DTYPE": "none"}),
            (["t2v", "baseline", "0", "1"], {"WEIGHTS": "offline"}),
            (["t2v", "control", "0", "1"], {"PRECISION": "bad"}),
            (["i2v", "A", "0", "1", "2"], {}),
        ]:
            result = self.launch(*args, **overrides)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((self.root / "call.json").exists())

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy required for frames")
    def test_raw_output_and_warmup_failure(self):
        import numpy as np

        for mode in ("ok", "cold"):
            result = self.launch("t2v", "baseline", "0", "1", ALIGNED="1", SAMPLE=mode)
            self.assertEqual(result.returncode == 0, mode == "ok", result.stdout)
        (out,) = list(self.root.glob("outputs_wan22_usp/t2v/baseline/*/result.json"))
        data = json.loads(out.read_text())
        self.assertEqual(data["timing_ms"], {"denoise": 15, "e2e": 25})
        self.assertIn("sglang", data["versions"])
        self.assertIn("mindiesd", data["versions"])
        frames: np.ndarray = np.load(out.with_name("frames.npy"), mmap_mode="r")
        self.assertEqual(frames.shape, (81, 512, 1024, 3))


class SummaryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def fixture(self, name, denoise, e2e, log, variant="B", seed=42):
        out = self.root / name
        out.mkdir()
        result = {
            "variant": variant,
            "devices": "0,1",
            "task": "t2v",
            "weights": "online",
            "server": {
                "model_path": "wan",
                "attention_backend_config": {
                    "precision": "mxfp8",
                    "comm_dtype": "none" if variant == "baseline" else "mxfp8",
                },
            },
            "sample": {"seed": seed},
            "versions": {"mindiesd": variant, "sglang": "v1"},
            "timing_ms": {"denoise": denoise, "e2e": e2e},
        }
        (out / "result.json").write_text(json.dumps(result))
        (out / "run.log").write_text(log)
        return out

    def report(self, *paths):
        return subprocess.run(
            [sys.executable, str(REPORT), "summary", *paths],
            text=True,
            capture_output=True,
            check=False,
            timeout=15,
        )

    def test_summary_keeps_unknown_and_fallback_separate(self):
        hit = "USP backend=mindiesd precision=mxfp8 comm_dtype=mxfp8 qkv_shape=1x128x40x128 reason=none"
        fallback = "[rank0] USP backend=sglang precision=mxfp8 comm_dtype=none qkv_shape=1x128x40x128 reason=old_version"
        runs = [
            self.fixture("one", 9, 12, "[rank0] " + hit),
            self.fixture("two", 11, 20, "[rank1] " + hit),
            self.fixture("three", 4, 33, fallback),
            self.fixture("four", 8, 14, "Using Ascend FA: provider=mindiesd"),
        ]
        result = self.report(*runs)
        self.assertEqual(result.returncode, 0, result.stderr)
        groups = json.loads(result.stdout)
        self.assertEqual(len(groups), 3)
        self.assertEqual(
            groups[0]["timing_ms"]["denoise"], {"median": 10, "min": 9, "max": 11}
        )
        self.assertEqual(groups[0]["timing_ms"]["e2e"]["median"], 16)
        self.assertIn("reason=old_version", groups[1]["observed"][0])
        self.assertEqual(groups[2]["observed"], ["unknown"])

    def test_mixed_settings_rejected(self):
        first = self.fixture("one", 9, 12, "")
        second = self.fixture("two", 9, 12, "", seed=43)
        self.assertNotEqual(self.report(first, second).returncode, 0)

    @unittest.skipUnless(
        importlib.util.find_spec("skimage"), "scikit-image required for SSIM"
    )
    def test_rgb_difference_in_last_frame(self):
        import numpy as np

        baseline = self.fixture("base", 9, 15, "", variant="baseline")
        same = self.fixture("same", 9, 12, "")
        different = self.fixture("changed", 8, 12, "")
        frames: np.ndarray = np.zeros((2, 8, 8, 3), dtype=np.uint8)
        for path in (baseline, same):
            np.save(path / "frames.npy", frames)
        frames[-1] = 255
        np.save(different / "frames.npy", frames)
        result = self.report("--reference", baseline, same, different)
        self.assertEqual(result.returncode, 0, result.stderr)
        first, last = json.loads(result.stdout)[0]["runs"]
        self.assertEqual(first["pixels"], {"PSNR": "inf", "SSIM": 1, "MaxDiff": 0})
        self.assertEqual(last["pixels"]["MaxDiff"], 255)
        self.assertAlmostEqual(last["pixels"]["PSNR"], 3.0103, places=4)
        self.assertAlmostEqual(last["pixels"]["SSIM"], 0.50005, places=5)
        np.save(different / "frames.npy", frames[:1])
        self.assertNotEqual(
            self.report("--reference", baseline, different).returncode, 0
        )
