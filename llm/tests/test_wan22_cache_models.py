"""Public plan and fixed I2V input contracts for the Wan2.2 acceptance matrix."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

NPU = Path(__file__).resolve().parents[2] / "diffusion/npu"


def preview(*args, **env):
    return subprocess.run(
        [sys.executable, str(NPU / "wan22_cache.py"), "plan", *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
        env={**os.environ, **env},
    )


class WanModelTests(unittest.TestCase):
    def test_eight_card_precision_selection_leaves_only_the_requested_loads(self):
        options = ["--tasks", "t2v", "i2v", "--devices", *"01234567"]
        for precision, sources in (
            ("bf16", {"bf16"}),
            ("mxfp8", {"online", "offline"}),
        ):
            result = preview(*options, "--only", precision)
            self.assertEqual(result.returncode, 0, result.stderr)
            plan = json.loads(result.stdout)
            self.assertEqual(plan["only"], precision)
            self.assertEqual(plan["generations"], 18)
            self.assertEqual({g["source"] for g in plan["groups"]}, sources)
            self.assertEqual(
                [(g["task"], g["phase"], g["precision"]) for g in plan["groups"]],
                [
                    (t, p, precision)
                    for t in ("t2v", "i2v")
                    for p in ("probe", "timing")
                ],
            )
        self.assertEqual(preview("--tasks", "t2v", "--only", "mxfp8").returncode, 2)
        self.assertEqual(
            preview(*options, "--only", "bf16", "--precision", "mxfp8").returncode, 2
        )

    def test_eight_devices_select_only_sp4_cfg2_for_both_experts(self):
        devices = ["7", "6", "5", "4", "3", "2", "1", "0"]
        result = preview("--tasks", "t2v", "i2v", "--devices", *devices)
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual((len(plan["groups"]), plan["generations"]), (8, 36))
        for group in plan["groups"]:
            server = group["server"]
            self.assertEqual(group["devices"], "7,6,5,4,3,2,1,0")
            self.assertEqual((group["cards"], server["num_gpus"]), (8, 8))
            self.assertEqual(
                (server["sp_degree"], server["cfg_parallel_degree"]), (4, 2)
            )
            self.assertFalse(server["use_fsdp_inference"])
            self.assertFalse(server["dit_layerwise_offload"])
            self.assertEqual(server["dit_cpu_offload"], group["precision"] == "bf16")
            self.assertTrue(server["text_encoder_cpu_offload"])
            self.assertTrue(server["vae_cpu_offload"])
        for task, ids in (("ti2v", devices), ("i2v", devices[:-1])):
            self.assertEqual(preview("--tasks", task, "--devices", *ids).returncode, 2)

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "I2V input requires Pillow")
    def test_all_i2v_sessions_share_the_saved_image_before_the_first_model_load(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
            root = Path(temporary).resolve()
            out = root / "run"
            offline = root / "offline"
            offline.mkdir()
            (offline / "quant_model_description.json").write_text("{}")
            package = root / "sglang"
            package.mkdir()
            (package / "__init__.py").write_text(
                "raise SystemExit('stop before NPU')\n"
            )
            result = subprocess.run(
                [
                    sys.executable,
                    str(NPU / "wan22_cache.py"),
                    "run",
                    str(out),
                    "--tasks",
                    "i2v",
                    "--devices",
                    "4",
                    "6",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
                env=dict(
                    os.environ,
                    PYTHONPATH=str(root),
                    I2V_MODEL_PATH=str(root),
                    I2V_MXFP8_MODEL_PATH=str(offline),
                ),
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue((out / "input.png").is_file(), result.stderr)
            groups = json.loads((out / "plan.json").read_text())["groups"]
            self.assertEqual(len(groups), 8)
            for group in groups:
                self.assertEqual(group["sample"]["image_path"], str(out / "input.png"))
            self.assertIn(
                "stop before NPU", (out / "i2v-bf16-bf16-1p/probe/run.log").read_text()
            )

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "I2V input requires Pillow")
    def test_i2v_rechecks_pixels_even_after_the_results_move(self):
        from PIL import Image

        sys.path.insert(0, str(NPU))
        try:
            from wan22_cache_image import prepare_input, verify_input
        finally:
            sys.path.pop(0)

        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory) / "evidence"
            root.mkdir()
            prepare_input(root)
            with self.assertRaises(FileExistsError):
                prepare_input(root)
            root = root.rename(root.with_name("moved"))
            verify_input(root)
            path = root / "input.png"
            with Image.open(path) as image:
                self.assertEqual(image.size, (1280, 720))
                self.assertEqual(image.getpixel((0, 0)), (0, 0, 0))
                image.putpixel((0, 0), (255, 0, 0))
                image.save(path)
            with self.assertRaisesRegex(ValueError, "input.png"):
                verify_input(root)

    def test_unsupported_combinations_are_rejected_before_run(self):
        for options in (
            ["t2v", "--calibration"],
            ["ti2v", "i2v", "--calibration"],
            ["i2v", "--profiles", "fitted.json"],
            ["t2v", "ti2v", "--tea-only", "--profiles", "fitted.json"],
            ["i2v", "--source", "online"],
            ["t2v", "--precision", "mxfp4"],
            ["ti2v", "ti2v"],
        ):
            with self.subTest(options=options):
                result = preview("--tasks", *options)
                self.assertEqual(result.returncode, 2, result.stderr)

    def test_three_models_use_separate_baselines_and_only_calibrated_tea(self):
        result = preview(
            "--tasks",
            "ti2v",
            "t2v",
            "i2v",
            "--profiles",
            "profiles.json",
            T2V_MODEL_PATH="/weights/t2v",
            I2V_MODEL_PATH="/weights/i2v",
            I2V_MXFP8_MODEL_PATH="/weights/i2v-quant",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan["generations"], 212)
        self.assertEqual(len(plan["groups"]), 36)
        by_task = {}
        for group in plan["groups"]:
            task = group["task"]
            by_task.setdefault(task, set()).add(
                (group["precision"], group["source"], group["cards"])
            )
            self.assertEqual(group["server"]["cfg_parallel_degree"], group["cards"])
            modes = {req["cache"] for req in group["requests"]}
            if task == "ti2v":
                self.assertEqual(modes, {"off", "cache_dit", "teacache"})
                continue
            self.assertIsNone(group["profiles"])
            self.assertEqual(modes, {"off", "cache_dit"})
            sample = group["sample"]
            self.assertEqual(
                (sample["height"], sample["width"], sample["num_frames"]),
                (720, 1280, 81),
            )
            self.assertEqual(sample["num_inference_steps"], 40)
            guidance = sample["guidance_scale"], sample["guidance_scale_2"]
            if task == "t2v":
                self.assertNotIn("image_path", sample)
                self.assertEqual(guidance, (4, 3))
                self.assertEqual(group["server"]["model_path"], "/weights/t2v")
            else:
                self.assertEqual(Path(sample["image_path"]).name, "input.png")
                self.assertEqual(guidance, (3.5, 3.5))
                self.assertNotIn("quantization", group["server"])
                expected = (
                    "/weights/i2v-quant"
                    if group["source"] == "offline"
                    else "/weights/i2v"
                )
                self.assertEqual(group["server"]["model_path"], expected)
        self.assertEqual(len(by_task["ti2v"]), 10)
        for task, source in (("t2v", "online"), ("i2v", "offline")):
            self.assertEqual(
                by_task[task],
                {
                    ("bf16", "bf16", 1),
                    ("bf16", "bf16", 2),
                    ("mxfp8", source, 1),
                    ("mxfp8", source, 2),
                },
            )
