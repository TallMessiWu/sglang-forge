"""Public Wan2.2 acceptance CLI, evidence validation and algorithm choice."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

NPU = Path(__file__).resolve().parents[2] / "diffusion/npu"
CLI = NPU / "wan22_usp_accept.py"


class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def command(self, *args, **env):
        return subprocess.run(
            [sys.executable, str(CLI), *args],
            cwd=self.root,
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
            env=os.environ | env,
        )

    def test_plan_covers_both_sizes_in_order_on_explicit_devices(self):
        devices = ["9", "8", "7", "6", "5", "4", "3", "2"]
        result = self.command("run", "B", "--devices", *devices, "--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        runs = json.loads(result.stdout)
        self.assertEqual(len(runs), 42)
        self.assertEqual({row["variant"] for row in runs}, {"B"})
        self.assertEqual(runs[0]["devices"], ["9", "8"])
        self.assertEqual(runs[-1]["devices"], devices)
        self.assertEqual(
            [run["task"] for run in runs], ["ti2v"] * 18 + ["t2v"] * 12 + ["i2v"] * 12
        )
        self.assertEqual(sum(run["aligned"] for run in runs), 21)
        self.assertFalse((self.root / "outputs_usp55").exists())
        result = self.command(
            "run", "A", "--devices", *devices, "--dry-run", "--a14b-2"
        )
        self.assertEqual(len(json.loads(result.stdout)), 54)
        self.assertNotEqual(
            self.command("run", "B", "--devices", "1", "1", "--dry-run").returncode, 0
        )

    def test_build_guard_and_retry_preserve_failed_attempts(self):
        bash = self.root / "bash"
        bash.write_text("""#!/bin/sh
echo "$* $MODEL_PATH $WEIGHTS $ALIGNED" >> calls
echo "retained" > "$WAN22_TRIAL_DIR/run.log"
exit 12
""")
        bash.chmod(0o755)
        env = {
            "PATH": f"{self.root}:{os.environ['PATH']}",
            "SGLANG_REV": "039bf9c49b7",
            "MINDIESD_REV": "44aaa89",
            "CANN_VERSION": "test",
            "TI2V_MODEL_PATH": "/test/weights",
        }
        args = ["--devices", *"76543210"]
        self.assertNotEqual(self.command("run", "A", *args, **env).returncode, 0)
        self.assertFalse((self.root / "calls").exists())
        for _ in range(2):
            result = self.command("run", "B", *args, **env)
            self.assertNotEqual(result.returncode, 0)
        calls = (self.root / "calls").read_text().splitlines()
        self.assertEqual(len(calls), 2)
        self.assertIn("ti2v B 7 6 /test/weights online 0", calls[0])
        self.assertEqual(len(list(self.root.rglob("run.log"))), 2)

    def test_resume_skips_completed_trials_and_rejects_changed_plan(self):
        bash = self.root / "bash"
        bash.write_text("""#!/bin/sh
echo "$*" >> calls
echo "{}" > "$WAN22_TRIAL_DIR/result.json"
""")
        bash.chmod(0o755)
        env = {
            "PATH": f"{self.root}:{os.environ['PATH']}",
            "SGLANG_REV": "039bf9c49b7",
            "MINDIESD_REV": "161f821",
            "CANN_VERSION": "test",
        }
        args = ["run", "baseline", "--devices", *"76543210"]
        for _ in range(2):
            result = self.command(*args, **env)
            self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotEqual(self.command(*args, "--repeat", "4", **env).returncode, 0)
        self.assertEqual(len((self.root / "calls").read_text().splitlines()), 42)

    def test_legacy_uses_the_same_compute_and_does_not_invoke_cleaner(self):
        model = self.root / "weights"
        model.mkdir()
        python = self.root / "python3"
        python.write_text('#!/bin/sh\necho "$@"\n')
        python.chmod(0o755)
        smi = self.root / "npu-smi"
        smi.write_text("#!/bin/sh\ntouch cleaned\nexit 1\n")
        smi.chmod(0o755)
        env = dict(
            os.environ,
            PATH=f"{self.root}:{os.environ['PATH']}",
            MODEL_PATH=str(model),
            WAN22_TRIAL_DIR=str(self.root),
            WEIGHTS="online",
            PRECISION="mxfp8",
            COMM_DTYPE="none",
        )
        result = subprocess.run(
            ["bash", str(NPU / "wan22_usp.sh"), "t2v", "legacy", "7", "5"],
            cwd=self.root,
            check=False,
            env=env,
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("t2v legacy online mxfp8 none 0", result.stdout)
        self.assertFalse((self.root / "cleaned").exists())

    def test_incomplete_evidence_never_chooses(self):
        results = self.root / "outputs_usp55"
        results.mkdir()
        (results / "plan.json").write_text(
            json.dumps(
                {
                    "devices": list(range(8)),
                    "repeat": 3,
                    "a14b_2": False,
                    "paths": {task: "" for task in ("ti2v", "t2v", "i2v")},
                }
            )
        )
        usp = self.root / "outputs_mindie_usp"
        usp.mkdir()
        (usp / "summary.json").write_text(
            '{"schema": 1, "complete": true, "cases": []}'
        )
        result = self.command("report")
        self.assertNotEqual(result.returncode, 0)
        data = json.loads((results / "summary.json").read_text())
        self.assertEqual(data["decision"]["status"], "pending")
        self.assertFalse(data["complete"])
        self.assertFalse(data["usp"]["verified"])
        self.assertEqual(len(data["cases"]), 14)

    def test_fallback_lossy_mixed_and_unknown_logs_excluded(self):
        root = self.root / "outputs_usp55"
        root.mkdir()
        (root / "plan.json").write_text(
            json.dumps(
                {
                    "devices": list(range(8)),
                    "repeat": 3,
                    "a14b_2": False,
                    "paths": {task: "" for task in ("ti2v", "t2v", "i2v")},
                }
            )
        )
        prefix = "USP backend=mindiesd precision=mxfp8 comm_dtype=mxfp8 qkv_shape=1x9240x24x128 reason="
        for index, log in enumerate(
            [
                prefix + "reuse_unavailable exchange=dequant",
                prefix + "none exchange=reuse algorithm=A",
                "Using Ascend FA: provider=mindiesd",
            ],
            1,
        ):
            path = root / "B" / "ti2v-2p-standard" / str(index) / "attempt-one"
            path.mkdir(parents=True)
            (path / "completed").touch()
            (path / "run.log").write_text(log)
            (path / "result.json").write_text("{}")
        result = self.command("report")
        self.assertEqual(result.returncode, 1, result.stderr)
        row = json.loads((root / "summary.json").read_text())["cases"][0]
        self.assertFalse(row["runs"]["B"])
        self.assertEqual(
            {entry["reason"] for entry in row["excluded"] if entry["variant"] == "B"},
            {"dequant", "mismatch", "unknown"},
        )


class DecisionTests(unittest.TestCase):
    def test_choose_only_consistent_wins_after_accuracy_and_default_path_checks(self):
        sys.path.insert(0, str(NPU))
        try:
            from wan22_usp_accept import choose
        finally:
            sys.path.remove(str(NPU))

        def case(name, a, b, default=100):
            timing = {
                tag: {"e2e": {"min": ms - 1, "median": ms, "max": ms + 1}}
                for tag, ms in (
                    ("A", a),
                    ("B", b),
                    ("legacy", default),
                    ("baseline", 100),
                )
            }
            return {"case": name, "timing_ms": timing, "exact": True, "excluded": []}

        names = [
            f"{model}-{cards}p-standard" for model in ("t2v", "i2v") for cards in (4, 8)
        ]
        rows = [case(name, 88, 89) for name in names]
        self.assertEqual(choose(rows, False)["status"], "pending")
        self.assertEqual(choose(rows, True)["winner"], "B")
        self.assertEqual(
            choose([case(name, 80, 89) for name in names], True)["winner"], "A"
        )
        self.assertEqual(
            choose([case(name, 102, 100) for name in names], True)["winner"], "baseline"
        )
        self.assertEqual(
            choose([case(name, 99, 100) for name in names], True)["status"],
            "inconclusive",
        )
        partial = [case(name, 101, 100) for name in names]
        partial[1] = case(names[1], 97, 101)
        self.assertEqual(choose(partial, True)["scope"], [names[1]])
        rows[0] = case(names[0], 75, 80, 90)
        self.assertEqual(choose(rows, True)["status"], "review_default")
        rows[0] = case(names[0], 75, 80)
        rows[0]["exact"] = False
        self.assertEqual(choose(rows, True)["status"], "pixel_mismatch")
        rows[0]["excluded"].append({"reason": "fallback"})
        self.assertEqual(choose(rows, True)["status"], "pending")

    def test_claimed_hits_need_matching_build_hardware_and_warmup(self):
        sys.path.insert(0, str(NPU))
        try:
            from wan22_usp_accept import verify
        finally:
            sys.path.remove(str(NPU))

        data: dict = {"evidence": "mock"}
        with self.assertRaisesRegex(ValueError, "npu"):
            verify(data, "A", "ti2v", [7, 6], False)
        data.update(
            evidence="npu",
            build="A",
            hardware=["Ascend950DT"] * 2,
            versions={
                "MINDIESD_REV": "44aaa89",
                "SGLANG_REV": "039bf9c",
                "CANN_VERSION": "1",
            },
        )
        with self.assertRaisesRegex(ValueError, "MINDIESD_REV"):
            verify(data, "A", "ti2v", [7, 6], False)
        data["versions"].update(
            MINDIESD_REV="8d76770",
            torch="1",
            sglang="1",
            mindiesd="1",
            **{"torch-npu": "1"},
        )
        data.update(
            devices="7,6",
            task="ti2v",
            variant="A",
            weights="online",
            server={
                "model_path": "weights",
                "num_gpus": 2,
                "ulysses_degree": 2,
                "cfg_parallel_degree": 1,
                "attention_backend": "fa",
                "attention_backend_config": {
                    "precision": "mxfp8",
                    "comm_dtype": "mxfp8",
                },
                "warmup_mode": "request",
                "warmup_steps": 4,
                "quantization": "mxfp8",
            },
            sample={
                "prompt": "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage.",
                "height": 704,
                "width": 1280,
                "num_frames": 81,
                "adjust_frames": False,
                "num_inference_steps": 10,
                "seed": 42,
                "return_frames": True,
                "return_file_paths_only": False,
                "save_output": False,
            },
            metrics={
                "stages": {"DenoisingStage": 8},
                "total_duration_ms": 10,
                "warmup_failed": False,
            },
            timing_ms={"denoise": 8, "e2e": 10},
        )
        verify(data, "A", "ti2v", [7, 6], False)
        data["metrics"]["warmup_failed"] = True
        with self.assertRaisesRegex(ValueError, "预热"):
            verify(data, "A", "ti2v", [7, 6], False)
        data["metrics"]["warmup_failed"] = False
        data["sample"]["num_frames"] = 80
        with self.assertRaisesRegex(ValueError, "配置"):
            verify(data, "A", "ti2v", [7, 6], False)

    def test_exact_runtime_diagnostics(self):
        sys.path.insert(0, str(NPU))
        try:
            from wan22_usp_accept import check_path
        finally:
            sys.path.remove(str(NPU))
        shape = [1, 18480, 40, 128]
        old = "USP backend=sglang precision=mxfp8 comm_dtype=none qkv_shape=1x18480x40x128 reason=usp_unavailable"
        base = "USP backend=mindiesd precision=mxfp8 comm_dtype=none qkv_shape=1x18480x40x128 reason=none exchange=uncompressed"
        new = "USP backend=mindiesd precision=mxfp8 comm_dtype=mxfp8 qkv_shape=1x18480x40x128 reason=none exchange=reuse algorithm=B"
        for variant, log in (
            ("legacy", old),
            ("baseline", base),
            ("B", new),
            ("A", new[:-1] + "A"),
        ):
            check_path(variant, shape, [log])
        for logs in (
            [old, new],
            [base],
            [new[:-1] + "A"],
            [new.replace("18480", "9240")],
        ):
            with self.assertRaises(ValueError):
                check_path("B", shape, logs)
