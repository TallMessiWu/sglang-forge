"""Public one-launch probe contracts. The Gloo test uses real SDK sources when available."""

import itertools
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from statistics import median

CLI = Path(__file__).resolve().parents[2] / "diffusion/npu/mindie_usp.py"


class ProbeTests(unittest.TestCase):
    def cli(self, *args, **env):
        return subprocess.run(
            [sys.executable, str(CLI), "probe", *args],
            env=os.environ | env,
            check=False,
            text=True,
            capture_output=True,
            timeout=15,
        )

    def test_one_case_balanced_plan_without_sdk(self):
        r = self.cli("--dry-run", "--repeat", "12", WORLD_SIZE="4")
        self.assertEqual(r.returncode, 0, r.stderr)
        plan = json.loads(r.stdout)
        self.assertEqual(plan["shape"], [1, 18480, 40, 128])
        self.assertEqual(plan["task"], "t2v")
        self.assertEqual(plan["rotation"], "online")
        self.assertCountEqual(
            plan["orders"], ["".join(p) for p in itertools.permutations("SBA")] * 2
        )

    def test_no_silent_topology_or_repeat_changes(self):
        for flag, n in (("--repeat", "5"), ("--warmup", "0")):
            r = self.cli("--dry-run", flag, n, WORLD_SIZE="4")
            self.assertNotEqual(r.returncode, 0)
        self.assertNotEqual(self.cli("--dry-run", WORLD_SIZE="3").returncode, 0)
        r = self.cli(
            "--task",
            "ti2v",
            "--aligned",
            "--rotation",
            "disabled",
            "--dry-run",
            WORLD_SIZE="8",
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        plan = json.loads(r.stdout)
        self.assertEqual(plan["shape"], [1, 1344, 24, 128])
        self.assertEqual(plan["rotation"], "disabled")

    @unittest.skipUnless(
        os.getenv("USP_TEST_SDK_ROOT"), "requires the three MindIE-SD sources and Torch"
    )
    def test_one_launch_runs_three_checked_paths(self):
        sdk = Path(os.environ["USP_TEST_SDK_ROOT"]).resolve()
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as work:
            root = Path(work).resolve()
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc-per-node=2",
                    str(CLI),
                    "probe",
                    "--mock",
                    "--warmup",
                    "1",
                    "--repeat",
                    "6",
                    "--sdk-root",
                    str(sdk),
                    "--root",
                    str(root),
                ],
                cwd=root,
                check=False,
                timeout=90,
                text=True,
                capture_output=True,
                env=os.environ
                | {
                    "TMPDIR": str(root),
                    "MINDIE_LOG_PATH": str(root / "logs"),
                    "OMP_NUM_THREADS": "1",
                },
            )
            self.assertEqual(result.returncode, 0, result.stderr[-3000:])
            (path,) = root.glob("*/result.json")
            report = json.loads(path.read_text())
            self.assertTrue(report["passed"])
            self.assertEqual(report["evidence"], "mock")
            self.assertEqual(report["shape"], [1, 137, 40, 128])
            self.assertEqual(len(report["ranks"]), 2)
            self.assertEqual(set(report["results"]), set("SBA"))
            times = {}
            for tag in "SBA":
                samples = [r[tag]["samples_ms"]["usp"] for r in report["ranks"]]
                times[tag] = [max(pair) for pair in zip(*samples, strict=True)]
                group = report["results"][tag]
                self.assertEqual(group["slowest_ms"], times[tag])
                self.assertEqual(group["timing_ms"]["usp"]["median"], median(times[tag]))
                if tag != "S":
                    pairs = list(zip(times["S"], times[tag], strict=True))
                    self.assertEqual(group["paired_wins"], sum(s > c for s, c in pairs))
                    self.assertEqual(group["gap_ms"], min(times["S"]) - max(times[tag]))
            for rank in report["ranks"]:
                for tag in "SBA":
                    row = rank[tag]
                    self.assertIsNone(row["first_difference"])
                    self.assertEqual(len(row["exchanges"]), 4 if tag == "S" else 2)
                    self.assertEqual(len(row["maxima"]), int(tag == "B"))
                    self.assertEqual(len(row["samples_ms"]["usp"]), 6)
                    self.assertEqual(len(row["samples_ms"]["fia"]), 6)
                    self.assertEqual(row["fia_calls"], 5)
            self.assertFalse(list(root.rglob("*.bin")))
            summary = path.with_name("summary.md").read_text()
            self.assertNotIn(str(root), summary)
            self.assertIn("mock", summary)
            self.assertIn("paired_wins", summary)
            self.assertIn("input_exchange", summary)
            self.assertIn("SBA", summary)
