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

    def test_b_steps_balance_position_and_immediate_predecessor(self):
        tags = ["S", "B0", "B1", "B2"]
        r = self.cli("--b-steps", "--dry-run", WORLD_SIZE="8")
        self.assertEqual(r.returncode, 0, r.stderr)
        plan = json.loads(r.stdout)
        self.assertEqual(plan["shape"], [1, 9240, 40, 128])
        self.assertEqual(len(plan["orders"]), 12)
        for start in range(0, 12, 4):
            cycle = plan["orders"][start : start + 4]
            for row in cycle:
                self.assertCountEqual(row, tags)
            for column in zip(*cycle, strict=True):
                self.assertCountEqual(column, tags)
            self.assertCountEqual(
                [pair for row in cycle for pair in itertools.pairwise(row)],
                itertools.permutations(tags, 2),
            )
        for count in ("0", "6"):
            r = self.cli("--b-steps", "--repeat", count, "--dry-run", WORLD_SIZE="8")
            self.assertNotEqual(r.returncode, 0)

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
        self.check_launch("SBA", 6)

    @unittest.skipUnless(
        os.getenv("USP_TEST_SDK_ROOT")
        and (Path(os.getenv("USP_TEST_SDK_ROOT", "")) / "B2").is_dir(),
        "requires the B0/B1/B2 MindIE-SD sources and Torch",
    )
    def test_one_launch_compares_three_b_revisions(self):
        self.check_launch(["S", "B0", "B1", "B2"], 4, "--b-steps")

    def check_launch(self, tags, repeat, *options):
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
                    str(repeat),
                    *options,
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
            self.assertEqual(set(report["results"]), set(tags))
            times = {}
            for tag in tags:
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
                for tag in tags:
                    row = rank[tag]
                    self.assertIsNone(row["first_difference"])
                    self.assertEqual(len(row["exchanges"]), 4 if tag == "S" else 2)
                    self.assertEqual(len(row["maxima"]), int(tag.startswith("B")))
                    self.assertEqual(len(row["samples_ms"]["usp"]), repeat)
                    self.assertEqual(len(row["samples_ms"]["fia"]), 6)
                    self.assertEqual(row["fia_calls"], 5)
            self.assertFalse(list(root.rglob("*.bin")))
            summary = path.with_name("summary.md").read_text()
            self.assertNotIn(str(root), summary)
            self.assertIn("mock", summary)
            self.assertIn("paired_wins", summary)
            self.assertIn("input_exchange", summary)
            if "B0" not in tags:
                self.assertIn("SBA", summary)
                return
            self.assertIn("S/B0/B2/B1", summary)
            self.assertIn("B1,B2,", summary)
            self.assertEqual(set(report["expected_builds"]), set(tags))
            for rank in report["ranks"]:
                for tag in tags[1:]:
                    self.assertEqual(rank[tag]["path"], "B")
                    self.assertEqual(rank[tag]["exchanges"], rank["B0"]["exchanges"])
                    self.assertEqual(rank[tag]["memory_bytes"], [])
            for i, tag in enumerate(tags):
                group = report["results"][tag]
                self.assertEqual(set(group["vs"]), set(tags[:i]))
                for j, slowest in enumerate(group["slowest_rank"]):
                    self.assertEqual(
                        report["ranks"][slowest][tag]["samples_ms"]["usp"][j], times[tag][j]
                    )
                for base, stats in group["vs"].items():
                    savings = [a - b for a, b in zip(times[base], times[tag], strict=True)]
                    self.assertEqual(stats["paired_wins"], sum(v > 0 for v in savings))
                    self.assertEqual(stats["paired_saved_ms"], median(savings))
                    self.assertEqual(stats["first_half_paired_saved_ms"], median(savings[:2]))
                    self.assertEqual(stats["second_half_paired_saved_ms"], median(savings[2:]))
