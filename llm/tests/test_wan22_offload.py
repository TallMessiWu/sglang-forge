"""Public Ascend offload benchmark contracts, without requiring an NPU."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

NPU = Path(__file__).resolve().parents[2] / "diffusion/npu"
CLI = NPU / "wan22_offload.py"


sys.path.insert(0, str(NPU))
try:
    import wan22_offload_hooks
    from wan22_offload import (
        check_experts,
        check_headroom,
        micro_report,
        model_groups,
        paired,
        plan,
        summarize,
    )
finally:
    sys.path.pop(0)


class OffloadTests(unittest.TestCase):
    def test_plan_caps_async_and_keeps_it_out_of_full_model_runs(self):
        cmd = [sys.executable, str(CLI), "plan", "--devices"]
        plan = json.loads(subprocess.check_output([*cmd, *"76543210"]))
        self.assertEqual(plan["devices"], "7,6,5,4,3,2,1,0")
        self.assertEqual(plan["micro"], ["sync", "async", "snapshot"])
        self.assertEqual(plan["sizes_mib"], [64, 256, 1024])
        self.assertEqual(plan["model"], ["sync", "snapshot", "snapshot", "sync"])
        for bad in ("00123456", "0123"):
            self.assertNotEqual(
                subprocess.run(
                    [*cmd, *bad], check=False, capture_output=True
                ).returncode,
                0,
            )

    def test_host_budget_uses_tighter_cgroup_limit(self):
        gib = 1024**3
        check_headroom(1280 * gib, None, 1024)
        with self.assertRaises(RuntimeError):
            check_headroom(1280 * gib, 100 * gib, 1024)
        with self.assertRaises(RuntimeError):
            check_headroom(2 * gib, None, 32)

    def test_report_counts_completed_transfers_and_rejects_missing_rank_or_fallback(
        self,
    ):
        rows = [
            {
                "rank": i,
                "trial": 1,
                "mode": "async",
                "copy_flag": True,
                "valid": True,
                "submit_ms": 1,
                "release_ms": 3 + i,
                "load_ms": 4,
                "serial_ms": 14,
                "concurrent_ms": 11,
                "peak_bytes": 100 + i,
                "rss_peak_kib": 200 + i,
            }
            for i in range(8)
        ]
        result = summarize(rows, "async", 1024, 1)
        self.assertEqual(result["gib_s"], 100)
        self.assertEqual(result["release_ms"]["median"], 10)
        self.assertEqual(result["submit_ms"]["median"], 1)
        for invalid in (
            rows[:-1],
            rows + [rows[0]],
            [*rows[:-1], rows[-1] | {"copy_flag": False}],
            [*rows[:-1], rows[-1] | {"submit_ms": 100}],
        ):
            with self.assertRaises(ValueError):
                summarize(invalid, "async", 1024, 1)

    def test_model_pairs_trial_numbers_and_rejects_a_missing_expert(self):
        self.assertEqual(
            paired([[100, 200], [80, 120], [60, 50], [120, 200]]), [20, 40, 50, 75]
        )
        evidence = {"transformer": "snapshot", "transformer_2": "snapshot"}
        check_experts([{"offload": evidence} for _ in range(8)], "snapshot")
        del evidence["transformer"]
        with self.assertRaises(ValueError):
            check_experts([{"offload": evidence} for _ in range(8)], "snapshot")

    def test_model_jobs_cannot_inherit_cache_or_mxfp8(self):
        config = plan(range(8), "t2v")
        groups = list(model_groups(Path.cwd(), config))
        self.assertEqual(len(groups), 4)
        for _, group in groups:
            self.assertEqual(group["precision"], "bf16")
            self.assertEqual(group["phase"], "timing")
            self.assertEqual(
                group["requests"],
                [{"trial": 1, "cache": "off"}, {"trial": 2, "cache": "off"}],
            )

    def test_failed_worker_blocks_model_even_with_samples_on_disk(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as d:
            root = Path(d)
            (root / "sync").mkdir()
            (root / "sync/processes.json").write_text(
                json.dumps([[i + 1, int(i == 3)] for i in range(8)])
            )
            with self.assertRaisesRegex(ValueError, "退出"):
                micro_report(root, plan(range(8), "t2v"))

    def test_model_rejects_late_worker_failure_and_missing_status(self):
        from wan22_offload import check_exit

        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            session = Path(temp)
            with self.assertRaises(OSError):
                check_exit(session)
            (session / "exit.json").write_text('{"pid": 321, "returncode": 1}')
            with self.assertRaises(ValueError):
                check_exit(session)
            (session / "exit.json").write_text('{"pid": 321, "returncode": 0}')
            check_exit(session)

    def test_reject_async_before_full_weight_copy_and_restore_method(self):
        sync_only = wan22_offload_hooks.sync_only

        class Module:
            called = False

            def to(self, device, **kwargs):
                self.called = True

        module = Module()
        with self.assertRaises(RuntimeError), sync_only(module):
            module.to("cpu", non_blocking=True)
        self.assertFalse(module.called)
        self.assertNotIn("to", vars(module))
        with sync_only(module):
            module.to("cpu", non_blocking=False)
        self.assertTrue(module.called)
