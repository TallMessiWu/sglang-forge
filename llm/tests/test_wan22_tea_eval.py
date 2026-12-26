"""Held-out TI2V requests and precision transfer evidence."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

NPU = Path(__file__).resolve().parents[2] / "diffusion/npu"


class TeaEvaluationTests(unittest.TestCase):
    def test_all_precision_pairs_have_matching_controls(self):
        data = json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    str(NPU / "wan22_tea_eval.py"),
                    "plan",
                    "--devices",
                    "4",
                    "5",
                ],
                text=True,
            )
        )
        with patch.object(sys, "path", [str(NPU), *sys.path]):
            from wan22_teacache import CALIBRATION_INPUTS
        self.assertEqual(len(data["groups"]), 6)
        self.assertEqual(data["generations"], 96)
        for group in data["groups"]:
            variants = ["off", "native"]
            if group["precision"] != "bf16":
                variants.append("shared")
            self.assertEqual([r["variant"] for r in group["requests"]], variants * 6)
            self.assertEqual(group["cards"], group["server"]["cfg_parallel_degree"])
            self.assertEqual(group["devices"], "4" if group["cards"] == 1 else "4,5")
            self.assertEqual(group["phase"], "probe")
        self.assertEqual(len({s for p, s in data["inputs"]}), 6)
        for prompt, seed in data["inputs"]:
            self.assertNotIn(prompt, [p for p, s in CALIBRATION_INPUTS])
            self.assertNotIn(seed, [42, *(s for p, s in CALIBRATION_INPUTS)])

    def test_native_passes_only_switch_and_report_rejects_missing_data(self):
        import tempfile

        with patch.object(sys, "path", [str(NPU), *sys.path]):
            from wan22_cache_worker import sampling_params
            from wan22_tea_eval import plan, report
        cfg = plan([4], ["mxfp4"], None)
        group = cfg["groups"][1]
        sample = sampling_params(group, versions={}, **group["requests"][1])
        self.assertTrue(sample["enable_teacache"])
        self.assertNotIn("teacache_params", sample)
        self.assertEqual(sample["seed"], 201)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as d:
            (Path(d) / "plan.json").write_text(json.dumps(cfg))
            self.assertFalse(report(Path(d))["complete"])
