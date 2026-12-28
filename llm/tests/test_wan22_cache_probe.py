"""Rank evidence is independent of requested flags and wall-clock timing."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "diffusion/npu"))
try:
    import wan22_cache_probe as probe
finally:
    sys.path.pop(0)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.record: dict = {
            "phase": "probe",
            "task": "ti2v",
            "precision": "mxfp8",
            "source": "online",
            "cache": "cache_dit",
            "cards": 2,
            "sample": {"num_inference_steps": 3},
        }
        self.ranks: list[dict] = []
        for rank in range(2):
            rows = [
                {
                    "step": step,
                    "negative": bool(rank),
                    "expert": "transformer",
                    "total": 30,
                    "blocks": count,
                    "methods": ["NPUMXFP8LinearMethod"],
                    "cache": "cache_dit",
                }
                for step, count in enumerate((30, 2, 30))
            ]
            self.ranks.append(
                {
                    "rank": rank,
                    "peak_mb": 100 + rank,
                    "combined": [0, 1, 2],
                    "rows": rows,
                    "attention": ["torch.bfloat16"],
                }
            )

    def test_sp_shards_must_agree_and_count_each_branch_only_once(self):
        self.record.update(task="t2v", cards=8)
        ranks = []
        for i in range(8):
            rank = copy.deepcopy(self.ranks[i // 4])
            rank["rows"][2]["expert"] = "transformer_2"
            rank.update(
                rank=i,
                sp_rank=i % 4,
                cfg_rank=i // 4,
                sp_size=4,
                cfg_size=2,
                dit_modes=["resident", "resident"],
                peak_mb=100 + i,
            )
            ranks.append(rank)
        result = probe.validate(self.record, ranks)
        self.assertTrue(result["valid"], result["reasons"])
        self.assertEqual(
            (result["hits"], result["forwards"], result["peak_mb"]), (2, 6, 107)
        )
        self.assertFalse(probe.validate(self.record, ranks[:-1])["valid"])
        for change in (
            {"cfg_rank": 1},
            {"sp_rank": 0},
            {"sp_size": 2},
            {"dit_modes": ["resident", "component-offload"]},
        ):
            bad = copy.deepcopy(ranks)
            bad[1].update(change)
            self.assertFalse(probe.validate(self.record, bad)["valid"])
        ranks[6]["rows"][1]["blocks"] = 30
        self.assertFalse(probe.validate(self.record, ranks)["valid"])

    def test_count_partial_execution_once_per_cfg_branch(self):
        result = probe.validate(self.record, self.ranks)
        self.assertTrue(result["valid"], result["reasons"])
        self.assertEqual(
            (result["hits"], result["forwards"], result["peak_mb"]), (2, 6, 101)
        )
        for rank in self.ranks:
            rank["rows"][1]["blocks"] = 30
        self.assertFalse(probe.validate(self.record, self.ranks)["valid"])

    def test_missing_branch_merge_or_mismatched_method_is_not_evidence(self):
        for change in (
            {"negative": False},
            {"step": 2},
            {"methods": ["UnquantizedLinearMethod"]},
            {"methods": ["ModelSlimMXFP8Scheme"]},
            {"cache": "off"},
            {"blocks": 31},
        ):
            with self.subTest(change=change):
                ranks = copy.deepcopy(self.ranks)
                ranks[1]["rows"][1].update(change)
                self.assertFalse(probe.validate(self.record, ranks)["valid"])
        self.ranks[0]["combined"].pop()
        self.assertFalse(probe.validate(self.record, self.ranks)["valid"])

    def test_both_experts_start_with_full_computation(self):
        self.record.update(task="i2v", precision="mxfp4", source="offline")
        for rank in self.ranks:
            for row in rank["rows"]:
                row["methods"] = ["ModelSlimMXFP4Scheme"]
            rank["rows"][2]["expert"] = "transformer_2"
        self.assertTrue(probe.validate(self.record, self.ranks)["valid"])
        self.ranks[1]["rows"][2]["blocks"] = 2
        self.assertFalse(probe.validate(self.record, self.ranks)["valid"])

    def test_reject_cache_dit_skipping_the_entire_stack_or_inconsistent_attention(self):
        self.ranks[1]["rows"][1].update(blocks=0, methods=[])
        self.assertFalse(probe.validate(self.record, self.ranks)["valid"])
        self.ranks[1]["rows"][1].update(blocks=2, methods=["NPUMXFP8LinearMethod"])
        self.ranks[1]["attention"] = ["torch.float16"]
        self.assertFalse(probe.validate(self.record, self.ranks)["valid"])

    def test_tea_skip_must_be_inside_window_and_skip_every_block(self):
        self.record["cache"] = "teacache"
        self.record["sample"]["teacache_params"] = {
            "start_skipping": 1,
            "end_skipping": -1,
        }
        for rank in self.ranks:
            for row in rank["rows"]:
                row["cache"] = "teacache"
                row["residual_from"] = row["step"]
        self.assertFalse(probe.validate(self.record, self.ranks)["valid"])
        for rank in self.ranks:
            rank["rows"][1].update(blocks=0, methods=[], residual_from=0)
        self.assertTrue(probe.validate(self.record, self.ranks)["valid"])
        self.ranks[0]["rows"][1]["residual_from"] = None
        self.assertFalse(probe.validate(self.record, self.ranks)["valid"])
        self.ranks[0]["rows"][1]["residual_from"] = 0
        self.ranks[1]["rows"][2].update(blocks=0, methods=[])
        self.assertFalse(probe.validate(self.record, self.ranks)["valid"])

    def test_bad_latent_invalidates_the_probe_before_conversion_to_uint8(self):
        self.ranks[1]["nonfinite_steps"] = [2]
        self.assertFalse(probe.validate(self.record, self.ranks)["valid"])

    def test_timing_uses_slowest_rank_event_and_rejects_missing_time(self):
        self.record["phase"] = "timing"
        self.assertFalse(probe.validate(self.record, self.ranks)["valid"])
        for rank, ms in zip(self.ranks, [10.25, 12.5], strict=True):
            rank["denoise_ms"] = ms
        result = probe.validate(self.record, self.ranks)
        self.assertTrue(result["valid"])
        self.assertEqual(result["denoise_ms"], 12.5)

    def test_rank_files_are_isolated_by_request(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            session = Path(temp)
            for name in ("first", "second"):
                out = session / name
                out.mkdir()
                probe.begin(session, out)
                for r in self.ranks:
                    (out / f"rank-{r['rank']}.json").write_text(json.dumps(r))
                result = probe.finish(out, self.record)
                self.assertEqual(result["valid"], name == "first")
                self.ranks[0]["rows"][0]["negative"] = True
