"""Acceptance contracts for the standalone MindIE-SD USP probe."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

NPU = Path(__file__).resolve().parents[2] / "diffusion/npu"
sys.path.insert(0, str(NPU))


class ProbeTest(unittest.TestCase):
    def test_plan_is_local_bsnd_for_both_wan_geometries(self):
        raw = subprocess.check_output([sys.executable, str(NPU / "mindie_usp.py"), "plan"])
        cases = json.loads(raw)
        self.assertEqual(len(cases), 18)
        shapes = {(r["task"], r["cards"], r["aligned"]): r["shape"] for r in cases}
        self.assertEqual(shapes["ti2v", 8, False], [1, 2310, 24, 128])
        self.assertEqual(shapes["t2v", 2, False], [1, 36960, 40, 128])
        self.assertEqual(shapes["i2v", 4, False], [1, 18480, 40, 128])
        self.assertEqual(shapes["ti2v", 4, True], [1, 2688, 24, 128])
        self.assertEqual(shapes["i2v", 8, True], [1, 5376, 40, 128])

    def test_first_bad_byte_is_localized_across_read_blocks(self):
        from mindie_usp import first_difference

        with tempfile.TemporaryDirectory(dir=Path.cwd()) as here:
            path = Path(here) / "reference"
            path.write_bytes(b"012345")
            self.assertIsNone(first_difference(path, b"012345", block=2))
            self.assertEqual(
                first_difference(path, b"0123xy", block=2),
                {"offset": 4, "expected": 52, "actual": 120},
            )
            self.assertEqual(first_difference(path, b"01234")["offset"], 5)
            self.assertEqual(first_difference(path, b"0123456")["offset"], 6)
            self.assertEqual(first_difference(path.with_name("absent"), b"")["error"], "missing")

    def test_real_path_and_valid_v_scale_tail(self):
        from mindie_usp import observed

        # Four ranks exchange BF16 shards, 137 tokens split three 32-row V groups.
        size = 137 * 12 * 128
        rank = {
            "exchanges": [
                ["torch.uint8", 3 * size + 2 * size // 32 + 5 * 12 * 128],
                ["torch.bfloat16", 2 * size],
            ],
            "maxima": [["MAX", 18432]],
            "fia_calls": 1,
            "first_difference": None,
            "checked_bytes": 5 * size + 2 * size // 32 + 18 * 3 * 128,
        }
        self.assertEqual(observed(rank, [1, 137, 12, 128], 4, "B"), "B")
        self.assertEqual(observed(rank, [1, 137, 12, 128], 4, "A"), "fallback")
        rank["exchanges"][0][1] += 4
        self.assertEqual(observed(rank, [1, 137, 12, 128], 4, "B"), "fallback")
        rank["exchanges"][0][1] -= 4
        rank["maxima"] = []
        self.assertEqual(observed(rank, [1, 137, 12, 128], 4, "B"), "fallback")

    def test_summary_uses_slowest_rank_per_repeat(self):
        from mindie_usp import STAGES, summarize

        rows = [
            {"samples_ms": dict.fromkeys(("usp", *STAGES), times)}
            for times in ([9, 1, 4], [1, 7, 3])
        ]
        self.assertEqual(summarize(rows)["usp"], {"median": 7, "min": 4, "max": 9, "mad": 2})

    def test_report_requires_raw_evidence(self):
        from mindie_usp import compare

        with tempfile.TemporaryDirectory(dir=Path.cwd()) as here:
            root = Path(here)
            (root / "summary.json").write_text('{"complete":true}')
            result = compare(root)
            self.assertFalse(result["complete"])
            self.assertEqual(len(result["cases"]), 18)
            self.assertEqual(len(result["cases"][0]["errors"]), 3)

    def test_optional_controls_keep_aligned_batches_and_fp16_distinct(self):
        from mindie_usp import exact, observed, supplement

        fp16, offline = list(supplement(2))
        self.assertEqual(fp16["shape"], [1, 137, 10, 128])
        self.assertEqual(offline["shape"], [2, 128, 10, 128])
        self.assertEqual((fp16["rotation"], offline["rotation"]), ("disabled", "offline"))
        n = 2 * 128 * 10 * 128
        row = {
            "checked_bytes": 5 * n + 3 * n // 32,
            "fia_calls": 2,
            "first_difference": None,
            "exchanges": [["torch.bfloat16", 2 * n]] * 4,
            "maxima": [],
        }
        self.assertTrue(exact(row, offline["shape"], 2))
        self.assertEqual(observed(row, offline["shape"], 2, "baseline"), "baseline")

    def test_one_corrupt_rank_invalidates_an_otherwise_complete_fixture(self):
        from mindie_usp import (
            BUILDS,
            STAGES,
            compare,
            directory,
            plan,
            summarize,
            supplement,
        )

        # Pure JSON fixtures. No hardware or fabricated on-disk report survives this test.
        def fixture(case, variant):
            batch, tokens, heads, width = case["shape"]
            size = case["cards"]
            n = batch * tokens * heads * width
            dtype = case.get("dtype", "bfloat16")
            raw = [f"torch.{dtype}", 2 * n]
            cuts = sum(i * tokens % 32 != 0 for i in range(1, size))
            packed = 3 * n + n // 16 + batch * ((tokens + 31) // 32) * heads * width
            rank = {
                "exchanges": [raw] * 4 if variant == "baseline" else [["torch.uint8", packed], raw],
                "maxima": [["MAX", cuts * heads * width * 4]] if variant == "B" and cuts else [],
                "first_difference": None,
                "peak_bytes": 99,
                "fia_calls": (heads // size + 3) // 4,
                "checked_bytes": 5 * n
                + n // 16
                + ((batch * tokens * size + 31) // 32) * heads * width // size,
                "samples_ms": {key: [1, 2, 3] for key in ("usp", *STAGES)},
            }
            versions = dict(
                MINDIESD_REV=BUILDS[variant],
                CANN_VERSION="fixture",
                device="Ascend 950DT",
                devices=",".join(map(str, range(size))),
                algorithm=variant,
                mindiesd="fixture",
                torch="fixture",
                **{"torch-npu": "fixture"},
            )
            return dict(
                case,
                schema=1,
                seed=42,
                dtype=dtype,
                head_chunk=4,
                rotation=case.get("rotation", "online"),
                warmup=1,
                repeat=3,
                evidence="npu",
                path=variant,
                exact=True,
                versions=versions,
                variant=variant,
                ranks=[rank] * size,
                peak_bytes=99,
                timing_ms=summarize([rank] * size),
            )

        with tempfile.TemporaryDirectory(dir=Path.cwd()) as here:
            root = Path(here)
            for case in plan():
                for variant in BUILDS:
                    folder = directory(root, case, variant)
                    folder.mkdir(parents=True)
                    (folder / "result.json").write_text(json.dumps(fixture(case, variant)))
            self.assertTrue(compare(root)["complete"])
            partial = root / "supplement"
            partial.mkdir()
            self.assertFalse(compare(root)["complete"])
            for cards in (2, 4, 8):
                for control in supplement(cards):
                    for label in BUILDS:
                        sub = directory(partial, control, label)
                        sub.mkdir(parents=True)
                        (sub / "result.json").write_text(json.dumps(fixture(control, label)))
            self.assertTrue(compare(root)["complete"])
            last = folder / "result.json"
            for key, value in (("evidence", "mock"), ("path", "fallback"), ("exact", False)):
                changed = fixture(case, variant)
                changed[key] = value
                last.write_text(json.dumps(changed))
                self.assertFalse(compare(root)["complete"])
            changed = json.loads(json.dumps(fixture(case, variant)))
            changed["ranks"][1]["first_difference"] = {"field": "output", "offset": 13}
            last.write_text(json.dumps(changed))
            self.assertFalse(compare(root)["complete"])
