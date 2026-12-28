"""Exercise the public Wan2.2 weight options and pre-encode RGB reports."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

NPU = Path(__file__).resolve().parents[2] / "diffusion/npu"
sys.path.insert(0, str(NPU))
try:
    import wan22_cache_report as report
    from wan22_cache_report import weight_args
finally:
    sys.path.pop(0)


def plan(*options):
    if "--tasks" not in options:
        options = ("--precision", "mxfp4", "--devices", "3", "1", *options)
    out = subprocess.check_output(
        [
            sys.executable,
            str(NPU / "wan22_cache.py"),
            "plan",
            *options,
        ],
        text=True,
        timeout=15,
    )
    return json.loads(out)


class WeightTests(unittest.TestCase):
    def test_mxfp4_matrix_pairs_each_cfg_mode_with_bf16_and_both_sources(self):
        groups = plan()["groups"]
        self.assertEqual(len(groups), 12)
        for cards in (1, 2):
            for phase in ("probe", "timing"):
                selected = {
                    g["source"]: g
                    for g in groups
                    if g["cards"] == cards and g["phase"] == phase
                }
                self.assertEqual(set(selected), {"bf16", "online", "offline"})
                self.assertEqual(
                    selected["online"]["server"]["quantization"], "mxfp4_npu"
                )
                self.assertNotIn("quantization", selected["offline"]["server"])
                for group in selected.values():
                    self.assertEqual(group["sample"], groups[0]["sample"])
                    self.assertEqual(group["server"]["cfg_parallel_degree"], cards)
                    self.assertEqual(
                        {r["cache"] for r in group["requests"]}, {"off", "cache_dit"}
                    )

    def test_probe_and_timing_results_have_separate_paths(self):
        group = {"task": "ti2v", "precision": "mxfp4", "source": "offline", "cards": 2}
        root = Path("experiment")
        for phase in ("probe", "timing"):
            folder = report.session_dir(root, group | {"phase": phase})
            self.assertEqual(
                report.request_dir(folder, {"trial": 1, "cache": "cache_dit"}),
                root / "ti2v-mxfp4-offline-2p" / phase / "1-cache_dit",
            )

    def test_npu_runtime_quantization_and_offline_autodetection(self):
        self.assertEqual(weight_args("mxfp4", "online"), {"quantization": "mxfp4_npu"})
        self.assertEqual(weight_args("mxfp8", "online"), {"quantization": "mxfp8"})
        for precision in ("mxfp4", "mxfp8"):
            self.assertEqual(weight_args(precision, "offline"), {})
        self.assertEqual(weight_args("bf16", "bf16"), {})
        for pair in (("bf16", "online"), ("mxfp4", "bf16"), ("mxfp4", "other")):
            with self.assertRaises(ValueError):
                weight_args(*pair)


@unittest.skipUnless(
    importlib.util.find_spec("numpy") and importlib.util.find_spec("skimage"),
    "RGB comparisons need NumPy and scikit-image",
)
class ReportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write_results(
        self, tea=False, combined=False, a14b=False, only=None, task="t2v"
    ):
        import numpy as np

        options = ["--profiles", "fitted.json"] if tea or combined else []
        if tea:
            options.append("--tea-only")
        if a14b:
            options = [
                "--tasks",
                task,
                "--devices",
                *"01234567",
            ]
        if only:
            options.extend(["--only", only])
        matrix = plan(*options)
        if task == "i2v":
            from wan22_cache_image import prepare_input

            self.root.mkdir(exist_ok=True)
            prepare_input(self.root)
        for group in matrix["groups"]:
            source, cards = group["source"], group["cards"]
            group["sample"].update(
                height=8, width=8, num_frames=3, num_inference_steps=4
            )
            if task == "i2v":
                group["sample"]["image_path"] = str(self.root / "input.png")
            session = report.session_dir(self.root, group)
            method = {
                "bf16": "UnquantizedLinearMethod",
                "online": "NPUMXFP8LinearMethod"
                if a14b
                else "NPUMXFP4DiffusionLinearMethod",
                "offline": "ModelSlimMXFP8Scheme" if a14b else "ModelSlimMXFP4Scheme",
            }[source]
            for request in group["requests"]:
                trial, cache = request["trial"], request["cache"]
                is_tea = cache == "teacache"
                path = report.request_dir(session, request)
                path.mkdir(parents=True)
                cached = cache != "off"
                sample = dict(
                    group["sample"],
                    enable_cache_dit=cache == "cache_dit",
                    enable_teacache=cache == "teacache",
                )
                if cache == "cache_dit":
                    sample["cache_dit_params"] = {
                        "residual_diff_threshold": group["rdt"]
                    }
                elif cache == "teacache":
                    sample["teacache_params"] = {
                        "teacache_thresh": 0.2,
                        "start_skipping": 1,
                        "end_skipping": 3,
                        "coefficients": [1, 2, 3, 4, 5],
                        "use_ret_steps": False,
                    }
                ranks = [{"rank": i, "peak_mb": 512 + trial + i} for i in range(cards)]
                if a14b:
                    mode = "component-offload" if source == "bf16" else "resident"
                    for i, rank in enumerate(ranks):
                        rank.update(
                            cfg_rank=i // 4,
                            sp_rank=i % 4,
                            cfg_size=2,
                            sp_size=4,
                            dit_modes=[mode, mode],
                        )
                if group["phase"] == "probe":
                    skipped = {1} if source == "bf16" else {1, 3} if a14b else {1, 2}
                    for rank in ranks:
                        rank["attention"] = ["torch.bfloat16"]
                        rank["combined"] = list(range(4))
                        rank["rows"] = [
                            {
                                "step": i,
                                "negative": neg,
                                "expert": "transformer_2"
                                if a14b and i >= 2
                                else "transformer",
                                "total": 30,
                                "blocks": (0 if is_tea else 2)
                                if cached and i in skipped
                                else 30,
                                "methods": [] if is_tea and i in skipped else [method],
                                "residual_from": 0 if is_tea and i in skipped else i,
                                "cache": cache,
                            }
                            for i in range(4)
                            for neg in (False, True)
                            if cards == 1 or neg == rank.get("cfg_rank", rank["rank"])
                        ]
                ms = trial + (70 if cached else 100)
                if group["phase"] == "timing":
                    for rank in ranks:
                        rank["denoise_ms"] = ms + rank["rank"]
                timing = {"denoise": ms, "e2e": ms + 20}
                result = dict(
                    group,
                    **request,
                    sample=sample,
                    warmup=timing,
                    timing_ms=timing,
                    metrics={
                        "stages": {"DenoisingStage": ms},
                        "total_duration_ms": ms + 20,
                        "steps": [10] * 4,
                        "warmup_failed": False,
                    },
                    versions={
                        "sglang": "1.0",
                        "torch": "2.10",
                        "torch-npu": "2.10",
                        "hardware": ["Ascend950DT"] * cards,
                        "cache-dit": "1.3",
                        "CANN_VERSION": "9.2",
                        "SGLANG_REV": "test",
                    },
                    evidence={"ranks": ranks, "valid": True, "reasons": []},
                )
                (path / "result.json").write_text(json.dumps(result))
                pixels = 17 + (source != "bf16") * 10 + cached * 5
                rgb: np.ndarray = np.full((3, 8, 8, 3), pixels, dtype=np.uint8)
                rgb[:, 0, 0] += np.arange(1, 4)[:, None].astype(np.uint8)
                np.save(path / "frames.npy", rgb)
            (session / "run.log").write_text("test fixture")
        (self.root / "plan.json").write_text(json.dumps(matrix))

    def test_independent_mxfp8_reports_cache_benefits_without_a_bf16_reference(self):
        self.write_results(a14b=True, only="mxfp8")
        proc = subprocess.run(
            [sys.executable, str(NPU / "wan22_cache_report.py"), str(self.root)],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        result = json.loads(proc.stdout)
        self.assertTrue(result["complete"])
        self.assertFalse(result["paired_complete"])
        self.assertEqual(result["only"], "mxfp8")
        (case,) = result["cases"]
        cached = case["modes"]["cache_dit"]
        self.assertEqual(cached["vs_off"]["MaxDiff"], 5)
        self.assertEqual(cached["e2e"]["status"], "faster")
        self.assertIsNone(cached["vs_bf16"])
        self.assertIsNone(case["modes"]["off"]["vs_bf16"])
        self.assertNotIn("hit_rate_delta_vs_bf16", cached)
        # Missing groups in a paired plan must still fail the report.
        manifest = self.root / "plan.json"
        data = json.loads(manifest.read_text())
        del data["only"]
        manifest.write_text(json.dumps(data))
        result = report.report(self.root)
        self.assertFalse(result["complete"])
        self.assertEqual(
            result["cases"][0]["modes"]["cache_dit"]["vs_off"]["MaxDiff"], 5
        )

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "I2V input requires Pillow")
    def test_pairing_i2v_rechecks_both_images_despite_different_paths(self):
        self.write_results(a14b=True, only="mxfp8", task="i2v")
        mx = self.root
        self.root = mx / "bf16"
        self.write_results(a14b=True, only="bf16", task="i2v")
        result = report.report(mx, bf16_root=self.root)
        self.assertTrue(
            result["paired_complete"], [c["errors"] for c in result["cases"]]
        )
        (self.root / "input.png").write_bytes(b"bad")
        self.assertFalse(report.report(mx, bf16_root=self.root)["paired_complete"])

    def test_pairing_independent_runs_rechecks_the_reference_and_preserves_mxfp8(self):
        self.write_results(a14b=True, only="mxfp8")
        mx = self.root
        self.root = mx / "bf16"
        self.write_results(a14b=True, only="bf16")
        result = report.report(mx, bf16_root=self.root)
        self.assertTrue(result["paired_complete"])
        cached = result["cases"][0]["modes"]["cache_dit"]
        self.assertEqual(cached["vs_bf16"]["MaxDiff"], 15)
        for path in self.root.rglob("result.json"):
            rec = json.loads(path.read_text())
            rec["versions"]["SGLANG_REV"] = "other"
            path.write_text(json.dumps(rec))
        result = report.report(mx, bf16_root=self.root)
        self.assertFalse(result["complete"])
        cached = result["cases"][0]["modes"]["cache_dit"]
        self.assertEqual(cached["vs_off"]["MaxDiff"], 5)
        self.assertNotIn("vs_bf16", cached)

    def test_independent_bf16_cannot_pass_for_a_paired_plan(self):
        self.write_results(a14b=True, only="bf16")
        result = report.report(self.root)
        self.assertTrue(result["complete"])
        self.assertFalse(result["paired_complete"])
        manifest = self.root / "plan.json"
        data = json.loads(manifest.read_text())
        del data["only"]
        manifest.write_text(json.dumps(data))
        self.assertFalse(report.report(self.root)["complete"])

    def test_sp4_report_pairs_offloaded_bf16_and_resident_mxfp8(self):
        self.write_results(a14b=True)
        result = report.report(self.root)
        self.assertTrue(result["complete"], [c["errors"][:1] for c in result["cases"]])
        case = next(c for c in result["cases"] if c["source"] == "online")
        cached = case["modes"]["cache_dit"]
        self.assertIn("vs_bf16", cached)
        self.assertEqual((cached["hits"], cached["forwards"]), (4, 8))
        self.assertEqual(cached["experts"]["transformer_2"]["negative"], [3])
        path = self.root / "t2v-bf16-bf16-8p/timing/1-off/result.json"
        rec = json.loads(path.read_text())
        rec["evidence"]["ranks"][7]["dit_modes"][1] = "resident"
        path.write_text(json.dumps(rec))
        self.assertFalse(report.report(self.root)["complete"])

    def test_same_source_and_bf16_comparisons_and_probe_separation(self):
        self.write_results()
        result = report.report(self.root)
        self.assertTrue(result["complete"], [c["errors"] for c in result["cases"]])
        case = next(
            c for c in result["cases"] if c["cards"] == 2 and c["source"] == "offline"
        )
        dit = case["modes"]["cache_dit"]
        self.assertEqual(dit["hits"], 4)
        self.assertEqual(dit["hit_rate"], 0.5)
        self.assertEqual(dit["hit_rate_delta_vs_bf16"], 0.25)
        self.assertEqual(dit["threshold"], 0.24)
        self.assertEqual(dit["vs_off"]["MaxDiff"], 5)
        self.assertEqual(dit["vs_bf16"]["MaxDiff"], 15)
        self.assertEqual(dit["timing"]["denoise"], {"min": 72, "median": 73, "max": 74})
        self.assertEqual(dit["timing"]["peak_mb"]["median"], 515)
        self.assertEqual(dit["e2e"]["status"], "faster")

    def test_tea_only_reports_observed_skip_steps_and_rejects_blank_rgb(self):
        import numpy as np

        self.write_results(tea=True)
        path = self.root / "ti2v-mxfp4-online-2p/probe/1-teacache/frames.npy"
        rgb = np.load(path)
        rgb[1] = 0
        np.save(path, rgb)
        result = report.report(self.root)
        cases = {c["source"]: c for c in result["cases"] if c["cards"] == 2}
        self.assertIn("异常帧", str(cases["online"]["errors"]))
        self.assertFalse(cases["offline"]["errors"])
        tea = cases["offline"]["modes"]["teacache"]
        self.assertEqual(tea["threshold"], 0.2)
        self.assertEqual(tea["attention_dtypes"], ["torch.bfloat16"])
        observed = tea["experts"]["transformer"]
        self.assertEqual(observed["methods"], ["ModelSlimMXFP4Scheme"])
        self.assertEqual(observed["negative"], [1, 2])
        self.assertEqual(observed["positive"], [1, 2])

    def test_failed_tea_does_not_discard_independent_cache_dit_or_bf16_off(self):
        self.write_results(combined=True)
        path = self.root / "ti2v-bf16-bf16-2p/probe/1-teacache/result.json"
        data = json.loads(path.read_text())
        for rank in data["evidence"]["ranks"]:
            for row in rank["rows"]:
                row.update(
                    blocks=30,
                    methods=["UnquantizedLinearMethod"],
                    residual_from=row["step"],
                )
        path.write_text(json.dumps(data))
        # A missing timed TeaCache request must not invalidate sibling modes either.
        (self.root / "ti2v-mxfp4-online-2p/timing/2-teacache/result.json").write_text(
            ""
        )
        result = report.report(self.root)
        self.assertFalse(result["complete"])
        cases = {c["source"]: c for c in result["cases"] if c["cards"] == 2}
        self.assertIn("零命中", str(cases["bf16"]["errors"]))
        for source in ("bf16", "online"):
            self.assertTrue(cases[source]["errors"])
            modes = cases[source]["modes"]
            self.assertNotIn("e2e", modes["teacache"])
            self.assertEqual(modes["cache_dit"]["e2e"]["status"], "faster")
        self.assertEqual(cases["online"]["modes"]["off"]["vs_bf16"]["MaxDiff"], 10)
        self.assertEqual(
            cases["online"]["modes"]["cache_dit"]["hit_rate_delta_vs_bf16"], 0.25
        )
        self.assertNotIn(
            "hit_rate_delta_vs_bf16", cases["offline"]["modes"]["teacache"]
        )

    def test_recheck_rank_evidence_and_detect_mixed_inputs(self):
        self.write_results()
        for source in ("online", "offline"):
            path = self.root / f"ti2v-mxfp4-{source}-2p/probe/1-cache_dit/result.json"
            data = json.loads(path.read_text())
            if source == "online":
                data["sample"]["seed"] += 1
            else:
                # Cached label and valid flag alone must not pass a zero-hit run.
                for rank in data["evidence"]["ranks"]:
                    for row in rank["rows"]:
                        row["blocks"] = row["total"]
            path.write_text(json.dumps(data))
        result = report.report(self.root)
        self.assertFalse(result["complete"])
        errors = {
            c["source"]: str(c["errors"]) for c in result["cases"] if c["cards"] == 2
        }
        self.assertIn("输入", errors["online"])
        self.assertIn("零命中", errors["offline"])

    def test_off_after_cache_must_reproduce_off_before_cache(self):
        import numpy as np

        self.write_results()
        path = self.root / "ti2v-mxfp4-online-1p/probe/2-off/frames.npy"
        np.save(path, np.load(path) + 1)
        result = report.report(self.root)
        self.assertFalse(result["complete"])
        case = next(
            c for c in result["cases"] if c["cards"] == 1 and c["source"] == "online"
        )
        self.assertIn("重置", str(case["errors"]))

    def test_cli_flags_single_run_and_unknown_stack(self):
        self.write_results()
        matrix = json.loads((self.root / "plan.json").read_text())
        for group in matrix["groups"]:
            if group["phase"] == "timing":
                group["requests"] = group["requests"][:2]
        (self.root / "plan.json").write_text(json.dumps(matrix))
        path = self.root / "ti2v-mxfp4-online-2p/timing/1-cache_dit/result.json"
        data = json.loads(path.read_text())
        data["versions"]["CANN_VERSION"] = "unknown"
        path.write_text(json.dumps(data))
        p = subprocess.run(
            [sys.executable, str(NPU / "wan22_cache_report.py"), str(self.root)],
            check=False,
            text=True,
            capture_output=True,
            timeout=15,
        )
        self.assertNotEqual(p.returncode, 0, p.stderr)
        result = json.loads(p.stdout)
        self.assertFalse(result["complete"])
        self.assertIn("CANN_VERSION", p.stdout)
        self.assertIn("重复", p.stdout)
        self.assertNotIn("faster", p.stdout)

    def test_missing_manifest_results_are_not_successes(self):
        (self.root / "plan.json").write_text(json.dumps(plan()))
        result = report.report(self.root)
        self.assertFalse(result["complete"])
        self.assertEqual(len(result["cases"]), 6)
        for case in result["cases"]:
            self.assertTrue(case["errors"])
            self.assertNotIn("speedup", case)

    def test_i2v_rechecks_the_bundled_input_before_reading_samples(self):
        groups = json.loads(
            subprocess.check_output(
                [sys.executable, str(NPU / "wan22_cache.py"), "plan", "--tasks", "i2v"],
                text=True,
            )
        )
        (self.root / "plan.json").write_text(json.dumps(groups))
        result = report.report(self.root)
        self.assertFalse(result["complete"])
        self.assertTrue(
            all("input.png" in case["errors"][0] for case in result["cases"])
        )

    def test_truncated_probes_and_counting_one_timing_twice_are_rejected(self):
        self.write_results()
        matrix = json.loads((self.root / "plan.json").read_text())
        for group in matrix["groups"]:
            if group["source"] == "online" and group["phase"] == "probe":
                group["requests"].pop()
            if group["source"] == "offline" and group["phase"] == "timing":
                group["requests"][2:4] = group["requests"][:2]
        (self.root / "plan.json").write_text(json.dumps(matrix))
        result = report.report(self.root)
        for case in result["cases"]:
            if case["source"] != "bf16":
                self.assertTrue(case["errors"])

    def test_frozen_frame_and_temporal_error(self):
        import numpy as np

        ref = self.root / "ref"
        ref.mkdir()
        frames = np.arange(3, dtype=np.uint8)[:, None, None, None] * np.ones(
            (3, 8, 8, 3), dtype=np.uint8
        )
        # Adjacent reference changes are +10 and +10. The last test frame
        # freezes, so the temporal errors are 0 and 10 over two transitions.
        frames *= 10
        np.save(ref / "frames.npy", frames)
        frames[2] = frames[1]
        np.save(self.root / "frames.npy", frames)
        metrics = report.quality(ref, self.root)
        self.assertEqual(metrics["temporal_mae"], 5)
        self.assertEqual(metrics["frozen_at"], [2])
        self.assertEqual(metrics["worst_frame"], 2)
        self.assertEqual(metrics["MaxDiff"], 10)
        self.assertAlmostEqual(metrics["PSNR"], 32.902016, places=4)
        self.assertLess(metrics["SSIM"], 1)
