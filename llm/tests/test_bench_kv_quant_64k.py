"""CPU/mock unit tests for llm/mlx/bench_kv_quant_64k.py and run_kv_quant_eval.sh."""

from __future__ import annotations

import importlib.util
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "llm/mlx/bench_kv_quant_64k.py"
SHELL_SCRIPT = ROOT / "llm/mlx/run_kv_quant_eval.sh"


def _load_module():
    spec = importlib.util.spec_from_file_location("bench_kv_quant_64k", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class BenchKvQuantCliAndMemoryTests(unittest.TestCase):
    def test_parse_args_defaults_and_overrides(self):
        mod = _load_module()
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_MLX_MODEL_PATH", None)
            args = mod.parse_args([])
        self.assertEqual(
            args.model_path, "/Users/tallmessiwu/Codes/model-weights/Qwen3-0.6B-4bit"
        )
        self.assertEqual(args.seq_len, 65536)
        self.assertEqual(args.chunk_size, 512)
        self.assertEqual(args.decode_steps, 16)
        self.assertEqual(args.kv_dtypes, ["auto", "mlx_q8", "mlx_q4"])
        self.assertEqual(args.report, "../tmp/r35-impl/bench/r35d_m5_report.md")
        self.assertIsNone(args.niah_lengths)
        self.assertEqual(args.niah_depths, [0.1, 0.5, 0.9])
        self.assertEqual(args.paged_ppl_steps, 512)
        self.assertFalse(args.skip_32b_geometry)

        with patch.dict(os.environ, {"SGLANG_MLX_MODEL_PATH": "../tmp/custom_model"}):
            env_args = mod.parse_args(
                [
                    "--seq-len",
                    "32768",
                    "--chunk-size",
                    "256",
                    "--decode-steps",
                    "8",
                    "--kv-dtypes",
                    "auto,mlx_q4",
                    "--niah-lengths",
                    "65536",
                    "--niah-depths",
                    "0.25,0.75",
                    "--paged-ppl-steps",
                    "128",
                    "--report",
                    "../tmp/r35-impl/bench/custom.md",
                    "--skip-32b-geometry",
                ]
            )
        self.assertEqual(env_args.model_path, "../tmp/custom_model")
        self.assertEqual(env_args.seq_len, 32768)
        self.assertEqual(env_args.chunk_size, 256)
        self.assertEqual(env_args.decode_steps, 8)
        self.assertEqual(env_args.kv_dtypes, ["auto", "mlx_q4"])
        self.assertEqual(env_args.niah_lengths, [65536])
        self.assertEqual(env_args.niah_depths, [0.25, 0.75])
        self.assertEqual(env_args.paged_ppl_steps, 128)
        self.assertEqual(env_args.report, "../tmp/r35-impl/bench/custom.md")
        self.assertTrue(env_args.skip_32b_geometry)

        with self.assertRaises(ValueError):
            mod.parse_args(["--kv-dtypes", "auto,fp8"])

    def test_extract_max_position_embeddings_and_hybrid_single_copy_check(self):
        mod = _load_module()
        self.assertEqual(
            mod.extract_max_position_embeddings({"max_position_embeddings": 40960}),
            40960,
        )
        self.assertEqual(
            mod.extract_max_position_embeddings(
                {"text_config": {"max_position_embeddings": 262144}}
            ),
            262144,
        )

        class _AuxCache:
            pass

        class _FullCache:
            def __init__(self, offset: int):
                self.keys = None
                self.values = None
                self._materialized_offset = 0
                self.offset = offset

        hybrid_caches = [_AuxCache(), _FullCache(128), _AuxCache(), _FullCache(128)]
        self.assertTrue(
            mod._verify_single_copy_cache(hybrid_caches, 128, full_layer_indices=(1, 3))
        )
        self.assertFalse(mod._verify_single_copy_cache(hybrid_caches, 128))

    def test_vm_stat_and_swapusage_parsing_and_delta(self):
        mod = _load_module()
        vm_before = (
            "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
            "Pages free:                                  1757417.\n"
            "Pageouts:                                       1884.\n"
            "Swapins:                                         452.\n"
            "Swapouts:                                       2120.\n"
        )
        vm_after = (
            "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
            "Pages free:                                  1700000.\n"
            "Pageouts:                                       1889.\n"
            "Swapins:                                         452.\n"
            "Swapouts:                                       2120.\n"
        )
        swap_before = "vm.swapusage: total = 1024.00M  used = 33.12M  free = 990.88M  (encrypted)\n"
        swap_after = "vm.swapusage: total = 1024.00M  used = 33.12M  free = 990.88M  (encrypted)\n"
        snap_before = mod.parse_host_memory_snapshot(vm_before, swap_before)
        snap_after = mod.parse_host_memory_snapshot(vm_after, swap_after)
        delta = mod.diff_host_memory(
            before=snap_before,
            after=snap_after,
            active_bytes=4 * 1024**3,
            peak_bytes=8 * 1024**3,
            working_set_budget_bytes=40200896512,
        )
        self.assertEqual(delta.page_size_bytes, 16384)
        self.assertEqual(delta.pageouts_delta, 5)
        self.assertEqual(delta.swapouts_delta, 0)
        self.assertAlmostEqual(delta.swap_used_delta_mb, 0.0, places=3)
        self.assertTrue(delta.zero_swap)
        self.assertEqual(delta.active_bytes, 4 * 1024**3)
        self.assertEqual(delta.peak_bytes, 8 * 1024**3)
        self.assertAlmostEqual(
            delta.working_set_utilization_pct,
            (8 * 1024**3) / 40200896512 * 100.0,
            places=3,
        )


class BenchKvQuantGeometryTests(unittest.TestCase):
    def test_32b_geometry_64k_pool_sizes_and_headroom(self):
        mod = _load_module()
        budget_bytes = 40200896512  # 37.44 GiB on M5 Pro 48 GiB
        expected = {
            "auto": (262144, 16.00),
            "mlx_q8": (139264, 8.50),
            "mlx_q4": (73728, 4.50),
        }
        for kv_dtype, (exp_slot_bytes, exp_gib) in expected.items():
            geom = mod.compute_kv_pool_geometry(
                num_layers=64,
                n_kv_heads=8,
                head_dim=128,
                dtype_bytes=2,
                seq_len=65536,
                kv_dtype=kv_dtype,
                weight_budget_gib=18.4,
                working_set_budget_bytes=budget_bytes,
            )
            self.assertEqual(geom.bytes_per_slot, exp_slot_bytes)
            self.assertAlmostEqual(geom.pool_bytes / 1024**3, exp_gib, places=4)
            self.assertAlmostEqual(geom.simulated_total_gib, 18.4 + exp_gib, places=3)
            self.assertAlmostEqual(
                geom.headroom_gib,
                budget_bytes / 1024**3 - (18.4 + exp_gib),
                places=3,
            )


class BenchKvQuantPplTests(unittest.TestCase):
    def test_ppl_corpus_is_deterministic_and_substantive(self):
        mod = _load_module()
        text_a = mod.build_ppl_corpus_text()
        text_b = mod.build_ppl_corpus_text()
        self.assertEqual(text_a, text_b)
        self.assertGreater(len(text_a), 10000)

    def test_compute_ppl_and_relative_delta(self):
        mod = _load_module()
        ppl_auto = mod.compute_ppl_from_nll(total_nll=1000.0 * 2.0, token_count=1000)
        ppl_q8 = mod.compute_ppl_from_nll(total_nll=1000.0 * 2.01, token_count=1000)
        self.assertAlmostEqual(ppl_auto, 7.38905609893065, places=6)
        delta_pct = mod.compute_relative_delta_pct(ppl_q8, ppl_auto)
        self.assertAlmostEqual(
            delta_pct, (ppl_q8 - ppl_auto) / ppl_auto * 100.0, places=6
        )


class _DummyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [ord(ch) % 250 + 1 for ch in text]


class BenchKvQuantNiahTests(unittest.TestCase):
    def test_build_niah_prompt_ids_exact_length_and_depth_placement(self):
        mod = _load_module()
        tok = _DummyTokenizer()
        for depth in (0.1, 0.5, 0.9):
            prompt_ids, needle_pos = mod.build_niah_prompt_ids(
                tok, target_len=2048, depth=depth, passkey="739104"
            )
            self.assertEqual(len(prompt_ids), 2048)
            self.assertAlmostEqual(needle_pos / 2048, depth, delta=0.05)

        with self.assertRaises(ValueError):
            mod.build_niah_prompt_ids(tok, target_len=16, depth=0.5, passkey="739104")

    def test_grade_niah_response_exact_digits_before_eos(self):
        mod = _load_module()
        self.assertTrue(
            mod.grade_niah_response(
                "739104.<|im_end|>\n<|endoftext|>ignored 111111", "739104"
            )
        )
        self.assertFalse(mod.grade_niah_response("7391049<|im_end|>", "739104"))
        self.assertFalse(mod.grade_niah_response("123456<|im_end|>739104", "739104"))


class BenchKvQuantReportAndShellTests(unittest.TestCase):
    def test_render_markdown_report_separates_tiers_and_32b_note(self):
        mod = _load_module()
        mem = mod.RunMemoryDelta(
            active_bytes=int(2.29 * 1024**3),
            peak_bytes=int(5.72 * 1024**3),
            working_set_budget_bytes=40200896512,
            working_set_utilization_pct=15.28,
            page_size_bytes=16384,
            pageouts_delta=0,
            swapouts_delta=0,
            swap_used_delta_mb=0.0,
            zero_swap=True,
        )
        geom = mod.compute_kv_pool_geometry(
            num_layers=64,
            n_kv_heads=8,
            head_dim=128,
            dtype_bytes=2,
            seq_len=65536,
            kv_dtype="mlx_q4",
            weight_budget_gib=18.4,
            working_set_budget_bytes=40200896512,
        )
        report = mod.BenchmarkReport(
            metadata={
                "device_name": "Apple M5 Pro",
                "ram_gib": 48.0,
                "working_set_budget_gib": 37.44,
                "mlx_version": "0.32.4",
                "macos_version": "27.2.1",
                "model_path": "/Users/tallmessiwu/Codes/model-weights/Qwen3-0.6B-4bit",
                "max_position_embeddings": 40960,
                "chunk_size": 512,
                "decode_steps": 16,
                "seq_len": 65536,
                "worktree_commit": "7f44c1bea14",
            },
            e2e_64k=[
                mod.E2EBenchResult(
                    kv_dtype="mlx_q4",
                    seq_len=65536,
                    bytes_per_slot=32256,
                    pool_bytes=65617 * 32256,
                    prefill_time_s=65.97,
                    prefill_tok_per_s=993.4,
                    decode_time_s=0.339,
                    decode_tok_per_s=47.2,
                    single_copy_verified=True,
                    memory=mem,
                )
            ],
            ppl=[
                mod.PplBenchResult(
                    kv_dtype="mlx_q4",
                    prefill_tokens=2348,
                    prefill_ppl=14.20,
                    prefill_delta_pct=1.4,
                    paged_decode_steps=512,
                    paged_decode_ppl=14.35,
                    paged_decode_delta_pct=1.8,
                    memory=mem,
                )
            ],
            niah=[
                mod.NiahCaseResult(
                    kv_dtype="mlx_q4",
                    seq_len=32768,
                    depth=0.5,
                    passkey="739104",
                    passed=True,
                    response_preview="739104.",
                    exceeds_native_context=False,
                    memory=mem,
                )
            ],
            geometry_32b=[
                mod.Geometry32BResult(
                    geometry=geom,
                    actual_pool_bytes=geom.pool_bytes + geom.bytes_per_slot,
                    decode_step_ms=42.5,
                    decode_tok_per_s=23.5,
                    effective_kv_bw_gb_s=113.7,
                    memory=mem,
                )
            ],
        )
        md = mod.render_markdown_report(report)
        self.assertIn("Tier 3", md)
        self.assertIn("Tier 2", md)
        self.assertIn("27B", md)
        self.assertIn("max_position_embeddings=40960", md)
        self.assertIn("mlx_q4", md)
        self.assertIn("32256", md)
        self.assertIn("739104", md)
        self.assertIn("4.50", md)

    def test_shell_launcher_env_and_default_report_from_llm_cwd(self):
        self.assertTrue(SHELL_SCRIPT.exists())
        mode = SHELL_SCRIPT.stat().st_mode
        self.assertTrue(bool(mode & stat.S_IXUSR))
        tmp_parent = ROOT / "tmp"
        tmp_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp_parent) as td:
            td_path = Path(td)
            capture_json = td_path / "captured.json"
            fake_py = td_path / "fake_python.sh"
            fake_py.write_text(
                "#!/usr/bin/env bash\n"
                f"{sys.executable} -c "
                "'import json, os, sys; "
                'open(sys.argv[1], "w").write(json.dumps({'
                '"argv": sys.argv[2:], '
                '"cwd": os.getcwd(), '
                '"tmpdir": os.environ.get("TMPDIR", ""), '
                '"pythonpath": os.environ.get("PYTHONPATH", "")'
                "}))' "
                f'"{capture_json}" "$@"\n'
            )
            fake_py.chmod(0o755)
            env = os.environ.copy()
            env["SGLANG_MLX_PYTHON"] = str(fake_py)
            env.pop("PYTHONPATH", None)
            proc = subprocess.run(
                ["bash", "./mlx/run_kv_quant_eval.sh", "--skip-32b-geometry"],
                cwd=ROOT / "llm",
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            del proc
            captured = json.loads(capture_json.read_text())
            self.assertTrue(
                captured["argv"][0].endswith("llm/mlx/bench_kv_quant_64k.py")
            )
            self.assertIn("--skip-32b-geometry", captured["argv"])
            self.assertIn("--report", captured["argv"])
            report_idx = captured["argv"].index("--report") + 1
            self.assertIn(
                "tmp/r35-impl/bench/r35d_m5_report.md", captured["argv"][report_idx]
            )
            self.assertFalse(captured["tmpdir"].startswith("/tmp"))
            self.assertIn("sglang/mlx_quantized_kv_pool/python", captured["pythonpath"])
            self.assertIn("sglang/kernels/aot/python", captured["pythonpath"])


class BenchKvQuantDriverContractTests(unittest.TestCase):
    def test_run_chunked_prefill_and_decode_drives_needs_logits_only_last_chunk(self):
        mod = _load_module()
        calls = []

        class _FakeR2T:
            def __init__(self, row_width: int):
                self.row_width = row_width
                self.rows = [[0] * row_width for _ in range(2)]

            def set_slots(self, row: int, slots: list[int]) -> None:
                self.rows[row][: len(slots)] = list(slots)

        class _FakeCache:
            def __init__(self):
                self.keys = None
                self.values = None
                self._materialized_offset = 0
                self.offset = 0

        class _FakeRunner:
            def __init__(self):
                self._req_caches = {}
                self._removed = []
                self._cache_layout = mod.SimpleNamespace(
                    full_attention_layer_indices=(0,)
                )

            def prefill(
                self,
                req_id,
                new_token_ids,
                full_token_ids,
                prefix_slot_ids,
                new_slot_ids,
                req_pool_idx,
                req=None,
                needs_logits=True,
            ):
                calls.append(("prefill", len(new_token_ids), needs_logits))
                cache = _FakeCache()
                cache.offset = len(new_token_ids)
                self._req_caches[req_id] = [cache]
                self._req = req
                return 101

            def extend(self, req_id, new_token_ids, new_slot_ids, needs_logits=True):
                calls.append(("extend", len(new_token_ids), needs_logits))
                self._req_caches[req_id][0].offset += len(new_token_ids)
                return 202

            def decode_batch(self, req_ids):
                calls.append(("decode", self._req.kv.kv_allocated_len))
                self._req_caches[req_ids[0]][0].offset += 1
                return [303]

            def remove_request(self, req_id):
                self._removed.append(req_id)

        r2t = _FakeR2T(row_width=128)
        runner = _FakeRunner()
        res = mod.run_chunked_prefill_and_decode(
            runner=runner,
            r2t_setter=r2t.set_slots,
            req_id="req0",
            prompt_ids=list(range(10)),
            chunk_size=4,
            decode_steps=3,
        )
        self.assertEqual(
            calls,
            [
                ("prefill", 4, False),
                ("extend", 4, False),
                ("extend", 2, True),
                ("decode", 11),
                ("decode", 12),
                ("decode", 13),
            ],
        )
        self.assertTrue(res.single_copy_verified)
        self.assertEqual(res.generated_tokens, [202, 303, 303, 303])
        self.assertEqual(runner._removed, ["req0"])


if __name__ == "__main__":
    unittest.main()
