"""Diagnostic evidence survives a failed warmup without creating formal samples."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

NPU = Path(__file__).resolve().parents[2] / "diffusion/npu"


@unittest.skipUnless(
    importlib.util.find_spec("torch"), "transfer diagnostics need torch"
)
class WarmupTests(unittest.TestCase):
    def test_offload_error_survives_without_counting_a_formal_request(self):
        import torch

        sys.path.insert(0, str(NPU))
        try:
            from wan22_cache_warmup import WarmupTrace
        finally:
            sys.path.pop(0)

        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            session = Path(temp)
            trace = WarmupTrace(session, 5)
            use = SimpleNamespace(component_name="transformer_2")
            tensor = torch.empty(2, 3, device="meta")

            def finish(strategy, module, use, state):
                return module.to("cpu", non_blocking=False)

            with (
                self.assertRaisesRegex(NotImplementedError, "meta"),
                trace.request({"cfg_rank": 1, "sp_rank": 1}),
            ):
                trace.step(None, None, None, None, 3, torch.tensor(150), None)
                trace.expert(None, tensor, "transformer_2", None)
                trace.transfer("D2H", finish, None, tensor, use, None)
            path = session / "warmup" / "rank-5.jsonl"
            records = [json.loads(row) for row in path.read_text().splitlines()]
            failure = next(r for r in records if r["event"] == "copy_failed")
            self.assertEqual(failure["component"], "transformer_2")
            self.assertEqual(failure["direction"], "D2H")
            self.assertEqual((failure["step"], failure["timestep"]), (3, 150))
            self.assertEqual((failure["cfg_rank"], failure["sp_rank"]), (1, 1))
            self.assertFalse(failure["non_blocking"])
            self.assertEqual(failure["tensor_bytes"], 24)
            self.assertEqual(records[-1]["event"], "request_failed")
            self.assertFalse((session / "current").exists())
            before = path.read_text()
            trace.transfer("D2H", finish, None, torch.zeros(1), use, None)
            self.assertEqual(path.read_text(), before)
