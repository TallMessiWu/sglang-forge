"""CPU checks for the HiFloat8 probe. No Ascend libraries or devices needed."""

import importlib.util
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None


SCRIPT = Path(__file__).resolve().parents[1] / "npu/probe_moe_hif8.py"
spec = importlib.util.spec_from_file_location("probe_moe_hif8", SCRIPT)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class CliTests(unittest.TestCase):
    def test_legacy_wheel_reports_missing_api_before_device_init(self):
        with (
            patch.dict(
                sys.modules, {"torch_npu": SimpleNamespace(__version__="legacy")}
            ),
            patch.object(sys, "argv", [str(SCRIPT)]),
            patch.dict(os.environ, {"WORLD_SIZE": "1", "LOCAL_WORLD_SIZE": "1"}),
            self.assertRaisesRegex(RuntimeError, r"legacy.*torch_npu\.hifloat8"),
        ):
            probe.main()

    def test_unsupported_topology_rejected_before_device_init(self):
        for world, local in (("4", "4"), ("2", "1")):
            result = subprocess.run(
                [sys.executable, "-S", str(SCRIPT)],
                env=os.environ | {"WORLD_SIZE": world, "LOCAL_WORLD_SIZE": local},
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("单机", result.stderr)


@unittest.skipUnless(torch is not None, "CPU torch required")
class RoutingTests(unittest.TestCase):
    def test_ignore_placeholder_scale_and_invert_shared_multiplier(self):
        x = torch.arange(1, 5, dtype=torch.bfloat16).view(4, 1)

        def route(x, ids, *, scale, quant_mode, **kwargs):
            self.assertEqual(ids.tolist(), [[0], [1], [0], [1]])
            if quant_mode == 7:
                self.assertEqual(scale.tolist(), [2.0])
            else:
                self.assertEqual(quant_mode, 6)
                self.assertIsNone(scale)
            return (
                torch.tensor([[1], [3], [2], [4]], dtype=torch.uint8),
                torch.tensor([0, 2, 1, 3], dtype=torch.int32),
                torch.tensor([2, 2]),
                torch.full((4,), float("nan")),
            )

        api = SimpleNamespace(npu_moe_init_routing_v2=route)
        for mode, expected in ((6, 1.0), (7, 0.5)):
            with self.subTest(mode=mode):
                payload, scales, descale = probe.route(api, x, mode)
                self.assertEqual(payload.flatten().tolist(), [1, 3, 2, 4])
                self.assertIsNone(scales)
                self.assertEqual(descale, expected)

    def test_per_token_scale_follows_expert_order_and_rejects_fallback(self):
        x = torch.arange(1, 7, dtype=torch.bfloat16).view(6, 1)
        data = torch.zeros_like(x, dtype=torch.uint8)
        mapping = torch.tensor([0, 3, 1, 4, 2, 5], dtype=torch.int32)
        counts = torch.tensor([3, 3])
        scales = torch.tensor([1, 3, 5, 2, 4, 6]) / 32768
        api = SimpleNamespace(npu_moe_init_routing_v2=lambda *a, **k: outputs)
        outputs = (data, mapping, counts, scales)
        self.assertTrue(torch.equal(probe.route(api, x, 8)[1], scales))
        for outputs in (
            (x, mapping, counts, scales),
            (data, mapping.flip(0), counts, scales),
            (data, mapping, torch.tensor([3, 6]), scales),
            (data, mapping, counts, scales.flip(0)),
            (data, mapping, counts, scales.to(torch.bfloat16)),
            (data, mapping, counts, None),
        ):
            with self.assertRaises(ValueError):
                probe.route(api, x, 8)

    def test_signed_identity_oracle_distinguishes_rank_expert_and_scale(self):
        a, b = probe.tokens(0), probe.tokens(1)
        output = -torch.cat([a[1::2], b[1::2]])
        self.assertEqual(probe.check_result(output, rank=1, world=2)["relative_rms"], 0)
        for wrong in (-output, output.roll(1, dims=0), output / 2):
            with self.assertRaises(ValueError):
                probe.check_result(wrong, rank=1, world=2)
