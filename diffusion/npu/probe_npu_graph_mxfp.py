#!/usr/bin/env python3
"""Feasibility probe for Ascend NPU BreakableNPUGraph + MXFP8/MXFP4 capture.

Runs self-contained operator and BreakableCUDAGraph checks on Ascend NPU
without requiring model weights:
  - api: NPUGraph capture_begin modes, device module APIs, BF16 matmul replay
  - mxfp8: npu_dynamic_mx_quant + npu_quant_matmul capture & distinct-input replay
  - mxfp4: npu_dynamic_dual_level_mx_quant + FRACTAL_NZ + npu_dual_level_quant_matmul
  - breakable: BaseBreakableCudaGraphRunner + @eager_on_graph host-sync break
"""

from __future__ import annotations

import argparse
import inspect
import statistics
import time
import traceback
from dataclasses import dataclass
from typing import Any, Callable


ALL_CASES = ("api", "mxfp8", "mxfp4", "breakable")


@dataclass
class ProbeResult:
    case: str
    status: str  # PASS, FAIL, SKIP
    detail: str


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Probe torch.npu.NPUGraph compatibility with MXFP8/MXFP4 and BCG."
    )
    parser.add_argument("--device", default="npu:0", help="Target NPU device.")
    parser.add_argument(
        "--cases",
        default=",".join(ALL_CASES),
        help=f"Comma-separated subset of {','.join(ALL_CASES)}.",
    )
    parser.add_argument("--tokens", type=int, default=1024, help="Input token rows.")
    parser.add_argument(
        "--hidden",
        type=int,
        default=3072,
        help="Input hidden dimension (must be divisible by 512 for MXFP4).",
    )
    parser.add_argument("--out", type=int, default=3072, help="Output feature dim.")
    parser.add_argument(
        "--replays",
        type=int,
        default=3,
        help="Number of distinct-input replays to verify against eager.",
    )
    parser.add_argument(
        "--bench-iters",
        type=int,
        default=20,
        help="Iterations for quick eager vs replay median latency check.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    args = parser.parse_args(argv)
    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    unknown = [c for c in cases if c not in ALL_CASES]
    if unknown:
        parser.error(f"Unknown case(s): {', '.join(unknown)}")
    if args.hidden % 512 != 0:
        parser.error("--hidden must be divisible by 512 for dual-level MXFP4.")
    if args.replays < 1:
        parser.error("--replays must be >= 1.")
    if args.bench_iters < 1:
        parser.error("--bench-iters must be >= 1.")
    args.case_list = cases
    return args


def _compare_tensors(torch, actual, expected) -> tuple[float, float, bool]:
    """Return (max_abs_diff, cos_sim, exact_match) between two tensors."""
    a = actual.detach().float().reshape(-1)
    b = expected.detach().float().reshape(-1)
    max_abs = float((a - b).abs().max().item())
    exact = bool(torch.equal(actual, expected))
    denom = float(a.norm().item() * b.norm().item())
    if denom == 0.0:
        cos_sim = 1.0 if max_abs == 0.0 else 0.0
    else:
        cos_sim = float(torch.dot(a, b).item() / denom)
    return max_abs, cos_sim, exact


def _make_distinct_inputs(
    torch, device: str, count: int, tokens: int, hidden: int, seed: int
) -> list[Any]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    inputs = []
    for i in range(count):
        # Distinct scale and offset per replay to detect stale static buffers.
        t = torch.randn((tokens, hidden), generator=gen, dtype=torch.float32) * (1.0 + 0.25 * i)
        t = t + (0.1 * (i + 1))
        inputs.append(t.to(device=device, dtype=torch.bfloat16))
    return inputs


def _capture_and_verify_fn(
    torch,
    torch_npu,
    device: str,
    pool: Any,
    capture_kwargs: dict[str, Any],
    forward_fn: Callable[[Any], Any],
    static_x: Any,
    replay_inputs: list[Any],
) -> tuple[float, float, bool]:
    """Warmup, capture one NPUGraph with capture_kwargs, replay distinct inputs, and compare."""
    cap_stream = torch.npu.Stream(device=device)
    torch.npu.synchronize()
    with torch.npu.stream(cap_stream):
        for _ in range(2):
            _ = forward_fn(static_x)
    cap_stream.synchronize()
    torch.npu.synchronize()

    graph = torch_npu.NPUGraph()
    with torch.npu.stream(cap_stream):
        graph.capture_begin(pool=pool, **capture_kwargs)
        try:
            static_out = forward_fn(static_x)
        finally:
            graph.capture_end()
    torch.npu.synchronize()

    worst_diff = 0.0
    worst_cos = 1.0
    all_exact = True
    for live_x in replay_inputs:
        static_x.copy_(live_x)
        graph.replay()
        torch.npu.synchronize()
        replay_out = static_out.clone()
        eager_out = forward_fn(live_x)
        torch.npu.synchronize()
        diff, cos_sim, exact = _compare_tensors(torch, replay_out, eager_out)
        worst_diff = max(worst_diff, diff)
        worst_cos = min(worst_cos, cos_sim)
        all_exact = all_exact and exact
    return worst_diff, worst_cos, all_exact


def _make_mxfp8_forward(torch, torch_npu, hidden: int, out_dim: int, device: str, seed: int):
    """Build MXFP8 forward matching NPUMXFP8LinearMethod / ModelSlimMXFP8Scheme."""
    gen = torch.Generator(device="cpu").manual_seed(seed + 101)
    w = (torch.randn((out_dim, hidden), generator=gen, dtype=torch.float32) * 0.05).to(
        device=device, dtype=torch.bfloat16
    )
    bias = (torch.randn((out_dim,), generator=gen, dtype=torch.float32) * 0.01).to(
        device=device, dtype=torch.float32
    )
    qw, w_scale = torch_npu.npu_dynamic_mx_quant(w, dst_type=torch_npu.float8_e4m3fn)
    # Keep strided transpose views without .contiguous(), matching NPUMXFP8LinearMethod.
    w_t = qw.transpose(0, 1)
    w_scale_t = w_scale.transpose(0, 1)

    def forward_fn(x: Any) -> Any:
        qx, x_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch_npu.float8_e4m3fn)
        return torch_npu.npu_quant_matmul(
            qx,
            w_t,
            w_scale_t,
            scale_dtype=torch_npu.float8_e8m0fnu,
            pertoken_scale=x_scale,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            bias=bias,
            output_dtype=torch.bfloat16,
            group_sizes=[1, 1, 32],
        )

    return forward_fn


def _make_mxfp4_forward(torch, torch_npu, hidden: int, out_dim: int, device: str, seed: int):
    """Build MXFP4 forward matching NPUMXFP4DiffusionLinearMethod."""
    gen = torch.Generator(device="cpu").manual_seed(seed + 202)
    w = (torch.randn((out_dim, hidden), generator=gen, dtype=torch.float32) * 0.05).to(
        device=device, dtype=torch.bfloat16
    )
    bias = (torch.randn((out_dim,), generator=gen, dtype=torch.float32) * 0.01).to(
        device=device, dtype=torch.float32
    )
    qw, w_dual_scale, w_scale = torch_npu.npu_dynamic_dual_level_mx_quant(
        w, smooth_scale=None
    )
    qw_nz = torch_npu.npu_format_cast(
        qw.view(torch.int8), 29, customize_dtype=torch.int8
    )
    w_dual_scale = w_dual_scale.squeeze(-1).transpose(0, 1).contiguous()

    def forward_fn(x: Any) -> Any:
        qx, act_l0, act_l1 = torch_npu.npu_dynamic_dual_level_mx_quant(
            x, smooth_scale=None
        )
        return torch_npu.npu_dual_level_quant_matmul(
            qx,
            qw_nz,
            act_l0,
            w_dual_scale,
            act_l1,
            w_scale,
            bias=bias,
            output_dtype=torch.bfloat16,
        )

    return forward_fn


def _probe_api(
    torch, torch_npu, args: argparse.Namespace
) -> tuple[ProbeResult, dict[str, Any]]:
    device_name = torch.npu.get_device_name(args.device)
    print(f"[env] torch={torch.__version__} torch_npu={torch_npu.__version__} device={args.device} ({device_name})")

    try:
        sig = inspect.signature(torch_npu.NPUGraph.capture_begin)
        print(f"[api] NPUGraph.capture_begin signature: {sig}")
    except (ValueError, TypeError) as exc:
        print(f"[api] NPUGraph.capture_begin signature unavailable: {exc}")

    dev_mod = torch.get_device_module(args.device)
    required_attrs = ("graph_pool_handle", "Stream", "is_current_stream_capturing")
    missing_attrs = [a for a in required_attrs if not hasattr(dev_mod, a)]
    has_weak_ref = hasattr(torch_npu, "_C") and hasattr(torch_npu._C, "_weak_ref_tensor")
    print(
        f"[api] device_module={getattr(dev_mod, '__name__', dev_mod)} "
        f"missing={missing_attrs} weak_ref_tensor={has_weak_ref}"
    )
    if missing_attrs:
        return (
            ProbeResult("api", "FAIL", f"device_module missing {missing_attrs}"),
            {},
        )

    pool = dev_mod.graph_pool_handle()
    mode_candidates: list[tuple[str, dict[str, Any]]] = [
        ("global", {"capture_error_mode": "global"}),
        ("thread_local", {"capture_error_mode": "thread_local"}),
        ("default(no error_mode)", {}),
    ]
    working_modes: list[tuple[str, dict[str, Any]]] = []
    mode_errors: list[str] = []

    static_x = torch.randn((args.tokens, args.hidden), device=args.device, dtype=torch.bfloat16)
    weight = torch.randn((args.hidden, args.out), device=args.device, dtype=torch.bfloat16) * 0.02
    replay_inputs = _make_distinct_inputs(
        torch, args.device, args.replays, args.tokens, args.hidden, args.seed
    )

    bf16_metrics: tuple[float, float, bool] | None = None
    for label, cap_kwargs in mode_candidates:
        try:
            metrics = _capture_and_verify_fn(
                torch,
                torch_npu,
                args.device,
                pool,
                cap_kwargs,
                lambda x: torch.matmul(x, weight),
                static_x.clone(),
                replay_inputs,
            )
            working_modes.append((label, cap_kwargs))
            if bf16_metrics is None:
                bf16_metrics = metrics
            print(f"[api] capture_begin mode={label}: OK (diff={metrics[0]:.3e}, cos={metrics[1]:.6f})")
        except Exception as exc:
            mode_errors.append(f"{label}: {type(exc).__name__}: {exc}")
            print(f"[api] capture_begin mode={label}: FAILED ({type(exc).__name__}: {exc})")

    if not working_modes:
        return (
            ProbeResult("api", "FAIL", "; ".join(mode_errors)),
            {},
        )

    chosen_label, chosen_kwargs = working_modes[0]
    ok_names = ",".join(name for name, _ in working_modes)
    assert bf16_metrics is not None
    detail = (
        f"modes=[{ok_names}] chosen={chosen_label} weak_ref={has_weak_ref} "
        f"bf16_diff={bf16_metrics[0]:.3e} cos={bf16_metrics[1]:.6f}"
    )
    return ProbeResult("api", "PASS", detail), chosen_kwargs


def _run_linear_probe(
    case_name: str,
    make_forward_fn: Callable[..., Callable[[Any], Any]],
    torch,
    torch_npu,
    args: argparse.Namespace,
    capture_kwargs: dict[str, Any],
) -> ProbeResult:
    forward_fn = make_forward_fn(torch, torch_npu, args.hidden, args.out, args.device, args.seed)
    pool = torch.get_device_module(args.device).graph_pool_handle()
    static_x = torch.randn((args.tokens, args.hidden), device=args.device, dtype=torch.bfloat16)
    replay_inputs = _make_distinct_inputs(
        torch, args.device, args.replays, args.tokens, args.hidden, args.seed
    )
    diff, cos_sim, exact = _capture_and_verify_fn(
        torch,
        torch_npu,
        args.device,
        pool,
        capture_kwargs,
        forward_fn,
        static_x,
        replay_inputs,
    )
    print(
        f"[{case_name}] replays={args.replays} max_abs_diff={diff:.3e} "
        f"min_cos_sim={cos_sim:.6f} exact_match={exact}"
    )
    if cos_sim < 0.999 or diff > 1e-1:
        return ProbeResult(
            case_name,
            "FAIL",
            f"numerical mismatch: max_abs_diff={diff:.3e}, cos_sim={cos_sim:.6f}",
        )
    return ProbeResult(
        case_name,
        "PASS",
        f"diff={diff:.3e} cos={cos_sim:.6f} exact={exact}",
    )


def _median_ms(torch, fn: Callable[[], Any], iters: int) -> float:
    for _ in range(3):
        _ = fn()
    torch.npu.synchronize()
    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = fn()
        torch.npu.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times_ms)


def _probe_breakable(
    torch,
    torch_npu,
    args: argparse.Namespace,
    mxfp8_ok: bool,
    mxfp4_ok: bool,
) -> ProbeResult:
    try:
        from sglang.multimodal_gen.runtime.breakable_cuda_graph.runner import (
            BaseBreakableCudaGraphRunner,
        )
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
            eager_on_graph,
        )
    except ImportError as exc:
        return ProbeResult("breakable", "SKIP", f"sglang not importable: {exc}")

    class SyntheticBreakBlock(torch.nn.Module):
        def __init__(self, fn1, fn2) -> None:
            super().__init__()
            self.fn1 = fn1
            self.fn2 = fn2
            self.break_calls = 0

        @eager_on_graph(output_factory=lambda self, x: torch.empty_like(x))
        def _eager_attn_break(self, x: Any) -> Any:
            # Intentional host sync: fails inside graph capture if break did not trigger.
            _ = float(x.flatten()[0].item())
            self.break_calls += 1
            return torch.nn.functional.silu(x)

        def forward(self, x: Any) -> Any:
            h = self.fn1(x)
            h = self._eager_attn_break(h)
            return self.fn2(h)

    sub_configs: list[tuple[str, Callable[..., Callable[[Any], Any]]]] = []
    if mxfp8_ok:
        sub_configs.append(("mxfp8", _make_mxfp8_forward))
    if mxfp4_ok:
        sub_configs.append(("mxfp4", _make_mxfp4_forward))
    if not sub_configs:
        def _make_bf16(torch, _npu, hidden: int, out_dim: int, device: str, seed: int):
            gen = torch.Generator(device="cpu").manual_seed(seed + 303)
            w = (torch.randn((hidden, out_dim), generator=gen, dtype=torch.float32) * 0.02).to(
                device=device, dtype=torch.bfloat16
            )
            return lambda x: torch.matmul(x, w)

        sub_configs.append(("bf16", _make_bf16))

    replay_inputs = _make_distinct_inputs(
        torch, args.device, args.replays, args.tokens, args.hidden, args.seed
    )
    device_obj = torch.device(args.device)
    summaries: list[str] = []

    for mode_name, factory in sub_configs:
        fn1 = factory(torch, torch_npu, args.hidden, args.hidden, args.device, args.seed)
        fn2 = factory(torch, torch_npu, args.hidden, args.out, args.device, args.seed + 17)
        mod = SyntheticBreakBlock(fn1, fn2)
        runner = BaseBreakableCudaGraphRunner(mod, device_obj)

        sample_x = replay_inputs[0].clone()
        ok = runner.capture(x=sample_x)
        if not ok or len(runner.entries) != 1:
            return ProbeResult(
                "breakable",
                "FAIL",
                f"{mode_name} runner.capture returned ok={ok}, entries={len(runner.entries)}",
            )

        entry = next(iter(runner.entries.values()))
        if entry.num_segments != 2 or len(entry.graph._break_fns) != 1:
            return ProbeResult(
                "breakable",
                "FAIL",
                f"{mode_name} expected 2 segments & 1 break, got "
                f"segments={entry.num_segments}, breaks={len(entry.graph._break_fns)}",
            )

        worst_diff = 0.0
        worst_cos = 1.0
        for live_x in replay_inputs:
            breaks_before = mod.break_calls
            replay_out = runner(x=live_x)
            torch.npu.synchronize()
            if mod.break_calls != breaks_before + 1:
                return ProbeResult(
                    "breakable",
                    "FAIL",
                    f"{mode_name} break_calls did not increment on replay",
                )
            eager_out = mod(x=live_x)
            torch.npu.synchronize()
            diff, cos_sim, _ = _compare_tensors(torch, replay_out, eager_out)
            worst_diff = max(worst_diff, diff)
            worst_cos = min(worst_cos, cos_sim)

        eager_ms = _median_ms(torch, lambda: mod(x=replay_inputs[0]), args.bench_iters)
        replay_ms = _median_ms(torch, lambda: runner(x=replay_inputs[0]), args.bench_iters)
        print(
            f"[breakable:{mode_name}] segments={entry.num_segments} breaks={len(entry.graph._break_fns)} "
            f"diff={worst_diff:.3e} cos={worst_cos:.6f} "
            f"eager_med={eager_ms:.3f}ms replay_med={replay_ms:.3f}ms"
        )
        if worst_cos < 0.999 or worst_diff > 1e-1:
            return ProbeResult(
                "breakable",
                "FAIL",
                f"{mode_name} numerical mismatch: diff={worst_diff:.3e} cos={worst_cos:.6f}",
            )
        summaries.append(
            f"{mode_name}(seg={entry.num_segments},diff={worst_diff:.2e},"
            f"eager={eager_ms:.2f}ms,replay={replay_ms:.2f}ms)"
        )

    return ProbeResult("breakable", "PASS", "; ".join(summaries))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    import torch
    import torch_npu

    if not torch.npu.is_available():
        print("ERROR: torch.npu.is_available() is False.", flush=True)
        return 1
    torch.npu.set_device(args.device)

    results: list[ProbeResult] = []
    capture_kwargs: dict[str, Any] = {}
    mxfp8_ok = False
    mxfp4_ok = False

    if "api" in args.case_list:
        try:
            res, capture_kwargs = _probe_api(torch, torch_npu, args)
            results.append(res)
        except Exception as exc:
            traceback.print_exc()
            results.append(ProbeResult("api", "FAIL", f"{type(exc).__name__}: {exc}"))

    if "mxfp8" in args.case_list:
        try:
            res = _run_linear_probe(
                "mxfp8", _make_mxfp8_forward, torch, torch_npu, args, capture_kwargs
            )
            mxfp8_ok = res.status == "PASS"
            results.append(res)
        except Exception as exc:
            traceback.print_exc()
            results.append(ProbeResult("mxfp8", "FAIL", f"{type(exc).__name__}: {exc}"))

    if "mxfp4" in args.case_list:
        try:
            res = _run_linear_probe(
                "mxfp4", _make_mxfp4_forward, torch, torch_npu, args, capture_kwargs
            )
            mxfp4_ok = res.status == "PASS"
            results.append(res)
        except Exception as exc:
            traceback.print_exc()
            results.append(ProbeResult("mxfp4", "FAIL", f"{type(exc).__name__}: {exc}"))

    if "breakable" in args.case_list:
        try:
            results.append(
                _probe_breakable(torch, torch_npu, args, mxfp8_ok, mxfp4_ok)
            )
        except Exception as exc:
            traceback.print_exc()
            results.append(
                ProbeResult("breakable", "FAIL", f"{type(exc).__name__}: {exc}")
            )

    print("\n=== NPU Graph Probe Summary ===")
    print(f"{'CASE':<12} {'STATUS':<8} DETAIL")
    print("-" * 72)
    for res in results:
        print(f"{res.case:<12} {res.status:<8} {res.detail}")

    return 1 if any(r.status == "FAIL" for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
