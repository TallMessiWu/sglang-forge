#!/usr/bin/env python3
"""Ascend multi-NPU Ulysses SP low-bit communication quantization micro-benchmark.

Compares BF16 vs FP8 vs INT8 Ulysses Q/K/V all-to-all exchanges:
  - Wire bytes & compression ratio vs BF16
  - Quantize + pack latency, collective all-to-all latency, dequantize latency,
    total exchange latency & speedup vs BF16
  - Numerical fidelity (cosine similarity and relative RMS) vs BF16 baseline

Usage on Ascend NPU (e.g. 4-card or 8-card):
    torchrun --standalone --nproc_per_node=4 \\
        diffusion/npu/probe_npu_sp_comm_quant.py

Usage for local CPU smoke check (no NPU / torchrun required):
    python3 diffusion/npu/probe_npu_sp_comm_quant.py --cpu-smoke
"""

from __future__ import annotations

import argparse
import os
import statistics
import time
from dataclasses import dataclass

import torch
import torch.distributed as dist

from sglang.multimodal_gen.runtime.layers.attention.npu_comm_quant import (
    dequantize_unpack_records,
    npu_comm_quant_mode_supported,
    quantize_pack_records,
    record_bytes,
)

DEFAULT_SHAPES: tuple[tuple[str, int, int, int], ...] = (
    ("wan2.1-14b-720p", 75600, 40, 128),
    ("wan2.1-14b-480p", 32760, 40, 128),
    ("wan2.1-1.3b-480p", 32760, 12, 128),
)
CPU_SMOKE_SHAPES: tuple[tuple[str, int, int, int], ...] = (
    ("cpu-smoke-u2", 64, 4, 128),
)
ALL_MODES: tuple[str, ...] = ("bf16", "fp8", "int8")


@dataclass
class BenchRow:
    shape_name: str
    mode: str
    status: str
    wire_bytes: int
    wire_ratio: float
    quant_ms: float
    comm_ms: float
    dequant_ms: float
    total_ms: float
    speedup: float
    cos_sim: float
    rel_rms: float


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Micro-benchmark BF16 vs FP8 vs INT8 Ulysses SP all-to-all on Ascend NPU."
    )
    parser.add_argument(
        "--modes",
        default="bf16,fp8,int8",
        help="Comma-separated modes to benchmark (subset of bf16,fp8,int8).",
    )
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size B.")
    parser.add_argument(
        "--seq-len",
        type=int,
        default=0,
        help="Custom global sequence length S_global (overrides preset shapes when > 0).",
    )
    parser.add_argument("--heads", type=int, default=40, help="Custom head count H.")
    parser.add_argument("--head-dim", type=int, default=128, help="Head dim D.")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup iterations.")
    parser.add_argument(
        "--bench-iters", type=int, default=10, help="Timed benchmark iterations."
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--cpu-smoke",
        action="store_true",
        help="Run an in-process emulated multi-rank smoke test on CPU.",
    )
    parser.add_argument(
        "--world-size",
        type=int,
        default=2,
        help="Emulated world size for --cpu-smoke (ignored under torchrun).",
    )
    args = parser.parse_args(argv)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    unknown = [m for m in modes if m not in ALL_MODES]
    if unknown:
        parser.error(f"Unknown mode(s): {', '.join(unknown)}")
    modes = ["bf16", *[m for m in dict.fromkeys(modes) if m != "bf16"]]
    args.mode_list = modes
    return args


def _compare_tensors(
    actual: tuple[torch.Tensor, ...], expected: tuple[torch.Tensor, ...]
) -> tuple[float, float]:
    a = torch.cat([t.detach().float().reshape(-1) for t in actual])
    b = torch.cat([t.detach().float().reshape(-1) for t in expected])
    denom_cos = float(a.norm().item() * b.norm().item())
    if denom_cos == 0.0:
        cos_sim = 1.0 if torch.equal(a, b) else 0.0
    else:
        cos_sim = float(torch.dot(a, b).item() / denom_cos)
    denom_rms = float(b.norm().item())
    rel_rms = float((a - b).norm().item() / denom_rms) if denom_rms > 0.0 else 0.0
    return cos_sim, rel_rms


def _shard_heads(
    tensors: tuple[torch.Tensor, ...], world: int
) -> tuple[torch.Tensor, ...]:
    batch, rows, heads, head_dim = tensors[0].shape
    local_heads = heads // world
    return tuple(
        t.reshape(batch * rows, world, local_heads, head_dim).transpose(0, 1).contiguous()
        for t in tensors
    )


def _emulate_all_to_all(sends: list[torch.Tensor]) -> list[torch.Tensor]:
    world = len(sends)
    return [
        torch.stack([sends[src][dst] for src in range(world)], dim=0).contiguous()
        for dst in range(world)
    ]


def _run_cpu_smoke(args: argparse.Namespace) -> list[BenchRow]:
    world = args.world_size
    shapes = (
        (("custom", args.seq_len, args.heads, args.head_dim),)
        if args.seq_len > 0
        else CPU_SMOKE_SHAPES
    )
    rows_out: list[BenchRow] = []

    for name, s_global, heads, head_dim in shapes:
        if s_global % world != 0 or heads % world != 0:
            raise ValueError(
                f"Shape {name} ({s_global=}, {heads=}) must be divisible by {world=}"
            )
        s_local = s_global // world
        gen = torch.Generator(device="cpu").manual_seed(args.seed)
        rank_inputs = [
            tuple(
                torch.randn(
                    (args.batch_size, s_local, heads, head_dim),
                    generator=gen,
                    dtype=torch.float32,
                ).to(torch.bfloat16)
                for _ in range(3)
            )
            for _ in range(world)
        ]

        bf16_ref_recv: tuple[torch.Tensor, ...] | None = None
        bf16_wire_bytes = 0
        bf16_total_ms = 0.0

        for mode in args.mode_list:
            quant_times: list[float] = []
            comm_times: list[float] = []
            dequant_times: list[float] = []
            last_recv_r0: tuple[torch.Tensor, ...] | None = None
            wire_bytes = 0

            for it in range(args.warmup + args.bench_iters):
                t0 = time.perf_counter()
                if mode == "bf16":
                    sends = [
                        torch.stack(_shard_heads(inp, world), dim=-2).contiguous()
                        for inp in rank_inputs
                    ]
                else:
                    sends = [
                        quantize_pack_records(_shard_heads(inp, world), mode)
                        for inp in rank_inputs
                    ]
                t1 = time.perf_counter()
                recvs = _emulate_all_to_all(sends)
                t2 = time.perf_counter()
                if mode == "bf16":
                    decoded = [tuple(r.unbind(dim=-2)) for r in recvs]
                else:
                    decoded = [
                        dequantize_unpack_records(
                            r,
                            num_tensors=3,
                            head_dim=head_dim,
                            dtype=torch.bfloat16,
                            mode=mode,
                        )
                        for r in recvs
                    ]
                t3 = time.perf_counter()

                wire_bytes = sends[0].nbytes
                last_recv_r0 = decoded[0]
                if it >= args.warmup:
                    quant_times.append((t1 - t0) * 1e3)
                    comm_times.append((t2 - t1) * 1e3)
                    dequant_times.append((t3 - t2) * 1e3)

            assert last_recv_r0 is not None
            q_ms = statistics.median(quant_times)
            c_ms = statistics.median(comm_times)
            d_ms = statistics.median(dequant_times)
            tot_ms = q_ms + c_ms + d_ms

            if mode == "bf16":
                bf16_ref_recv = last_recv_r0
                bf16_wire_bytes = wire_bytes
                bf16_total_ms = tot_ms
                cos_sim, rel_rms = 1.0, 0.0
            else:
                assert bf16_ref_recv is not None
                cos_sim, rel_rms = _compare_tensors(last_recv_r0, bf16_ref_recv)

            rows_out.append(
                BenchRow(
                    shape_name=name,
                    mode=mode,
                    status="PASS",
                    wire_bytes=wire_bytes,
                    wire_ratio=wire_bytes / bf16_wire_bytes,
                    quant_ms=q_ms,
                    comm_ms=c_ms,
                    dequant_ms=d_ms,
                    total_ms=tot_ms,
                    speedup=bf16_total_ms / tot_ms if tot_ms > 0 else 1.0,
                    cos_sim=cos_sim,
                    rel_rms=rel_rms,
                )
            )
    return rows_out


def _run_npu_distributed(args: argparse.Namespace) -> tuple[int, list[BenchRow]]:
    import torch_npu  # noqa: F401

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))

    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")
    if world > 1 and not dist.is_initialized():
        dist.init_process_group(backend="hccl")

    shapes = (
        (("custom", args.seq_len, args.heads, args.head_dim),)
        if args.seq_len > 0
        else DEFAULT_SHAPES
    )
    rows_out: list[BenchRow] = []

    def _event_ms(start_ev, end_ev) -> float:
        end_ev.synchronize()
        return float(start_ev.elapsed_time(end_ev))

    for name, s_global, heads, head_dim in shapes:
        if s_global % world != 0 or heads % world != 0:
            rows_out.append(
                BenchRow(name, "all", "SKIP", 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            )
            continue

        s_local = s_global // world
        local_heads = heads // world
        gen = torch.Generator(device="cpu").manual_seed(args.seed + rank)
        qkv = tuple(
            torch.randn(
                (args.batch_size, s_local, heads, head_dim),
                generator=gen,
                dtype=torch.float32,
            ).to(device=device, dtype=torch.bfloat16)
            for _ in range(3)
        )

        bf16_ref_recv: tuple[torch.Tensor, ...] | None = None
        bf16_wire_bytes = 0
        bf16_total_ms = 0.0

        for mode in args.mode_list:
            if mode != "bf16" and not npu_comm_quant_mode_supported(mode, device):
                rows_out.append(
                    BenchRow(
                        name, mode, "SKIP", 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                    )
                )
                continue

            if mode == "bf16":
                send_buf = torch.empty(
                    (world, args.batch_size * s_local, local_heads, 3, head_dim),
                    dtype=torch.bfloat16,
                    device=device,
                )
            else:
                send_buf = torch.empty(
                    (
                        world,
                        args.batch_size * s_local,
                        local_heads,
                        record_bytes(3, head_dim),
                    ),
                    dtype=torch.uint8,
                    device=device,
                )
            recv_buf = torch.empty_like(send_buf)

            quant_times: list[float] = []
            comm_times: list[float] = []
            dequant_times: list[float] = []
            last_decoded: tuple[torch.Tensor, ...] | None = None

            for it in range(args.warmup + args.bench_iters):
                if world > 1:
                    dist.barrier()
                ev0 = torch.npu.Event(enable_timing=True)
                ev1 = torch.npu.Event(enable_timing=True)
                ev2 = torch.npu.Event(enable_timing=True)
                ev3 = torch.npu.Event(enable_timing=True)

                ev0.record()
                sharded = _shard_heads(qkv, world)
                if mode == "bf16":
                    send_buf.copy_(torch.stack(sharded, dim=-2))
                else:
                    quantize_pack_records(sharded, mode, out=send_buf)
                ev1.record()

                if world > 1:
                    dist.all_to_all_single(recv_buf, send_buf)
                else:
                    recv_buf.copy_(send_buf)
                ev2.record()

                if mode == "bf16":
                    last_decoded = tuple(recv_buf.unbind(dim=-2))
                else:
                    last_decoded = dequantize_unpack_records(
                        recv_buf,
                        num_tensors=3,
                        head_dim=head_dim,
                        dtype=torch.bfloat16,
                        mode=mode,
                    )
                ev3.record()

                if it >= args.warmup:
                    quant_times.append(_event_ms(ev0, ev1))
                    comm_times.append(_event_ms(ev1, ev2))
                    dequant_times.append(_event_ms(ev2, ev3))

            assert last_decoded is not None
            q_ms = statistics.median(quant_times)
            c_ms = statistics.median(comm_times)
            d_ms = statistics.median(dequant_times)
            tot_ms = q_ms + c_ms + d_ms
            wire_bytes = send_buf.nbytes

            if mode == "bf16":
                bf16_ref_recv = last_decoded
                bf16_wire_bytes = wire_bytes
                bf16_total_ms = tot_ms
                cos_sim, rel_rms = 1.0, 0.0
            else:
                assert bf16_ref_recv is not None
                cos_sim, rel_rms = _compare_tensors(last_decoded, bf16_ref_recv)

            rows_out.append(
                BenchRow(
                    shape_name=name,
                    mode=mode,
                    status="PASS",
                    wire_bytes=wire_bytes,
                    wire_ratio=wire_bytes / bf16_wire_bytes,
                    quant_ms=q_ms,
                    comm_ms=c_ms,
                    dequant_ms=d_ms,
                    total_ms=tot_ms,
                    speedup=bf16_total_ms / tot_ms if tot_ms > 0 else 1.0,
                    cos_sim=cos_sim,
                    rel_rms=rel_rms,
                )
            )

    if world > 1 and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return rank, rows_out


def _print_table(rows: list[BenchRow]) -> None:
    header = (
        f"{'shape':18s} {'mode':5s} {'stat':4s} {'wire_MB':>8s} {'ratio':>6s} "
        f"{'quant_ms':>9s} {'comm_ms':>9s} {'deq_ms':>8s} {'tot_ms':>9s} "
        f"{'speedup':>8s} {'cos_sim':>8s} {'rel_rms':>8s}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        wire_mb = r.wire_bytes / (1024 * 1024)
        print(
            f"{r.shape_name:18s} {r.mode:5s} {r.status:4s} {wire_mb:8.2f} "
            f"{r.wire_ratio:6.2%} {r.quant_ms:9.3f} {r.comm_ms:9.3f} "
            f"{r.dequant_ms:8.3f} {r.total_ms:9.3f} {r.speedup:7.2f}x "
            f"{r.cos_sim:8.5f} {r.rel_rms:8.5f}"
        )


@torch.inference_mode()
def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.cpu_smoke:
        rows = _run_cpu_smoke(args)
        _print_table(rows)
        for r in rows:
            if r.mode != "bf16":
                assert r.cos_sim > 0.995, f"{r.mode} cos_sim too low: {r.cos_sim}"
                assert r.rel_rms < 0.08, f"{r.mode} rel_rms too high: {r.rel_rms}"
                assert 0.50 < r.wire_ratio < 0.53, (
                    f"{r.mode} unexpected wire_ratio: {r.wire_ratio}"
                )
        return 0

    rank, rows = _run_npu_distributed(args)
    if rank == 0:
        _print_table(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
