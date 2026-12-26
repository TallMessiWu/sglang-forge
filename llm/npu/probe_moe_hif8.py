#!/usr/bin/env python3
"""Ascend 950 HIF8 路由、可选双卡 HCCL 交换及 GMM 探针。独立于 DeepEP 和 SRT。"""

import argparse
import json
import os
from statistics import median
from time import perf_counter

ROWS, HIDDEN = 128, 512


def tokens(rank):
    """BF16 reference with a unique, exactly representable peak per source row."""
    import torch

    x = torch.rand(ROWS, HIDDEN, generator=torch.Generator().manual_seed(rank)) - 0.5
    rows = torch.arange(ROWS)
    x[rows, rank * ROWS + rows] = 2.0 ** ((rows // 2) % 4)
    return x.bfloat16()


def check_result(output, rank, world):
    """Expert 0 applies +I, expert 1 applies -I. AllToAll receives in source order."""
    import torch

    reference = torch.cat(
        [
            tokens(src)[expert::2] * (1 if expert == 0 else -1)
            for expert in range(rank, 2, world)
            for src in range(world)
        ]
    ).float()
    actual = output.cpu().float()
    if (
        output.dtype != torch.bfloat16
        or actual.shape != reference.shape
        or not actual.isfinite().all()
    ):
        raise ValueError("invalid BF16 GMM output")
    peak = reference.abs().argmax(1, keepdim=True)
    if not torch.equal(actual.abs().argmax(1, keepdim=True), peak) or not torch.equal(
        actual.gather(1, peak), reference.gather(1, peak)
    ):
        raise ValueError("wrong source row, expert or scale after GMM")
    error = actual - reference
    return {
        "relative_rms": (error.norm() / reference.norm()).item(),
        "max_abs": error.abs().max().item(),
    }


def route(api, x, mode):
    """Two balanced experts, top-1. Return wire bytes, optional row scales and shared descale."""
    import torch

    rows = len(x)
    ids = torch.arange(rows, dtype=torch.int32).remainder(2).view(-1, 1)
    multiplier = 2.0 if mode == 7 else 1.0
    data, mapping, counts, scales = api.npu_moe_init_routing_v2(
        x,
        ids.to(x.device),
        scale=torch.tensor([multiplier], dtype=torch.float32, device=x.device)
        if mode == 7
        else None,
        expert_num=2,
        active_expert_range=[0, 2],
        expert_tokens_num_type=1,
        expert_tokens_num_flag=True,
        row_idx_type=0,
        quant_mode=mode,
    )
    if data.dtype != torch.uint8 or data.shape != x.shape:
        raise ValueError(f"expected HIF8 bytes, got {data.dtype} {data.shape}")
    if counts.tolist() != [rows // 2, rows // 2]:
        raise ValueError(f"unexpected expert counts {counts.tolist()}")
    # row_idx_type=0 maps each source row to its position after routing.
    order = torch.arange(rows).reshape(-1, 2).T.flatten()
    if not torch.equal(mapping.cpu(), order.argsort()):
        raise ValueError("incorrect source to expert row mapping")
    if mode == 8:
        # HiFloat8 uses 32768 as its largest finite magnitude.
        expected = x.cpu().float().abs().amax(1)[order] / 32768
        if (
            scales is None
            or scales.dtype != torch.float32
            or scales.shape != (rows,)
            or not torch.allclose(scales.cpu(), expected, atol=0)
        ):
            raise ValueError("expected FP32 per-token descales in expert order")
    # Modes 6 and 7 can return unused storage. Never transfer or read its values.
    return data, scales if mode == 8 else None, 1.0 / multiplier


def exchange(data, scales):
    """Two equal splits. Time only the data and optional scale collectives."""
    import torch
    import torch.distributed as dist

    sends = [data] if scales is None else [data, scales]
    buffers = [torch.empty_like(t) for t in sends]
    elapsed = []
    for _ in range(7):
        dist.barrier()
        torch.npu.synchronize()
        start = perf_counter()
        for recv, send in zip(buffers, sends):
            dist.all_to_all_single(recv, send)
        torch.npu.synchronize()
        elapsed.append((perf_counter() - start) * 1e6)
    metrics = {
        "bytes_to_peer": sum(t.nbytes for t in sends) // 2,
        "median_us": median(elapsed[2:]),
    }
    return buffers[0], buffers[1] if scales is not None else None, metrics


def run(api, rank, world, modes):
    import torch

    def emit(stage, **result):
        print(json.dumps(dict(rank=rank, stage=stage, **result)), flush=True)

    emit(
        "environment",
        topology="single_node_hccl" if world == 2 else "single_device",
        device=torch.npu.get_device_name(rank),
        torch=torch.__version__,
        torch_npu=api.__version__,
        cann=os.getenv("CANN_VERSION", "unknown"),
        shape=[ROWS, HIDDEN],
    )
    x = tokens(rank).npu()
    if world == 2:
        # Same row order as the HIF8 sender, no routing or GMM in the timer.
        _, _, metrics = exchange(torch.cat([x[::2], x[1::2]]), None)
        emit("hccl_bf16", **metrics)

    for mode in modes:
        emit("routing_start", mode=mode)
        data, scales, descale = route(api, x, mode)
        emit(
            "routing_ok",
            mode=mode,
            payload=str(data.dtype),
            expert_counts=[ROWS // 2] * 2,
            row_scales=scales is not None,
            shared_descale=descale,
        )
        if world == 2:
            data, scales, metrics = exchange(data, scales)
            emit("hccl_hif8", mode=mode, **metrics)

        # HIF8 GMM needs HIF8 weights. With +/-I the BF16 reference is exact.
        identity = torch.eye(HIDDEN)
        w = torch.stack([identity, -identity])[rank::world].contiguous().npu()
        weights = api.npu_quantize(
            w,
            torch.ones(1, device=x.device),
            None,
            api.hifloat8,
            axis=-1,
            div_mode=True,
        )
        torch.npu.synchronize()
        if weights.dtype != torch.uint8 or weights.shape != w.shape:
            raise ValueError("expected HIF8 expert weight bytes")
        emit("weights_ok", mode=mode)
        groups = 2 // world
        counts = torch.full(
            (groups,), ROWS // groups, dtype=torch.int64, device=x.device
        )
        (result,) = api.npu_grouped_matmul(
            [data],
            [weights.transpose(1, 2)],
            scale=[
                torch.full((groups, 1), descale, dtype=torch.float32, device=x.device)
            ],
            per_token_scale=[scales] if scales is not None else None,
            group_list=counts,
            group_list_type=1,
            group_type=0,
            split_item=2,
            x_dtype=api.hifloat8,
            weight_dtype=api.hifloat8,
            output_dtype=torch.bfloat16,
        )
        emit("gmm_ok", mode=mode, **check_result(result, rank, world))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        type=int,
        choices=(6, 7, 8),
        help="仅测直转 (6)、逐张量 (7) 或逐行 (8)",
    )
    args = parser.parse_args()
    world = int(os.getenv("WORLD_SIZE", "1"))
    if world not in (1, 2) or int(os.getenv("LOCAL_WORLD_SIZE", "1")) != world:
        parser.error("请使用单机单卡或 torchrun 单机双卡")

    import torch_npu

    for name in (
        "hifloat8",
        "npu_moe_init_routing_v2",
        "npu_quantize",
        "npu_grouped_matmul",
    ):
        if getattr(torch_npu, name, None) is None:
            raise RuntimeError(
                f"torch_npu {torch_npu.__version__} 未提供 torch_npu.{name}"
            )

    import torch
    import torch.distributed as dist

    rank = int(os.getenv("LOCAL_RANK", "0"))
    torch.npu.set_device(rank)
    if world == 2:
        dist.init_process_group("hccl")
    try:
        run(torch_npu, rank, world, [args.mode] if args.mode else (6, 7, 8))
    finally:
        if world == 2:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
