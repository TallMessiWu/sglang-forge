#!/usr/bin/env python3
"""Apple Silicon (M5 48GB) 64K+ MLX quantized KV cache evaluation & zero-swap benchmark suite."""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import math
import os
import platform
import re
import statistics
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

DEFAULT_MODEL_PATH = "/Users/tallmessiwu/Codes/model-weights/Qwen3-0.6B-4bit"
DEFAULT_SEQ_LEN = 65536
DEFAULT_CHUNK_SIZE = 512
DEFAULT_DECODE_STEPS = 16
DEFAULT_KV_DTYPES = ("auto", "mlx_q8", "mlx_q4")
SUPPORTED_KV_DTYPES = frozenset(DEFAULT_KV_DTYPES)
DEFAULT_NIAH_DEPTHS = (0.1, 0.5, 0.9)
DEFAULT_PAGED_PPL_STEPS = 512
DEFAULT_REPORT_PATH = "../tmp/r35-impl/bench/r35d_m5_report.md"


@dataclass(frozen=True)
class HostMemorySnapshot:
    page_size_bytes: int
    pageouts: int
    swapins: int
    swapouts: int
    swap_total_mb: float
    swap_used_mb: float
    swap_free_mb: float


@dataclass(frozen=True)
class RunMemoryDelta:
    active_bytes: int
    peak_bytes: int
    working_set_budget_bytes: int
    working_set_utilization_pct: float
    page_size_bytes: int
    pageouts_delta: int
    swapouts_delta: int
    swap_used_delta_mb: float
    zero_swap: bool


def parse_kv_dtypes(raw: str) -> list[str]:
    """Parse comma-separated MLX KV cache dtype presets."""
    dtypes = [item.strip() for item in raw.split(",") if item.strip()]
    if not dtypes:
        raise ValueError("--kv-dtypes must specify at least one KV cache dtype")
    invalid = [dtype for dtype in dtypes if dtype not in SUPPORTED_KV_DTYPES]
    if invalid:
        raise ValueError(
            f"Unsupported kv_cache_dtype value(s): {invalid}; "
            f"expected subset of {sorted(SUPPORTED_KV_DTYPES)}"
        )
    deduped: list[str] = []
    for dtype in dtypes:
        if dtype not in deduped:
            deduped.append(dtype)
    return deduped


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the 64K+ MLX KV quantization benchmark suite."""
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate 16-bit vs 8-bit/4-bit group-quantized MLX KV caches at 64K+ "
            "context on Apple Silicon."
        )
    )
    parser.add_argument(
        "--model-path",
        default=os.environ.get("SGLANG_MLX_MODEL_PATH") or DEFAULT_MODEL_PATH,
        help="Local MLX model path (defaults to SGLANG_MLX_MODEL_PATH or cached Qwen3-0.6B-4bit).",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=DEFAULT_SEQ_LEN,
        help="Target context length for E2E 64K benchmark (default: 65536).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="Chunk size for prefill + extend (default: 512).",
    )
    parser.add_argument(
        "--decode-steps",
        type=int,
        default=DEFAULT_DECODE_STEPS,
        help="Number of decode steps to measure per run (default: 16).",
    )
    parser.add_argument(
        "--kv-dtypes",
        default=",".join(DEFAULT_KV_DTYPES),
        help="Comma-separated KV cache dtypes to benchmark (default: auto,mlx_q8,mlx_q4).",
    )
    parser.add_argument(
        "--niah-lengths",
        default=None,
        help="Optional comma-separated NIAH context lengths (default: auto 32768,seq_len).",
    )
    parser.add_argument(
        "--niah-depths",
        default=",".join(str(d) for d in DEFAULT_NIAH_DEPTHS),
        help="Comma-separated NIAH needle depths in [0,1] (default: 0.1,0.5,0.9).",
    )
    parser.add_argument(
        "--paged-ppl-steps",
        type=int,
        default=DEFAULT_PAGED_PPL_STEPS,
        help="Max teacher-forced Metal paged decode steps for PPL (default: 512).",
    )
    parser.add_argument(
        "--report",
        default=DEFAULT_REPORT_PATH,
        help="Markdown report output path (default: ../tmp/r35-impl/bench/r35d_m5_report.md).",
    )
    parser.add_argument(
        "--skip-32b-geometry",
        action="store_true",
        help="Skip the 32B-geometry 64K Metal paged decode & memory footprint benchmark.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.seq_len <= 0:
        raise ValueError(f"--seq-len must be positive, got {args.seq_len}")
    if args.chunk_size <= 0:
        raise ValueError(f"--chunk-size must be positive, got {args.chunk_size}")
    if args.decode_steps <= 0:
        raise ValueError(f"--decode-steps must be positive, got {args.decode_steps}")
    if args.paged_ppl_steps <= 0:
        raise ValueError(
            f"--paged-ppl-steps must be positive, got {args.paged_ppl_steps}"
        )
    args.kv_dtypes = parse_kv_dtypes(args.kv_dtypes)
    if args.niah_lengths is not None:
        parsed_lens = [
            int(item.strip()) for item in args.niah_lengths.split(",") if item.strip()
        ]
        if not parsed_lens or any(length <= 0 for length in parsed_lens):
            raise ValueError(
                f"--niah-lengths must be positive integers, got {args.niah_lengths!r}"
            )
        args.niah_lengths = parsed_lens
    parsed_depths = [
        float(item.strip()) for item in args.niah_depths.split(",") if item.strip()
    ]
    if not parsed_depths or any(not 0.0 <= d <= 1.0 for d in parsed_depths):
        raise ValueError(
            f"--niah-depths must be floats in [0.0, 1.0], got {args.niah_depths!r}"
        )
    args.niah_depths = parsed_depths
    return args


def _parse_vm_stat_counter(text: str, label: str) -> int:
    match = re.search(rf"^{re.escape(label)}:\s*(\d+)\.", text, re.MULTILINE)
    return int(match.group(1)) if match else 0


def _parse_swap_field(text: str, field: str) -> float:
    match = re.search(rf"{re.escape(field)}\s*=\s*([0-9]+(?:\.[0-9]+)?)([KMG])?", text)
    if not match:
        return 0.0
    val = float(match.group(1))
    unit = match.group(2) or "M"
    if unit == "K":
        return val / 1024.0
    if unit == "G":
        return val * 1024.0
    return val


def parse_host_memory_snapshot(
    vm_stat_text: str, swapusage_text: str
) -> HostMemorySnapshot:
    """Parse macOS `vm_stat` and `sysctl vm.swapusage` output."""
    page_match = re.search(r"page size of (\d+) bytes", vm_stat_text)
    page_size = int(page_match.group(1)) if page_match else 16384
    return HostMemorySnapshot(
        page_size_bytes=page_size,
        pageouts=_parse_vm_stat_counter(vm_stat_text, "Pageouts"),
        swapins=_parse_vm_stat_counter(vm_stat_text, "Swapins"),
        swapouts=_parse_vm_stat_counter(vm_stat_text, "Swapouts"),
        swap_total_mb=_parse_swap_field(swapusage_text, "total"),
        swap_used_mb=_parse_swap_field(swapusage_text, "used"),
        swap_free_mb=_parse_swap_field(swapusage_text, "free"),
    )


def capture_host_memory_snapshot() -> HostMemorySnapshot:
    """Capture current macOS `vm_stat` and `sysctl vm.swapusage` counters."""
    vm_text = subprocess.check_output(["vm_stat"], text=True)
    swap_text = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
    return parse_host_memory_snapshot(vm_text, swap_text)


def diff_host_memory(
    *,
    before: HostMemorySnapshot,
    after: HostMemorySnapshot,
    active_bytes: int,
    peak_bytes: int,
    working_set_budget_bytes: int,
) -> RunMemoryDelta:
    """Compute host memory & swap deltas plus Working Set Budget utilization."""
    pageouts_delta = max(after.pageouts - before.pageouts, 0)
    swapouts_delta = max(after.swapouts - before.swapouts, 0)
    swap_used_delta_mb = max(after.swap_used_mb - before.swap_used_mb, 0.0)
    utilization_pct = (
        (peak_bytes / working_set_budget_bytes) * 100.0
        if working_set_budget_bytes > 0
        else 0.0
    )
    return RunMemoryDelta(
        active_bytes=int(active_bytes),
        peak_bytes=int(peak_bytes),
        working_set_budget_bytes=int(working_set_budget_bytes),
        working_set_utilization_pct=utilization_pct,
        page_size_bytes=after.page_size_bytes,
        pageouts_delta=pageouts_delta,
        swapouts_delta=swapouts_delta,
        swap_used_delta_mb=swap_used_delta_mb,
        zero_swap=(swapouts_delta == 0),
    )


@dataclass(frozen=True)
class KvPoolGeometry:
    kv_dtype: str
    num_layers: int
    n_kv_heads: int
    head_dim: int
    seq_len: int
    bytes_per_layer_slot: int
    bytes_per_slot: int
    pool_bytes: int
    pool_gib: float
    weight_budget_gib: float
    simulated_total_gib: float
    working_set_budget_gib: float
    headroom_gib: float
    fits_working_set: bool


def kv_dtype_quant_params(kv_dtype: str) -> tuple[int | None, int]:
    """Map an MLX kv_cache_dtype preset to (quant_bits, quant_group_size)."""
    if kv_dtype == "auto":
        return None, 64
    if kv_dtype == "mlx_q8":
        return 8, 64
    if kv_dtype == "mlx_q4":
        return 4, 64
    raise ValueError(f"Unsupported kv_dtype: {kv_dtype!r}")


def compute_kv_pool_geometry(
    *,
    num_layers: int,
    n_kv_heads: int,
    head_dim: int,
    dtype_bytes: int,
    seq_len: int,
    kv_dtype: str,
    weight_budget_gib: float,
    working_set_budget_bytes: int,
    quant_group_size: int = 64,
) -> KvPoolGeometry:
    """Compute exact MLX KV pool slot footprint and simulated total memory budget."""
    quant_bits, default_gs = kv_dtype_quant_params(kv_dtype)
    group_size = default_gs if quant_group_size == 64 else quant_group_size
    if quant_bits is None:
        bytes_per_layer_slot = 2 * n_kv_heads * head_dim * dtype_bytes
    else:
        if head_dim % group_size != 0:
            raise ValueError(
                f"head_dim={head_dim} must be divisible by group_size={group_size}"
            )
        el_per_int = 32 // quant_bits
        packed_dim = head_dim // el_per_int
        num_groups = head_dim // group_size
        per_tensor_per_head = packed_dim * 4 + 2 * num_groups * dtype_bytes
        bytes_per_layer_slot = 2 * n_kv_heads * per_tensor_per_head

    bytes_per_slot = bytes_per_layer_slot * num_layers
    pool_bytes = seq_len * bytes_per_slot
    pool_gib = pool_bytes / (1024**3)
    simulated_total_gib = weight_budget_gib + pool_gib
    working_set_budget_gib = working_set_budget_bytes / (1024**3)
    headroom_gib = working_set_budget_gib - simulated_total_gib
    return KvPoolGeometry(
        kv_dtype=kv_dtype,
        num_layers=num_layers,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        seq_len=seq_len,
        bytes_per_layer_slot=bytes_per_layer_slot,
        bytes_per_slot=bytes_per_slot,
        pool_bytes=pool_bytes,
        pool_gib=pool_gib,
        weight_budget_gib=weight_budget_gib,
        simulated_total_gib=simulated_total_gib,
        working_set_budget_gib=working_set_budget_gib,
        headroom_gib=headroom_gib,
        fits_working_set=headroom_gib > 0.0,
    )


_PPL_CORPUS_SECTIONS: tuple[str, ...] = (
    (
        "Section 1: Unified Memory Architecture and GPU Working Set Budgets.\n"
        "Modern Apple Silicon systems couple CPU and GPU execution engines through a single coherent "
        "pool of LPDDR5X physical memory. Unlike discrete accelerators connected across PCIe lanes, "
        "metal compute kernels read model weights, activation scratchpads, and key-value cache slots "
        "directly from unified memory pages without explicit host-to-device DMA copies. However, "
        "operating systems reserve wired kernel pages, window server surfaces, and background daemon "
        "allocations within the same physical RAM envelope. Consequently, Metal exposes a "
        "max_recommended_working_set_size threshold that stays noticeably below nominal machine RAM. "
        "When total resident Metal buffers exceed that working set budget, macOS memory compression "
        "and encrypted swap files activate, collapsing decode throughput from memory-bandwidth-bound "
        "tens of tokens per second down to storage-bound stalls.\n"
    ),
    (
        "Section 2: Group-Quantized Attention Key-Value Storage.\n"
        "For an autoregressive transformer with 64 layers, 8 key-value heads, and 128 head "
        "dimensions stored in bfloat16, each cached token consumes 262,144 bytes across the model. "
        "At a context length of 65,536 tokens, an unquantized KV pool alone occupies exactly 16.00 GiB. "
        "Applying per-group affine quantization along the head dimension with group_size=64 compresses "
        "the 128 coordinates into two contiguous groups of 64 elements each. Under 8-bit quantization, "
        "every four 8-bit codes pack little-endian into a single 32-bit unsigned integer, accompanied "
        "by one bfloat16 scale and one bfloat16 bias per 64-element group. That drops layer-slot cost "
        "from 4,096 bytes down to 2,176 bytes, yielding an 8.50 GiB pool at 64K tokens. Under 4-bit "
        "quantization, eight 4-bit nibbles pack into each uint32 word, cutting layer-slot size to "
        "1,152 bytes and reducing the 64K pool footprint to 4.50 GiB.\n"
    ),
    (
        "Section 3: Single-Copy Paged Pool Lifecycle and Zero-Buffer Bindings.\n"
        "Traditional contiguous request caches duplicate every token already stored in a shared radix "
        "prefix pool, doubling effective KV memory during long-context generation. A single-copy "
        "pool-direct lifecycle eliminates this redundancy by binding full-attention request caches to "
        "integer slot tables backed directly by MlxAttentionKVPool. During chunked prefill, each "
        "incoming prompt slice gathers previously committed prefix slots lazily, runs causal scaled "
        "dot-product attention, scatters only the newly computed keys and values into allocated slots, "
        "and releases transient slice tensors immediately after mx.eval materializes the chunk. "
        "During decode, custom Metal paged attention kernels read the packed uint32 words, unpack "
        "scales and biases on the fly in registers, perform online softmax with float32 accumulators, "
        "and scatter the newly decoded token directly into the pre-assigned pool slot.\n"
    ),
    (
        "Section 4: Rotary Position Embeddings and Numerical Stability.\n"
        "Grouped-query attention shares each key-value head across multiple query heads, multiplying "
        "effective arithmetic intensity during decode. Because rotary position embeddings apply "
        "orthogonal 2D rotations to paired coordinates before cache insertion, keys already reflect "
        "their absolute token index when quantized. Post-RoPE key vectors often display uneven channel "
        "magnitudes across early rotary frequencies, making small quantization groups such as 64 "
        "elements markedly more accurate than coarse per-tensor or per-head scales. Meanwhile, values "
        "undergo linear convex combinations weighted by softmax probabilities, so mild uniform "
        "quantization noise averages down across attended tokens whenever attention mass is diffuse, "
        "while needle-retrieval tokens rely on preserving peak dot-product margins between target "
        "keys and distractor filler keys.\n"
    ),
    (
        "Section 5: Chunked Prefill Scheduling and Headless Trunk Evaluation.\n"
        "Materializing a 65,536-by-65,536 attention score matrix across multiple heads would exceed "
        "tens of gigabytes even in half precision. Chunking prefill into slices of 512 tokens caps "
        "transient attention score matrices to a manageable window proportional to chunk_size times "
        "running prefix length, and using fused causal kernels avoids allocating explicit lower-"
        "triangular boolean masks. Equally important, non-final prefill chunks discard next-token "
        "predictions, so invoking the headless transformer trunk skips computing large vocabulary "
        "projections such as 151,936 logits across 512 positions per chunk, saving both compute time "
        "and peak temporary buffer allocations.\n"
    ),
    (
        "Section 6: Systems Implementation Example in Python.\n"
        "Consider a clean deterministic allocator managing fixed-width slot tables for concurrent "
        "sequences:\n"
        "```python\n"
        "class SlotAllocator:\n"
        "    def __init__(self, capacity: int) -> None:\n"
        "        self.free_slots = list(range(capacity, 0, -1))\n"
        "        self.allocated = {}\n\n"
        "    def alloc(self, req_id: str, count: int) -> list[int]:\n"
        "        if count < 0 or count > len(self.free_slots):\n"
        "            raise MemoryError(f'Insufficient slots for {req_id}: need {count}')\n"
        "        slots = [self.free_slots.pop() for _ in range(count)]\n"
        "        self.allocated.setdefault(req_id, []).extend(slots)\n"
        "        return slots\n\n"
        "    def release(self, req_id: str) -> int:\n"
        "        slots = self.allocated.pop(req_id, [])\n"
        "        self.free_slots.extend(reversed(slots))\n"
        "        return len(slots)\n"
        "```\n"
        "Reserve slot index zero exclusively as a harmless padding sentinel so page tables can "
        "represent ragged batch widths without branching inside inner SIMD reduction loops.\n"
    ),
    (
        "Section 7: Compiler Lowering and Memory Coalescing on Apple GPUs.\n"
        "On Apple GPU architectures, threadgroups execute in 32-thread SIMD-groups that achieve peak "
        "L1/cacheline efficiency when adjacent lanes read contiguous 128-bit or 32-bit aligned words "
        "across head_dim. For quantized KV caches, packing eight 4-bit weights into one uint32 word "
        "ensures every thread can fetch a 4-byte chunk containing eight sequential coordinates, apply "
        "bitwise shifts and masks in registers, multiply by the shared group scale, add the group "
        "bias, and immediately accumulate a partial FMA dot product with the corresponding query "
        "register values. Avoiding threadgroup shared-memory bank conflicts and minimizing register "
        "spills keeps occupancy high across long sequences.\n"
    ),
    (
        "Section 8: Distributed Consensus, Storage Engines, and Cache Eviction.\n"
        "Beyond GPU inference, prefix-tree eviction resembles adaptive replacement caches used in "
        "storage engines and database buffer pools. Every shared prefix edge tracks reference counts "
        "for active requests while unreferenced leaves enter an LRU priority queue ordered by last "
        "access timestamp. When memory pressure rises, evicting leaf blocks frees physical slot IDs "
        "without copying parent prefix nodes, preserving shared system prompts and few-shot "
        "templates across heterogeneous user queries. Deterministic timestamps and monotonic epoch "
        "counters simplify testing under simulated eviction bursts.\n"
    ),
    (
        "Section 9: Numerical Linear Algebra and Conditioning.\n"
        "Iterative solvers such as conjugate gradient and GMRES depend critically on matrix "
        "conditioning and orthogonalization stability. Modified Gram-Schmidt reduces loss of "
        "orthogonality compared to classical Gram-Schmidt when condition numbers exceed 1e6, while "
        "reorthogonalization restores near machine-precision orthogonality at modest extra inner-"
        "product cost. Similarly, online softmax tracks a running maximum log-score m_new = max(m, "
        "x_i) and rescales accumulated numerator and denominator terms by exp(m - m_new) before "
        "adding exp(x_i - m_new). Performing this update in float32 prevents underflow and overflow "
        "even when intermediate logits come from bfloat16 or 4-bit quantized projections.\n"
    ),
    (
        "Section 10: Observability, Virtual Memory Counters, and Verification Tiers.\n"
        "Rigorous systems evaluation distinguishes static shape probes, single-kernel microbenchmarks, "
        "end-to-end small-model functional tests, and full-scale target workloads. On macOS, "
        "measuring vm_stat Pageouts and Swapouts deltas alongside sysctl vm.swapusage confirms "
        "whether a workload remained strictly memory-resident inside physical RAM without paging "
        "compressed pages to SSD. Recording active memory and peak memory after cache clearing "
        "separates persistent KV pool footprint from transient prefill activation spikes, enabling "
        "principled capacity planning for 27B to 35B parameter checkpoints on 48 GiB workstations.\n"
    ),
    (
        "Section 11: Asynchronous Pipelines, Telemetry, and Deterministic Testing.\n"
        "Overlapping CPU scheduler bookkeeping with GPU command buffer execution hides Python "
        "dispatch latency during multi-step autoregressive decoding. By queuing the next step's "
        "lazy computation graph while the previous step executes on the GPU, host-device sync "
        "bubbles shrink dramatically. Nevertheless, asynchronous execution introduces strict lifetime "
        "invariants: slot IDs must remain immutable until all referencing Metal kernels finish "
        "evaluating, and buffer donations must rebind updated array references onto the shared pool "
        "object so subsequent layers and prefix hits observe the latest writes.\n"
    ),
    (
        "Section 12: Closing Synthesis on Precision-Memory Tradeoffs.\n"
        "In practice, 8-bit group-quantized KV caching delivers virtually lossless perplexity and "
        "retrieval fidelity while halving attention KV footprint, whereas 4-bit group quantization "
        "cuts KV memory by roughly 3.5x to 4x with bounded accuracy tradeoffs depending on model "
        "scale and context structure. Measuring both perplexity on dense technical prose and "
        "multi-depth needle retrieval across 32K and 64K contexts establishes clear operational "
        "guidelines for choosing between auto, mlx_q8, and mlx_q4 under tight memory budgets.\n"
    ),
    (
        "Section 13: B-Tree Latching and Persistent Storage Layouts.\n"
        "High-concurrency storage engines avoid global tree locks by pairing optimistic lock coupling "
        "with version counters on every internal B-tree node. Readers record the node version before "
        "descending, verify that no concurrent split or merge incremented the sequence number, and "
        "retry from the root only when an intervening mutation occurred. Meanwhile, write-ahead "
        "logging serializes physical page deltas sequentially before updating checkpoint headers, "
        "ensuring crash recovery replays committed transactions idempotently across restarts.\n"
    ),
    (
        "Section 14: Long-Context Position Interpolation and Frequency Scaling.\n"
        "Rotary position embeddings generalize beyond pretraining sequence bounds only as smoothly as "
        "their angular wavelength spectrum permits. When evaluation lengths surpass native training "
        "context windows without YaRN or dynamic NTK frequency scaling, high-wavelength dimensions "
        "accumulate out-of-distribution phase shifts that attenuate long-range retrieval margins. "
        "Even under context extrapolation, comparing quantized caches against the unquantized 16-bit "
        "baseline isolates pure quantization degradation from positional distribution shift.\n"
    ),
    (
        "Section 15: Command Buffer Submission and Barrier Semantics on Metal.\n"
        "In MLX, array operations construct a lazy directed acyclic graph whose nodes compile into "
        "Metal compute encoders only upon explicit evaluation. Splitting a decode batch into a "
        "graph-building phase and a single unified mx.eval call ensures that paged KV scatter "
        "writes from step t complete strictly before step t+1 reads those pool indices, eliminating "
        "cross-stream race conditions without inserting host-blocking CPU barriers between layers.\n"
    ),
    (
        "Section 16: Offline Weight Compression Paired with Runtime KV Quantization.\n"
        "Running 30B-class language models on a 48 GiB workstation pairs 4-bit group-quantized "
        "model weights (~18 GiB resident) with quantized KV pools so that both weights and a full "
        "65,536-token context comfortably co-reside within Metal's 37.44 GiB working set budget. "
        "Keeping weights and activations decoupled from KV bit-width lets operators dial memory "
        "headroom smoothly between 8-bit near-lossless KV and 4-bit ultra-compact KV as workloads "
        "demand.\n"
    ),
)


def build_ppl_corpus_text() -> str:
    """Return a deterministic multi-topic technical corpus (>= 2K tokens)."""
    return "\n".join(_PPL_CORPUS_SECTIONS)


def compute_ppl_from_nll(total_nll: float, token_count: int) -> float:
    """Compute perplexity exp(mean_nll) from accumulated NLL and token count."""
    if token_count <= 0:
        raise ValueError(f"token_count must be positive, got {token_count}")
    return math.exp(total_nll / token_count)


def compute_relative_delta_pct(candidate: float, baseline: float) -> float:
    """Return percentage difference (candidate - baseline) / baseline * 100."""
    if baseline == 0.0:
        return 0.0
    return (candidate - baseline) / baseline * 100.0


_NIAH_FILLER = (
    "The grass is green. The sky is blue. The sun is yellow. Here we go. "
    "There and back again. Leaves rustle softly in the evening breeze while "
    "distant hills fade into twilight. "
)


def _encode_no_special(tokenizer: object, text: str) -> list[int]:
    try:
        return list(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:
        return list(tokenizer.encode(text))


def build_niah_prompt_ids(
    tokenizer: object,
    *,
    target_len: int,
    depth: float,
    passkey: str,
) -> tuple[list[int], int]:
    """Build an exact-length NIAH prompt with the passkey placed at *depth*."""
    if not 0.0 <= depth <= 1.0:
        raise ValueError(f"depth must be in [0.0, 1.0], got {depth}")
    header_ids = _encode_no_special(tokenizer, "<|im_start|>user\n")
    needle_ids = _encode_no_special(
        tokenizer,
        f"\nThe secret passkey is {passkey}. Remember this exact passkey: {passkey}.\n",
    )
    question_ids = _encode_no_special(
        tokenizer,
        "\nWhat is the secret passkey mentioned in the text above? "
        "Reply with ONLY the 6-digit number.\n"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        "The secret passkey is ",
    )
    filler_unit = _encode_no_special(tokenizer, _NIAH_FILLER)
    if not filler_unit:
        raise ValueError("Tokenizer produced empty filler encoding")

    avail = target_len - len(header_ids) - len(needle_ids) - len(question_ids)
    if avail < 0:
        raise ValueError(
            f"target_len={target_len} is too small for NIAH framing ({target_len - avail} tokens)"
        )
    n_before = min(max(round(target_len * depth) - len(header_ids), 0), avail)
    n_after = avail - n_before

    def _repeat_slice(count: int) -> list[int]:
        if count <= 0:
            return []
        reps = (count // len(filler_unit)) + 1
        return (filler_unit * reps)[:count]

    before_ids = _repeat_slice(n_before)
    after_ids = _repeat_slice(n_after)
    prompt_ids = header_ids + before_ids + needle_ids + after_ids + question_ids
    needle_start_idx = len(header_ids) + len(before_ids)
    return prompt_ids, needle_start_idx


def grade_niah_response(response_text: str, passkey: str) -> bool:
    """Return True iff *passkey* appears as an exact token/digit sequence before EOS."""
    cleaned = response_text.split("<|im_end|>")[0].split("<|endoftext|>")[0].strip()
    return re.search(rf"(?<!\d){re.escape(passkey)}(?!\d)", cleaned) is not None


@dataclass(frozen=True)
class E2EBenchResult:
    kv_dtype: str
    seq_len: int
    bytes_per_slot: int
    pool_bytes: int
    prefill_time_s: float
    prefill_tok_per_s: float
    decode_time_s: float
    decode_tok_per_s: float
    single_copy_verified: bool
    memory: RunMemoryDelta


@dataclass(frozen=True)
class PplBenchResult:
    kv_dtype: str
    prefill_tokens: int
    prefill_ppl: float
    prefill_delta_pct: float
    paged_decode_steps: int
    paged_decode_ppl: float
    paged_decode_delta_pct: float
    memory: RunMemoryDelta


@dataclass(frozen=True)
class NiahCaseResult:
    kv_dtype: str
    seq_len: int
    depth: float
    passkey: str
    passed: bool
    response_preview: str
    exceeds_native_context: bool
    memory: RunMemoryDelta


@dataclass(frozen=True)
class Geometry32BResult:
    geometry: KvPoolGeometry
    actual_pool_bytes: int
    decode_step_ms: float
    decode_tok_per_s: float
    effective_kv_bw_gb_s: float
    memory: RunMemoryDelta


@dataclass(frozen=True)
class BenchmarkReport:
    metadata: dict[str, object]
    e2e_64k: list[E2EBenchResult]
    ppl: list[PplBenchResult]
    niah: list[NiahCaseResult]
    geometry_32b: list[Geometry32BResult]


def _fmt_gib(num_bytes: int) -> str:
    return f"{num_bytes / (1024**3):.2f} GiB"


def render_markdown_report(report: BenchmarkReport) -> str:
    """Render structured Markdown report with explicit Tier 2 vs Tier 3 separation."""
    meta = report.metadata
    model_name = Path(str(meta.get("model_path", "unknown"))).name
    max_pos = meta.get("max_position_embeddings", 40960)
    lines: list[str] = [
        "# R3.5d Apple Silicon (M5 48 GiB) 64K+ MLX Quantized KV Evaluation Report",
        "",
        "## Hardware, Software & Scope",
        "",
        f"- **Device**: {meta.get('device_name', 'unknown')} ({meta.get('ram_gib', 0.0):.1f} GiB unified RAM)",
        f"- **Working Set Budget**: {meta.get('working_set_budget_gib', 0.0):.2f} GiB (`max_recommended_working_set_size`)",
        f"- **OS / MLX**: macOS {meta.get('macos_version', 'unknown')}, MLX {meta.get('mlx_version', 'unknown')}",
        f"- **Worktree Commit**: `{meta.get('worktree_commit', 'unknown')}` (`junlin/mlx-quantized-kv-pool`)",
        f"- **Tier 3 Model**: `{meta.get('model_path', 'unknown')}` (`max_position_embeddings={max_pos}`)",
        f"- **Sweep Config**: `seq_len={meta.get('seq_len', 65536)}`, `chunk_size={meta.get('chunk_size', 512)}`, `decode_steps={meta.get('decode_steps', 16)}`",
        f"- **Scope Boundary**: `{model_name}` runs constitute **Tier 3** end-to-end functional/accuracy/memory verification across 27B–35B / 0.6B targets; any 64-layer 32B-geometry 64K pool + Metal paged decode section constitutes **Tier 2** kernel/pool residency evidence.",
        "",
        f"## 1. Tier 3: 64K End-to-End Chunked Prefill + Metal Paged Decode (`{model_name}`)",
        "",
        "| KV Dtype | Bytes/Slot | Pool Size | Active Mem | Peak Mem | WSB % | Pageouts Δ | Swapouts Δ | Swap Δ (MB) | Single-Copy 1x | Prefill (tok/s) | Decode (tok/s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for row in report.e2e_64k:
        m = row.memory
        lines.append(
            f"| `{row.kv_dtype}` | {row.bytes_per_slot} | {_fmt_gib(row.pool_bytes)} | "
            f"{_fmt_gib(m.active_bytes)} | {_fmt_gib(m.peak_bytes)} | "
            f"{m.working_set_utilization_pct:.1f}% | {m.pageouts_delta} | {m.swapouts_delta} | "
            f"{m.swap_used_delta_mb:.2f} | {'PASS' if row.single_copy_verified else 'FAIL'} | "
            f"{row.prefill_tok_per_s:.1f} | {row.decode_tok_per_s:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Tier 3: Teacher-Forced Perplexity (PPL) Fidelity",
            "",
            "Evaluated over the deterministic multi-topic technical corpus (`Prefill-SDPA` across all prompt transitions, plus `Metal Paged-Decode` teacher-forced steps via `MlxModelRunner` + `MlxLogprobSpec`).",
            "",
            f"> Note on `{model_name}` 4-bit KV sensitivity: `Prefill-SDPA` uses `mlx_lm`'s native `quantized_scaled_dot_product_attention` (`mx.quantize(..., group_size=64)`), so comparing `Prefill-SDPA` and `Metal Paged-Decode` separates model-level 4-bit quantization sensitivity from Metal kernel fidelity.",
            "",
            "| KV Dtype | Prefill Tokens | Prefill PPL | Prefill Δ vs `auto` | Metal Paged Steps | Metal Paged PPL | Paged Δ vs `auto` | Peak Mem | Swapouts Δ |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in report.ppl:
        m = row.memory
        lines.append(
            f"| `{row.kv_dtype}` | {row.prefill_tokens} | {row.prefill_ppl:.4f} | "
            f"{row.prefill_delta_pct:+.2f}% | {row.paged_decode_steps} | "
            f"{row.paged_decode_ppl:.4f} | {row.paged_decode_delta_pct:+.2f}% | "
            f"{_fmt_gib(m.peak_bytes)} | {m.swapouts_delta} |"
        )

    lines.extend(
        [
            "",
            "## 3. Tier 3: Multi-Depth Needle-in-a-Haystack (NIAH) Passkey Retrieval",
            "",
            f"> Note: `{model_name}` has `max_position_embeddings={max_pos}` (`Extrapolation` flags lengths exceeding native context; `mlx_q8` / `mlx_q4` accuracy is compared directly against `auto` 16-bit).",
            "",
            "| Seq Len | Context Regime | Depth | KV Dtype | Passkey | Result | Preview | Peak Mem | Swapouts Δ |",
            "| ---: | --- | ---: | --- | --- | :---: | --- | ---: | ---: |",
        ]
    )
    for row in report.niah:
        regime = (
            f"Extrapolation (>{max_pos})"
            if row.exceeds_native_context
            else f"Native (<={max_pos})"
        )
        preview = row.response_preview.replace("\n", "\\n").replace("|", "\\|")[:48]
        lines.append(
            f"| {row.seq_len} | {regime} | {round(row.depth * 100)}% | `{row.kv_dtype}` | "
            f"`{row.passkey}` | {'PASS' if row.passed else 'FAIL'} | `{preview}` | "
            f"{_fmt_gib(row.memory.peak_bytes)} | {row.memory.swapouts_delta} |"
        )

    lines.extend(
        [
            "",
            "## 4. Tier 2: 32B-Geometry 64K Pool + Metal Paged Decode Probe (`64L x 8kv x 128d`, `32 Q heads`, `bfloat16`)",
            "",
            "Simulates a `~18.4 GiB` 32B-4bit weight budget alongside a real 65,536-slot 64-layer `MlxAttentionKVPool` and Metal `paged_decode_attn` / `paged_decode_attn_quant` kernel execution across all 64 layers.",
            "",
            "| KV Dtype | Bytes/Slot | Pool Footprint | Active Mem | Peak Mem | 32B Sim Total | Headroom vs WSB | Step Latency (ms) | Decode (tok/s) | Eff. KV BW (GB/s) | Pageouts Δ | Swapouts Δ |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in report.geometry_32b:
        g = row.geometry
        m = row.memory
        lines.append(
            f"| `{g.kv_dtype}` | {g.bytes_per_slot} | {g.pool_gib:.2f} GiB | "
            f"{_fmt_gib(m.active_bytes)} | {_fmt_gib(m.peak_bytes)} | "
            f"{g.simulated_total_gib:.2f} GiB | {g.headroom_gib:+.2f} GiB | "
            f"{row.decode_step_ms:.2f} | {row.decode_tok_per_s:.1f} | "
            f"{row.effective_kv_bw_gb_s:.1f} | {m.pageouts_delta} | {m.swapouts_delta} |"
        )
    lines.append("")
    return "\n".join(lines)


@dataclass(frozen=True)
class PrefillDecodeRun:
    generated_tokens: list[int]
    prefill_time_s: float
    decode_time_s: float
    decode_steps_run: int
    single_copy_verified: bool


def _verify_single_copy_cache(
    caches: list[object],
    expected_offset: int,
    full_layer_indices: Sequence[int] | None = None,
) -> bool:
    selected = (
        [caches[idx] for idx in full_layer_indices]
        if full_layer_indices is not None
        else caches
    )
    return all(
        getattr(c, "keys", "missing") is None
        and getattr(c, "values", "missing") is None
        and getattr(c, "_materialized_offset", -1) == 0
        and getattr(c, "offset", -1) == expected_offset
        for c in selected
    )


def _make_mock_req(kv_allocated_len: int) -> tuple[SimpleNamespace, SimpleNamespace]:
    kv_info = SimpleNamespace(
        kv_allocated_len=kv_allocated_len,
        kv_committed_len=kv_allocated_len,
        mamba_last_track_seqlen=None,
        mamba_ping_pong_track_buffer=None,
    )
    sampling_params = SimpleNamespace(
        temperature=1.0,
        top_k=1,
        top_p=1.0,
        min_p=0.0,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.0,
        sampling_seed=None,
    )
    req = SimpleNamespace(
        kv=kv_info,
        sampling_params=sampling_params,
        mamba_branching_seqlen=None,
    )
    return kv_info, req


def run_chunked_prefill_and_decode(
    *,
    runner: object,
    r2t_setter: Callable[[int, list[int]], None],
    req_id: str,
    prompt_ids: list[int],
    chunk_size: int,
    decode_steps: int,
    req_pool_idx: int = 0,
    stop_on_eos: bool = False,
    eos_ids: Sequence[int] = (),
) -> PrefillDecodeRun:
    """Drive chunked prefill + extend + paged decode with single-copy verification."""
    seq_len = len(prompt_ids)
    if seq_len <= 0:
        raise ValueError("prompt_ids must be non-empty")
    total_slots = seq_len + decode_steps
    slots = list(range(1, total_slots + 1))
    r2t_setter(req_pool_idx, slots)

    kv_info, req = _make_mock_req(seq_len)

    first_end = min(chunk_size, seq_len)
    t_prefill_start = time.perf_counter()
    next_tok = runner.prefill(
        req_id=req_id,
        new_token_ids=prompt_ids[:first_end],
        full_token_ids=prompt_ids[:first_end],
        prefix_slot_ids=[],
        new_slot_ids=slots[:first_end],
        req_pool_idx=req_pool_idx,
        req=req,
        needs_logits=(first_end == seq_len),
    )
    for start in range(first_end, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        next_tok = runner.extend(
            req_id=req_id,
            new_token_ids=prompt_ids[start:end],
            new_slot_ids=slots[start:end],
            needs_logits=(end == seq_len),
        )
    prefill_time_s = time.perf_counter() - t_prefill_start

    caches = runner._req_caches[req_id]
    layout = getattr(runner, "_cache_layout", None)
    full_layer_indices = getattr(layout, "full_attention_layer_indices", None)
    single_copy = _verify_single_copy_cache(
        caches, seq_len, full_layer_indices=full_layer_indices
    )

    generated = [int(next_tok)]
    eos_set = set(eos_ids)
    actual_decode_steps = 0
    t_decode_start = time.perf_counter()
    if not (stop_on_eos and next_tok in eos_set):
        for _ in range(decode_steps):
            kv_info.kv_allocated_len += 1
            tok = int(runner.decode_batch([req_id])[0])
            generated.append(tok)
            actual_decode_steps += 1
            if stop_on_eos and tok in eos_set:
                break
    decode_time_s = time.perf_counter() - t_decode_start

    single_copy = single_copy and _verify_single_copy_cache(
        caches,
        seq_len + actual_decode_steps,
        full_layer_indices=full_layer_indices,
    )
    runner.remove_request(req_id)
    return PrefillDecodeRun(
        generated_tokens=generated,
        prefill_time_s=prefill_time_s,
        decode_time_s=decode_time_s,
        decode_steps_run=actual_decode_steps,
        single_copy_verified=single_copy,
    )


def _make_r2t_setter(r2t: object) -> Callable[[int, list[int]], None]:
    import torch

    def _setter(row_idx: int, slots: list[int]) -> None:
        r2t.req_to_token[row_idx, : len(slots)] = torch.tensor(slots, dtype=torch.int32)

    return _setter


def _reset_runner_and_memory(runner: object | None) -> tuple[HostMemorySnapshot, int]:
    import mlx.core as mx

    if runner is not None:
        runner.clear()
    gc.collect()
    mx.clear_cache()
    if runner is not None and runner._attention_kv_pool is not None:
        mx.eval(*runner._attention_kv_pool.all_buffers())
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()
    budget = int(
        mx.device_info().get(
            "max_recommended_working_set_size",
            mx.device_info().get("memory_size", 0),
        )
    )
    return capture_host_memory_snapshot(), budget


def _finish_memory_delta(
    before: HostMemorySnapshot,
    budget_bytes: int,
) -> RunMemoryDelta:
    import mlx.core as mx

    active = int(mx.get_active_memory())
    peak = int(mx.get_peak_memory())
    after = capture_host_memory_snapshot()
    return diff_host_memory(
        before=before,
        after=after,
        active_bytes=active,
        peak_bytes=peak,
        working_set_budget_bytes=budget_bytes,
    )


def _create_runner(model_path: str, kv_dtype: str, max_tokens: int):
    from sglang.srt.environ import envs
    from sglang.srt.hardware_backend.mlx.model_runner import MlxModelRunner
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

    r2t = ReqToTokenPool(
        size=4, row_width=max_tokens, device="cpu", enable_memory_saver=False
    )
    with (
        envs.SGLANG_MLX_USE_PAGED_DECODE_ATTN.override(True),
        envs.SGLANG_MLX_USE_CUSTOM_ROPE.override(False),
    ):
        runner = MlxModelRunner(
            model_path=model_path,
            kv_cache_dtype=kv_dtype,
            pool_size=max_tokens,
            enable_sampling=True,
        )
    runner._max_seq_len = max_tokens
    runner.init_cache_pools(r2t)
    if not runner._can_use_paged_decode_pool_direct():
        raise RuntimeError(
            f"Pool-direct Metal paged decode unavailable for kv_cache_dtype={kv_dtype!r}"
        )
    return runner, r2t


def _warmup_runner(
    runner: object, r2t_setter: Callable[[int, list[int]], None]
) -> None:
    run_chunked_prefill_and_decode(
        runner=runner,
        r2t_setter=r2t_setter,
        req_id="warmup",
        prompt_ids=[100, 200, 300, 400] * 4,
        chunk_size=8,
        decode_steps=2,
    )


def _run_e2e_for_dtype(
    *,
    runner: object,
    r2t_setter: Callable[[int, list[int]], None],
    kv_dtype: str,
    seq_len: int,
    chunk_size: int,
    decode_steps: int,
    seed_tokens: list[int],
) -> E2EBenchResult:
    assert len(seed_tokens) > 0
    prompt_ids = (seed_tokens * ((seq_len // len(seed_tokens)) + 1))[:seq_len]
    pool_buffers = runner._attention_kv_pool.all_buffers()
    pool_bytes = sum(int(buf.nbytes) for buf in pool_buffers)
    bytes_per_slot = pool_bytes // runner._attention_kv_pool.pool_size

    vm_before, budget_bytes = _reset_runner_and_memory(runner)
    res = run_chunked_prefill_and_decode(
        runner=runner,
        r2t_setter=r2t_setter,
        req_id=f"e2e_{kv_dtype}",
        prompt_ids=prompt_ids,
        chunk_size=chunk_size,
        decode_steps=decode_steps,
    )
    mem = _finish_memory_delta(vm_before, budget_bytes)
    return E2EBenchResult(
        kv_dtype=kv_dtype,
        seq_len=seq_len,
        bytes_per_slot=bytes_per_slot,
        pool_bytes=pool_bytes,
        prefill_time_s=res.prefill_time_s,
        prefill_tok_per_s=seq_len / max(res.prefill_time_s, 1e-9),
        decode_time_s=res.decode_time_s,
        decode_tok_per_s=res.decode_steps_run / max(res.decode_time_s, 1e-9),
        single_copy_verified=res.single_copy_verified,
        memory=mem,
    )


def _run_ppl_for_dtype(
    *,
    runner: object,
    r2t_setter: Callable[[int, list[int]], None],
    kv_dtype: str,
    tokens: list[int],
    chunk_size: int,
    paged_ppl_steps: int = DEFAULT_PAGED_PPL_STEPS,
) -> tuple[float, float, int, int, RunMemoryDelta]:
    import mlx.core as mx
    from sglang.srt.hardware_backend.mlx.sampling import MlxLogprobSpec

    vm_before, budget_bytes = _reset_runner_and_memory(runner)

    # 1) Full-corpus chunked forward NLL (Prefill-SDPA path).
    cache = runner._new_native_cache()
    total_nll = 0.0
    n_transitions = len(tokens) - 1
    eval_chunk = min(chunk_size, 256)
    for start in range(0, n_transitions, eval_chunk):
        end = min(start + eval_chunk, n_transitions)
        inp = mx.array([tokens[start:end]], dtype=mx.int32)
        targets = mx.array(tokens[start + 1 : end + 1], dtype=mx.int32)
        logits = runner._extract_logits(runner.model(inp, cache=cache))[0].astype(
            mx.float32
        )
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        nll = -mx.sum(
            mx.take_along_axis(log_probs, targets[:, None], axis=-1).squeeze(-1)
        )
        mx.eval(nll, *runner.cache_state_arrays([cache]))
        total_nll += float(nll.item())
    del cache
    gc.collect()
    mx.clear_cache()

    prefill_ppl = compute_ppl_from_nll(total_nll, n_transitions)

    # 2) Metal Paged-Decode teacher-forced NLL over the final paged_steps tokens.
    paged_steps = min(paged_ppl_steps, max(n_transitions // 4, 64))
    prefix_len = n_transitions - paged_steps
    slots = list(range(1, len(tokens) + 1))
    r2t_setter(0, slots)

    kv_info, req = _make_mock_req(prefix_len)

    first_end = min(chunk_size, prefix_len)
    runner.prefill(
        req_id="ppl",
        new_token_ids=tokens[:first_end],
        full_token_ids=tokens[:first_end],
        prefix_slot_ids=[],
        new_slot_ids=slots[:first_end],
        req_pool_idx=0,
        req=req,
        needs_logits=False,
    )
    for start in range(first_end, prefix_len, chunk_size):
        end = min(start + chunk_size, prefix_len)
        runner.extend(
            req_id="ppl",
            new_token_ids=tokens[start:end],
            new_slot_ids=slots[start:end],
            needs_logits=False,
        )

    runner._req_token_ids["ppl"][-1] = tokens[prefix_len]
    paged_nll = 0.0
    for pos in range(prefix_len, n_transitions):
        target = tokens[pos + 1]
        kv_info.kv_allocated_len += 1
        pending = runner.decode_batch_start(
            ["ppl"],
            logprob_spec=MlxLogprobSpec(top_ks=(0,), token_ids=((target,),)),
        )
        runner.eval_pending(pending)
        runner.decode_batch_finalize(pending)
        step_lp = runner.collect_logprobs(pending.lazy_logprobs)
        assert step_lp is not None
        paged_nll += -float(step_lp.token_ids_val[0][0])
        runner._req_token_ids["ppl"][-1] = target

    runner.remove_request("ppl")
    paged_ppl = compute_ppl_from_nll(paged_nll, paged_steps)
    mem = _finish_memory_delta(vm_before, budget_bytes)
    return prefill_ppl, paged_ppl, len(tokens), paged_steps, mem


_NIAH_PASSKEYS: dict[tuple[int, float], str] = {
    (32768, 0.1): "418293",
    (32768, 0.5): "739104",
    (32768, 0.9): "952641",
    (65536, 0.1): "384712",
    (65536, 0.5): "619485",
    (65536, 0.9): "847239",
}


def _niah_passkey_for(seq_len: int, depth: float) -> str:
    key = (seq_len, round(depth, 2))
    if key in _NIAH_PASSKEYS:
        return _NIAH_PASSKEYS[key]
    code = 100000 + ((seq_len * 31 + round(depth * 1000) * 97) % 899999)
    return f"{code:06d}"


def _run_niah_case(
    *,
    runner: object,
    r2t_setter: Callable[[int, list[int]], None],
    tokenizer: object,
    eos_ids: Sequence[int],
    kv_dtype: str,
    seq_len: int,
    depth: float,
    chunk_size: int,
    decode_steps: int,
    max_position_embeddings: int,
) -> NiahCaseResult:
    passkey = _niah_passkey_for(seq_len, depth)
    prompt_ids, _ = build_niah_prompt_ids(
        tokenizer, target_len=seq_len, depth=depth, passkey=passkey
    )
    vm_before, budget_bytes = _reset_runner_and_memory(runner)
    res = run_chunked_prefill_and_decode(
        runner=runner,
        r2t_setter=r2t_setter,
        req_id=f"niah_{kv_dtype}_{seq_len}_{round(depth * 100)}",
        prompt_ids=prompt_ids,
        chunk_size=chunk_size,
        decode_steps=max(decode_steps, 16),
        stop_on_eos=True,
        eos_ids=eos_ids,
    )
    mem = _finish_memory_delta(vm_before, budget_bytes)
    response_text = tokenizer.decode(res.generated_tokens, skip_special_tokens=False)
    passed = grade_niah_response(response_text, passkey)
    preview = response_text.split("<|im_end|>")[0].split("<|endoftext|>")[0].strip()
    return NiahCaseResult(
        kv_dtype=kv_dtype,
        seq_len=seq_len,
        depth=depth,
        passkey=passkey,
        passed=passed,
        response_preview=preview,
        exceeds_native_context=(seq_len > max_position_embeddings),
        memory=mem,
    )


def _run_32b_decode_step(
    *,
    metal: object,
    pool: object,
    q: object,
    page_table: object,
    seq_lens: object,
    num_layers: int,
    head_dim: int,
    num_qo_heads: int,
    n_kv_heads: int,
    scale: float,
    quant_bits: int | None,
    group_size: int,
) -> None:
    import mlx.core as mx

    outs = []
    if quant_bits is None:
        for layer_idx in range(num_layers):
            outs.append(
                metal.paged_decode_attn(
                    q,
                    pool.k_buffer[layer_idx],
                    pool.v_buffer[layer_idx],
                    page_table,
                    seq_lens,
                    head_dim=head_dim,
                    num_qo_heads=num_qo_heads,
                    num_kv_heads=n_kv_heads,
                    scale=scale,
                )
            )
    else:
        for layer_idx in range(num_layers):
            outs.append(
                metal.paged_decode_attn_quant(
                    q,
                    pool.k_buffer[layer_idx],
                    pool.k_scales[layer_idx],
                    pool.k_biases[layer_idx],
                    pool.v_buffer[layer_idx],
                    pool.v_scales[layer_idx],
                    pool.v_biases[layer_idx],
                    page_table,
                    seq_lens,
                    head_dim=head_dim,
                    num_qo_heads=num_qo_heads,
                    num_kv_heads=n_kv_heads,
                    scale=scale,
                    bits=quant_bits,
                    group_size=group_size,
                )
            )
    mx.eval(*outs)


def _run_32b_geometry_for_dtype(
    kv_dtype: str,
    *,
    seq_len: int = 65536,
    num_layers: int = 64,
    n_kv_heads: int = 8,
    head_dim: int = 128,
    num_qo_heads: int = 32,
    warmup_steps: int = 2,
    bench_steps: int = 5,
) -> Geometry32BResult:
    import mlx.core as mx
    from sgl_kernel import metal
    from sglang.srt.hardware_backend.mlx.kv_cache import MlxAttentionKVPool

    quant_bits, group_size = kv_dtype_quant_params(kv_dtype)
    vm_before, budget_bytes = _reset_runner_and_memory(None)
    geom = compute_kv_pool_geometry(
        num_layers=num_layers,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        dtype_bytes=2,
        seq_len=seq_len,
        kv_dtype=kv_dtype,
        weight_budget_gib=18.4,
        working_set_budget_bytes=budget_bytes,
    )
    pool = MlxAttentionKVPool(
        pool_size=seq_len + 1,
        num_layers=num_layers,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        dtype=mx.bfloat16,
        quant_bits=quant_bits,
        quant_group_size=group_size,
    )
    mx.eval(*pool.all_buffers())
    actual_pool_bytes = sum(int(buf.nbytes) for buf in pool.all_buffers())
    page_table = mx.arange(1, seq_len + 1, dtype=mx.int32)[None, :]
    seq_lens = mx.array([seq_len], dtype=mx.int32)
    q = mx.random.normal((1, num_qo_heads, head_dim)).astype(mx.bfloat16)
    mx.eval(page_table, seq_lens, q)

    scale = head_dim**-0.5
    step_kwargs = {
        "metal": metal,
        "pool": pool,
        "q": q,
        "page_table": page_table,
        "seq_lens": seq_lens,
        "num_layers": num_layers,
        "head_dim": head_dim,
        "num_qo_heads": num_qo_heads,
        "n_kv_heads": n_kv_heads,
        "scale": scale,
        "quant_bits": quant_bits,
        "group_size": group_size,
    }
    for _ in range(warmup_steps):
        _run_32b_decode_step(**step_kwargs)

    latencies_ms: list[float] = []
    for _ in range(bench_steps):
        t0 = time.perf_counter()
        _run_32b_decode_step(**step_kwargs)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    mem = _finish_memory_delta(vm_before, budget_bytes)
    step_kwargs.clear()
    del pool, q, page_table, seq_lens
    gc.collect()
    mx.clear_cache()

    step_ms = statistics.median(latencies_ms)
    decode_tok_per_s = 1000.0 / max(step_ms, 1e-9)
    effective_bw_gb_s = geom.pool_bytes / max(step_ms / 1000.0, 1e-9) / 1e9
    return Geometry32BResult(
        geometry=geom,
        actual_pool_bytes=actual_pool_bytes,
        decode_step_ms=step_ms,
        decode_tok_per_s=decode_tok_per_s,
        effective_kv_bw_gb_s=effective_bw_gb_s,
        memory=mem,
    )


def _detect_worktree_commit() -> str:
    worktree = Path(__file__).resolve().parents[2] / "sglang/mlx_quantized_kv_pool"
    if not worktree.exists():
        return "unknown"
    try:
        return subprocess.check_output(
            ["git", "-C", str(worktree), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _detect_macos_version() -> str:
    try:
        return subprocess.check_output(
            ["sw_vers", "-productVersion"], text=True
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return platform.mac_ver()[0] or "unknown"


def extract_max_position_embeddings(config: dict[str, object]) -> int:
    """Resolve max_position_embeddings across flat and nested text_config dicts."""
    text_cfg = config.get("text_config")
    if isinstance(text_cfg, dict) and "max_position_embeddings" in text_cfg:
        return int(text_cfg["max_position_embeddings"])
    return int(config.get("max_position_embeddings", 40960))


def run_benchmark_suite(args: argparse.Namespace) -> BenchmarkReport:
    """Execute the full R3.5d M5 Pro benchmark & accuracy evaluation suite."""
    import mlx.core as mx
    from sglang.srt.runtime_context import get_context
    from transformers import AutoTokenizer

    model_path = args.model_path
    config_path = Path(model_path) / "config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    text_cfg = (
        config.get("text_config")
        if isinstance(config.get("text_config"), dict)
        else config
    )
    max_position_embeddings = extract_max_position_embeddings(config)

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    eos_ids = [
        tok_id
        for tok_id in (
            getattr(tokenizer, "eos_token_id", None),
            config.get("eos_token_id"),
            text_cfg.get("eos_token_id") if isinstance(text_cfg, dict) else None,
            tokenizer.convert_tokens_to_ids("<|im_end|>"),
            tokenizer.convert_tokens_to_ids("<|endoftext|>"),
        )
        if isinstance(tok_id, int) and tok_id >= 0
    ]

    ppl_corpus_tokens = _encode_no_special(tokenizer, build_ppl_corpus_text())
    seed_tokens = ppl_corpus_tokens[:512]
    if getattr(args, "niah_lengths", None) is not None:
        niah_lengths = list(args.niah_lengths)
    else:
        niah_lengths = sorted({min(32768, args.seq_len), args.seq_len})
        if 32768 not in niah_lengths and args.seq_len >= 32768:
            niah_lengths.insert(0, 32768)
    niah_depths = tuple(getattr(args, "niah_depths", DEFAULT_NIAH_DEPTHS))
    paged_ppl_steps = int(getattr(args, "paged_ppl_steps", DEFAULT_PAGED_PPL_STEPS))

    max_tokens = (
        max(args.seq_len, max(niah_lengths), len(ppl_corpus_tokens))
        + max(args.decode_steps, 32)
        + 64
    )
    device_info = mx.device_info()
    budget_bytes = int(
        device_info.get(
            "max_recommended_working_set_size", device_info.get("memory_size", 0)
        )
    )
    metadata = {
        "device_name": str(device_info.get("device_name", "Apple Silicon")),
        "ram_gib": int(device_info.get("memory_size", 0)) / (1024**3),
        "working_set_budget_gib": budget_bytes / (1024**3),
        "mlx_version": str(getattr(mx, "__version__", "unknown")),
        "macos_version": _detect_macos_version(),
        "model_path": model_path,
        "max_position_embeddings": max_position_embeddings,
        "chunk_size": args.chunk_size,
        "decode_steps": args.decode_steps,
        "seq_len": args.seq_len,
        "worktree_commit": _detect_worktree_commit(),
    }

    e2e_results: list[E2EBenchResult] = []
    raw_ppl: list[tuple[str, float, float, int, int, RunMemoryDelta]] = []
    niah_results: list[NiahCaseResult] = []

    with get_context().override_server_args(model_path=model_path, page_size=1):
        for kv_dtype in args.kv_dtypes:
            print(f"[R3.5d] Initializing MlxModelRunner ({kv_dtype})...", flush=True)
            runner, r2t = _create_runner(model_path, kv_dtype, max_tokens)
            r2t_setter = _make_r2t_setter(r2t)
            try:
                _warmup_runner(runner, r2t_setter)

                print(
                    f"[R3.5d] [A] E2E {args.seq_len} chunked prefill + decode ({kv_dtype})...",
                    flush=True,
                )
                e2e_res = _run_e2e_for_dtype(
                    runner=runner,
                    r2t_setter=r2t_setter,
                    kv_dtype=kv_dtype,
                    seq_len=args.seq_len,
                    chunk_size=args.chunk_size,
                    decode_steps=args.decode_steps,
                    seed_tokens=seed_tokens,
                )
                e2e_results.append(e2e_res)
                print(
                    f"[R3.5d] [A] {kv_dtype}: prefill={e2e_res.prefill_tok_per_s:.1f} tok/s, "
                    f"decode={e2e_res.decode_tok_per_s:.1f} tok/s, "
                    f"peak={e2e_res.memory.peak_bytes / 1024**3:.2f} GiB, "
                    f"swapouts_delta={e2e_res.memory.swapouts_delta}, "
                    f"single_copy={e2e_res.single_copy_verified}",
                    flush=True,
                )

                print(f"[R3.5d] [B] PPL ({kv_dtype})...", flush=True)
                prefill_ppl, paged_ppl, n_tok, paged_steps, ppl_mem = (
                    _run_ppl_for_dtype(
                        runner=runner,
                        r2t_setter=r2t_setter,
                        kv_dtype=kv_dtype,
                        tokens=ppl_corpus_tokens,
                        chunk_size=args.chunk_size,
                        paged_ppl_steps=paged_ppl_steps,
                    )
                )
                raw_ppl.append(
                    (kv_dtype, prefill_ppl, paged_ppl, n_tok, paged_steps, ppl_mem)
                )
                print(
                    f"[R3.5d] [B] {kv_dtype}: prefill_ppl={prefill_ppl:.4f}, "
                    f"paged_ppl={paged_ppl:.4f}, swapouts_delta={ppl_mem.swapouts_delta}",
                    flush=True,
                )

                for ctx_len in niah_lengths:
                    for depth in niah_depths:
                        print(
                            f"[R3.5d] [C] NIAH len={ctx_len} depth={int(depth * 100)}% ({kv_dtype})...",
                            flush=True,
                        )
                        case = _run_niah_case(
                            runner=runner,
                            r2t_setter=r2t_setter,
                            tokenizer=tokenizer,
                            eos_ids=eos_ids,
                            kv_dtype=kv_dtype,
                            seq_len=ctx_len,
                            depth=depth,
                            chunk_size=args.chunk_size,
                            decode_steps=args.decode_steps,
                            max_position_embeddings=max_position_embeddings,
                        )
                        niah_results.append(case)
                        print(
                            f"[R3.5d] [C] {kv_dtype} len={ctx_len} depth={int(depth * 100)}%: "
                            f"{'PASS' if case.passed else 'FAIL'} ({case.response_preview!r})",
                            flush=True,
                        )
            finally:
                runner.clear()
                del runner, r2t
                gc.collect()
                mx.clear_cache()

    base_prefill_ppl = next(
        (row[1] for row in raw_ppl if row[0] == "auto"), raw_ppl[0][1]
    )
    base_paged_ppl = next(
        (row[2] for row in raw_ppl if row[0] == "auto"), raw_ppl[0][2]
    )
    ppl_results = [
        PplBenchResult(
            kv_dtype=kv_dtype,
            prefill_tokens=n_tok,
            prefill_ppl=prefill_ppl,
            prefill_delta_pct=compute_relative_delta_pct(prefill_ppl, base_prefill_ppl),
            paged_decode_steps=paged_steps,
            paged_decode_ppl=paged_ppl,
            paged_decode_delta_pct=compute_relative_delta_pct(
                paged_ppl, base_paged_ppl
            ),
            memory=ppl_mem,
        )
        for kv_dtype, prefill_ppl, paged_ppl, n_tok, paged_steps, ppl_mem in raw_ppl
    ]

    geom_results: list[Geometry32BResult] = []
    if not args.skip_32b_geometry:
        for kv_dtype in args.kv_dtypes:
            print(
                f"[R3.5d] [D] 32B-Geometry 64K Metal Paged Decode ({kv_dtype})...",
                flush=True,
            )
            g_res = _run_32b_geometry_for_dtype(kv_dtype, seq_len=65536)
            geom_results.append(g_res)
            print(
                f"[R3.5d] [D] {kv_dtype}: pool={g_res.geometry.pool_gib:.2f} GiB, "
                f"step={g_res.decode_step_ms:.2f} ms ({g_res.decode_tok_per_s:.1f} tok/s), "
                f"bw={g_res.effective_kv_bw_gb_s:.1f} GB/s, "
                f"swapouts_delta={g_res.memory.swapouts_delta}",
                flush=True,
            )

    return BenchmarkReport(
        metadata=metadata,
        e2e_64k=e2e_results,
        ppl=ppl_results,
        niah=niah_results,
        geometry_32b=geom_results,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_benchmark_suite(args)
    markdown = render_markdown_report(report)

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(markdown, encoding="utf-8")

    json_path = report_path.with_suffix(".json")
    json_path.write_text(
        json.dumps(dataclasses.asdict(report), indent=2), encoding="utf-8"
    )
    print(f"[R3.5d] Report written to {report_path} and {json_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
