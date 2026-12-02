#!/usr/bin/env python3
"""
Reusable Micro-Ablation Heatmap Benchmark Template (Gate 3).

Purpose:
  Decouple an optimization from a large inference framework, verify numerical
  equivalence first, then sweep (batch_size x seq_len) with proper GPU warmup,
  L2 cache flushing, and CUDA Event timing to expose exact speedup/regression
  boundaries at a glance.
"""

from __future__ import annotations

from typing import Callable, Sequence, Tuple
import torch


def check_accuracy(ref: torch.Tensor, opt: torch.Tensor, name: str = "output") -> None:
    diff = (ref.float() - opt.float()).abs()
    max_abs = diff.max().item()
    cos_sim = torch.nn.functional.cosine_similarity(
        ref.float().flatten(), opt.float().flatten(), dim=0
    ).item()
    print(f"[Accuracy:{name}] max_abs_diff={max_abs:.4e}, cosine_sim={cos_sim:.6f}")


def bench_cuda_us(
    fn: Callable[[], torch.Tensor],
    warmup: int = 10,
    iters: int = 50,
    flush_l2: bool = True,
) -> float:
    """Measure median GPU kernel latency in microseconds."""
    l2_buffer = torch.empty(int(64 * 1024 * 1024 // 4), dtype=torch.int32, device="cuda") if flush_l2 else None

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    timings_ms = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    for _ in range(iters):
        if l2_buffer is not None:
            l2_buffer.zero_()
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        timings_ms.append(start.elapsed_time(end))

    timings_ms.sort()
    return timings_ms[len(timings_ms) // 2] * 1000.0


def run_ablation_matrix(
    make_inputs: Callable[[int, int], Tuple[torch.Tensor, ...]],
    baseline_fn: Callable[..., torch.Tensor],
    optimized_fn: Callable[..., torch.Tensor],
    batch_sizes: Sequence[int] = (1, 8, 32, 128),
    seq_lens: Sequence[int] = (128, 1024, 4096),
) -> None:
    header = "bs \\ seq".ljust(10) + "".join(f"{s:>10}" for s in seq_lens)
    print(header)
    print("-" * len(header))

    for bs in batch_sizes:
        row = f"{bs:<10}"
        for seq in seq_lens:
            inputs = make_inputs(bs, seq)
            ref_out = baseline_fn(*inputs)
            opt_out = optimized_fn(*inputs)
            if bs == batch_sizes[0] and seq == seq_lens[0]:
                check_accuracy(ref_out, opt_out, name=f"bs={bs},seq={seq}")

            t_base = bench_cuda_us(lambda: baseline_fn(*inputs))
            t_opt = bench_cuda_us(lambda: optimized_fn(*inputs))
            speedup = t_base / max(t_opt, 1e-6)
            row += f"{speedup:>9.2f}x"
        print(row)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device required to run this micro-ablation benchmark.")

    # Demo placeholder: replace with your baseline vs optimized kernels
    hidden = 4096
    make_in = lambda bs, seq: (
        torch.randn(bs, seq, hidden, device="cuda", dtype=torch.bfloat16),
        torch.randn(bs, seq, hidden, device="cuda", dtype=torch.bfloat16),
    )
    baseline = lambda x, r: torch.nn.functional.silu(x + r)
    optimized = torch.compile(baseline)
    run_ablation_matrix(make_in, baseline, optimized)
