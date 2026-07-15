#!/usr/bin/env python3
"""
Benchmark: Compute Imbalance vs Sequence Length
================================================

Measures per-device compute speed difference as sequence length varies,
for both Standard (uniform [H/P~=H/P]) and V2 Balanced (DP-solved allocation).

Modes:
  --mode analyze   : Single-process analysis using burden metrics + DP solver.
                     No GPU needed. Shows allocation decisions, expected compute,
                     and imbalance at each sequence length.
  --mode benchmark : Multi-GPU torchrun benchmark. Requires 2 GPUs.
                     Creates synthetic Q/K/V, runs actual attention pipeline
                     (K-Means + block-sparse), reports per-rank compute times.

Theory:
  Short sequences -> communication overhead dominates -> uniform wins.
  Long sequences -> compute (O(S^2)) dominates -> load balancing matters more.

Usage:
  # Theoretical analysis (single process, no GPU needed):
  python scripts/bench_seqlen_imbalance.py --mode analyze

  # With custom spread and sequence lengths:
  python scripts/bench_seqlen_imbalance.py --mode analyze --sparsity-spread 0.25

  # GPU benchmark (requires: torchrun --nproc_per_node=2):
  torchrun --nproc_per_node=2 scripts/bench_seqlen_imbalance.py --mode benchmark
"""

import argparse
import heapq
import math
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

# =============================================================================
# Helpers for import
# =============================================================================


def _try_import_svg():
    """Try importing SVG modules; return None if unavailable."""
    try:
        from svg.parallel.sparse_hcp import solve_optimal_head_allocation
        from svg.models.wan.sparse_ulysses_v2 import compute_per_head_burden
        return solve_optimal_head_allocation, compute_per_head_burden
    except ImportError:
        return None


# =============================================================================
# Section A: Theoretical Analysis (single-process, no GPU)
# =============================================================================

BAR_WIDTH = 40


def sparkline(values, width=BAR_WIDTH, vmin=None, vmax=None):
    """Tiny ASCII sparkline using block characters."""
    chars = " .:-=+*#@"
    if vmin is None:
        vmin = min(values)
    if vmax is None:
        vmax = max(values)
    rng = max(vmax - vmin, 1e-8)
    n = len(values)
    if n <= width:
        return "".join(
            chars[min(int((v - vmin) / rng * (len(chars) - 1)), len(chars) - 1)]
            for v in values
        )
    step = n / width
    return "".join(
        chars[min(int((np.mean(values[int(j * step):max(int(j * step) + 1,
                             int((j + 1) * step))]) - vmin) / rng *
                   (len(chars) - 1)), len(chars) - 1)]
        for j in range(width)
    )


def estimate_per_head_times(seq_len: int, num_heads: int = 12,
                            head_dim: int = 128, num_qc: int = 200,
                            num_kc: int = 800, top_p: float = 0.9,
                            min_kc_ratio: float = 0.10,
                            spread: float = 0.15,
                            heavy_head_ratio: float = 0.0) -> List[float]:
    """
    Estimate per-head compute time with controlled variation.

    spread:          background noise (+/- from top_p)
    heavy_head_ratio: fraction of heads that are 3x more expensive
                      (simulates a few heads attending very broadly)

    Three components per head:
    1. K-Means:       O(S * (qc+kc) * D * n_iter)              -- linear in S
    2. Permute/Inv:   O(S * D)                                  -- linear in S
    3. Block-sparse:  O(active_blocks_h * (S/qc)*(S/kc) * D)   -- quadratic in S

    Calibrated to 1.3B Wan at S=6240, ~1.25ms/head.
    """
    kmeans_iter = 2
    total_blocks = num_qc * num_kc
    mean_active = int(total_blocks * 0.20)

    rng = np.random.RandomState(42)

    per_head_costs = []
    for h in range(num_heads):
        # Base sparsity variation
        sparsity = top_p + rng.uniform(-spread, spread)
        sparsity = np.clip(sparsity, 0.80, 0.99)
        block_ratio = (1.0 - sparsity) / (1.0 - top_p)
        block_ratio = np.clip(block_ratio, 0.1, 3.0)

        # Heavy heads: 3-5x more active blocks
        if heavy_head_ratio > 0 and h < int(num_heads * heavy_head_ratio):
            block_ratio *= rng.uniform(3.0, 5.0)

        n_active = int(mean_active * block_ratio)
        n_active = max(n_active, int(total_blocks * min_kc_ratio))
        n_active = min(n_active, total_blocks)

        linear = (seq_len * (num_qc + num_kc) * head_dim * kmeans_iter +
                  seq_len * head_dim * 2)
        tokens_per_qc = seq_len / max(num_qc, 1)
        tokens_per_kc = seq_len / max(num_kc, 1)
        sparse = n_active * tokens_per_qc * tokens_per_kc * head_dim * 2

        per_head_costs.append(linear + sparse)

    # Calibrate: 7.5ms at S=6240 for 6 average heads
    S_ref = 6240
    ref_linear = (S_ref * (num_qc + num_kc) * head_dim * kmeans_iter +
                  S_ref * head_dim * 2)
    ref_sparse = mean_active * (S_ref / max(num_qc, 1)) * (S_ref / max(num_kc, 1)) * head_dim * 2
    ref_cost = ref_linear + ref_sparse
    ref_time_ms = 7.5 / 6
    scale = ref_time_ms / ref_cost
    return [c * scale for c in per_head_costs]


def simulate_per_head_burdens(num_heads: int, num_qc: int, num_kc: int,
                               top_p: float, min_kc_ratio: float,
                               spread: float = 0.15,
                               heavy_head_ratio: float = 0.0) -> List[float]:
    """Generate per-head burden values matching estimate_per_head_times variance."""
    rng = np.random.RandomState(42)
    total_blocks = num_qc * num_kc
    mean_active = int(total_blocks * 0.20)
    tiles_per_block = math.ceil(num_qc / 64) * math.ceil(num_kc / 64)

    burdens = []
    for h in range(num_heads):
        sparsity = top_p + rng.uniform(-spread, spread)
        sparsity = np.clip(sparsity, 0.80, 0.99)
        block_ratio = (1.0 - sparsity) / (1.0 - top_p)
        block_ratio = np.clip(block_ratio, 0.1, 3.0)
        if heavy_head_ratio > 0 and h < int(num_heads * heavy_head_ratio):
            block_ratio *= rng.uniform(3.0, 5.0)
        n_active = int(mean_active * block_ratio)
        n_active = max(n_active, int(total_blocks * min_kc_ratio))
        n_active = min(n_active, total_blocks)
        burdens.append(n_active * tiles_per_block)
    return burdens


def estimate_communication_time(seq_len: int, heads_local: int,
                                head_dim: int = 128, world_size: int = 2,
                                is_balanced: bool = False) -> float:
    """
    Estimate total communication ms for one attention layer.

    Standard:  2 uniform all-to-all (fwd + rev)
    V2:        all-to-all(fwd-uniform) + all_gather(stats) +
               all-to-all(balanced-redistribute) + all-to-all(rev) + all_gather

    Calibrated: 1.8ms per uniform A2A at S=6240, H=6, D=128.
    """
    S_ref, H_ref, D_ref = 6240, 6, 128
    a2a_ref_ms = 1.8
    a2a_one_way_ms = a2a_ref_ms * (heads_local * seq_len * head_dim) / (H_ref * S_ref * D_ref)

    if not is_balanced:
        return a2a_one_way_ms * 2  # fwd + rev
    else:
        stats_ms = 2.6  # all_gather of per-head sparsity stats
        return a2a_one_way_ms * 3.5 + stats_ms  # fwd + balanced + rev + stats


def _greedy_partition(per_head_ms: List[float], world_size: int) -> List[int]:
    """Greedy LPT partition: sort by cost, assign to least-loaded rank."""
    sorted_items = sorted(enumerate(per_head_ms), key=lambda x: -x[1])
    loads = [(0.0, i) for i in range(world_size)]
    heapq.heapify(loads)
    groups = [[] for _ in range(world_size)]
    for h_idx, cost in sorted_items:
        load, rank = heapq.heappop(loads)
        groups[rank].append(h_idx)
        heapq.heappush(loads, (load + cost, rank))
    return [len(g) for g in groups]


def compute_expected_imbalance(
    seq_lens: List[int],
    num_heads: int = 12,
    world_size: int = 2,
    head_dim: int = 128,
    num_qc: int = 200,
    num_kc: int = 800,
    top_p: float = 0.9,
    min_kc_ratio: float = 0.10,
    spread: float = 0.15,
    heavy_head_ratio: float = 0.0,
) -> Dict:
    """
    For each sequence length, compute bottleneck step time:
      step_time = max_rank(compute + communication)

    Comparing Uniform [H/P, H/P] vs Balanced (DP-solved) head allocation.
    The KEY metric: can balanced allocation reduce the bottleneck rank's time
    enough to offset the extra communication overhead?
    """
    svg = _try_import_svg()
    solve_alloc = svg[0] if svg else None

    results = {
        'seq_lens': [],
        'uniform': {'per_rank_comp': [], 'comm_ms': [], 'bottleneck_ms': []},
        'balanced': {'per_rank_comp': [], 'comm_ms': [], 'bottleneck_ms': [],
                     'allocations': [], 'speedup': []},
    }

    for S in seq_lens:
        results['seq_lens'].append(S)

        per_head_ms = estimate_per_head_times(
            S, num_heads, head_dim, num_qc, num_kc,
            top_p, min_kc_ratio, spread, heavy_head_ratio)
        burdens = simulate_per_head_burdens(
            num_heads, num_qc, num_kc, top_p, min_kc_ratio,
            spread, heavy_head_ratio)

        # ---- Uniform [H/P, H/P] ----
        H_per = num_heads // world_size
        uniform_comp = []
        for r in range(world_size):
            head_ids = list(range(r * H_per, (r + 1) * H_per))
            uniform_comp.append(sum(per_head_ms[h] for h in head_ids))
        uniform_comm = estimate_communication_time(
            S, H_per, head_dim, world_size, is_balanced=False)
        uniform_bn = max(uniform_comp) + uniform_comm

        results['uniform']['per_rank_comp'].append(uniform_comp)
        results['uniform']['comm_ms'].append(uniform_comm)
        results['uniform']['bottleneck_ms'].append(uniform_bn)

        # ---- Balanced (DP solver or greedy fallback) ----
        if solve_alloc:
            idx_list, num_list = solve_alloc(burdens, world_size, exact_for_2=True)
        else:
            # Fallback: use per_head_ms directly
            sorted_items = sorted(enumerate(per_head_ms), key=lambda x: -x[1])
            loads = [(0.0, i) for i in range(world_size)]
            heapq.heapify(loads)
            groups = [[] for _ in range(world_size)]
            for h_idx, cost in sorted_items:
                load, rank = heapq.heappop(loads)
                groups[rank].append(h_idx)
                heapq.heappush(loads, (load + cost, rank))
            idx_list = []
            for g in groups:
                idx_list.extend(g)
            num_list = [len(g) for g in groups]

        # Map idx_list to per-rank compute
        balanced_comp = [0.0] * world_size
        head_ptr = 0
        for r in range(world_size):
            n = num_list[r]
            rank_heads = idx_list[head_ptr:head_ptr + n]
            balanced_comp[r] = sum(per_head_ms[h] for h in rank_heads)
            head_ptr += n

        avg_heads = sum(num_list) / len(num_list)
        balanced_comm = estimate_communication_time(
            S, int(avg_heads), head_dim, world_size, is_balanced=True)
        balanced_bn = max(balanced_comp) + balanced_comm
        speedup = uniform_bn / max(balanced_bn, 1e-8)

        results['balanced']['per_rank_comp'].append(balanced_comp)
        results['balanced']['comm_ms'].append(balanced_comm)
        results['balanced']['bottleneck_ms'].append(balanced_bn)
        results['balanced']['allocations'].append(num_list)
        results['balanced']['speedup'].append(speedup)

    return results


def print_analysis_report(results, args):
    """Print detailed theoretical analysis report."""
    print()
    print("=" * 80)
    print("  THEORETICAL ANALYSIS: Compute Imbalance vs Sequence Length")
    print(f"  Model: {args.num_heads} heads, head_dim={args.head_dim}, world_size=2")
    print(f"  K-Means: qc={args.num_qc}, kc={args.num_kc}, top_p={args.top_p}")
    print(f"  Per-head sparsity spread: +/-{args.sparsity_spread*100:.0f}%"
          f"{', heavy heads: ' + str(int(args.heavy_head_ratio*100)) + '%' if args.heavy_head_ratio > 0 else ''}")
    print("  Metric: BOTTLENECK step time = max_rank(compute + communication)")
    print("=" * 80)

    seq_lens = results['seq_lens']
    n = len(seq_lens)

    # ---- Table 1: Bottleneck comparison ----
    print(f"\n  [1] BOTTLENECK COMPARISON (lower = better)")
    print(f"  {'S':>8} | {'Uniform':>32} | {'Balanced':>32} |")
    print(f"  {' ':>8} | {'R0_comp':>8} {'R1_comp':>8} {'comm':>8} {'total':>8} | "
          f"{'R0_comp':>8} {'R1_comp':>8} {'comm':>8} {'total':>8} | {'Spd':>6}")
    print(f"  {'-'*8}-+-{'-'*8}-{'-'*8}-{'-'*8}-{'-'*8}-+-"
          f"{'-'*8}-{'-'*8}-{'-'*8}-{'-'*8}-+-{'-'*6}")

    for i in range(n):
        S = seq_lens[i]
        uc0, uc1 = results['uniform']['per_rank_comp'][i]
        uc = results['uniform']['comm_ms'][i]
        ut = results['uniform']['bottleneck_ms'][i]
        bc0, bc1 = results['balanced']['per_rank_comp'][i]
        bc = results['balanced']['comm_ms'][i]
        bt = results['balanced']['bottleneck_ms'][i]
        sp = results['balanced']['speedup'][i]
        alloc = results['balanced']['allocations'][i]

        winner = "V2" if sp > 1.02 else "STD" if sp < 0.98 else "TIE"
        print(f"  {S:>8} | {uc0:8.1f} {uc1:8.1f} {uc:8.1f} {ut:8.1f} | "
              f"{bc0:8.1f} {bc1:8.1f} {bc:8.1f} {bt:8.1f} | "
              f"{sp:5.3f}x {winner} [{alloc[0]},{alloc[1]}]")

    # ---- Table 2: Compute vs Communication ratio ----
    print(f"\n  [2] COMMUNICATION OVERHEAD")
    print(f"  {'S':>8} | {'U_comp':>8} {'U_comm':>8} {'U_%':>6} | "
          f"{'B_comp':>8} {'B_comm':>8} {'B_%':>6} | {'Extra':>8}")
    print(f"  {'-'*8}-+-{'-'*8}-{'-'*8}-{'-'*6}-+-"
          f"{'-'*8}-{'-'*8}-{'-'*6}-+-{'-'*8}")

    for i in range(n):
        S = seq_lens[i]
        uc = results['uniform']['comm_ms'][i]
        um = max(results['uniform']['per_rank_comp'][i])
        bc = results['balanced']['comm_ms'][i]
        bm = max(results['balanced']['per_rank_comp'][i])
        uc_pct = uc / max(uc + um, 1e-8) * 100
        bc_pct = bc / max(bc + bm, 1e-8) * 100

        print(f"  {S:>8} | {um:8.1f} {uc:8.1f} {uc_pct:5.1f}% | "
              f"{bm:8.1f} {bc:8.1f} {bc_pct:5.1f}% | {bc - uc:+7.1f}ms")

    # ---- Table 3: Imbalance ratio (max/min compute per rank) ----
    print(f"\n  [3] COMPUTE IMBALANCE (max/min)")
    print(f"  {'S':>8} | {'Unif Imb':>10} | {'Bal Imb':>10} | {'Winner':>8}")
    print(f"  {'-'*8}-+-{'-'*10}-+-{'-'*10}-+-{'-'*8}")
    for i in range(n):
        S = seq_lens[i]
        uc = results['uniform']['per_rank_comp'][i]
        bc = results['balanced']['per_rank_comp'][i]
        ui = max(uc) / (min(uc) + 1e-8)
        bi = max(bc) / (min(bc) + 1e-8)
        w = "Unif" if ui <= bi else "Bal"
        print(f"  {S:>8} | {ui:9.4f}x | {bi:9.4f}x | {w:>8}")

    # ---- Section 4: Speedup curve ----
    print(f"\n  [4] NET SPEEDUP (V2 Balanced / Standard)")
    print(f"  {'S':>8} | {'Speedup':>8} | {'':^{BAR_WIDTH}}")
    print(f"  {'-'*8}-+-{'-'*8}-+-{'-'*BAR_WIDTH}")

    speedups = [results['balanced']['speedup'][i] for i in range(n)]
    for i in range(n):
        S = seq_lens[i]
        sp = speedups[i]
        # Visual bar: <1.0 leans left, >1.0 leans right
        mid = int(BAR_WIDTH * 0.45)
        pos = int(np.clip(mid + (sp - 1.0) * BAR_WIDTH * 2, 0, BAR_WIDTH - 1))
        bar_chars = ['.'] * BAR_WIDTH
        bar_chars[mid] = '|'
        bar_chars[pos] = 'V' if pos != mid else '|'
        bar = ''.join(bar_chars)
        win = "V2" if sp > 1.02 else "STD" if sp < 0.98 else "~"
        print(f"  {S:>8} | {sp:7.4f}x | {bar} {win}")

    # ---- Final recommendation ----
    print(f"\n  {'='*60}")
    print("  RECOMMENDATION")
    print(f"  {'='*60}")

    for i in range(n):
        S = seq_lens[i]
        sp = speedups[i]
        alloc = results['balanced']['allocations'][i]
        uc = results['uniform']['comm_ms'][i]
        um = max(results['uniform']['per_rank_comp'][i])
        bc = results['balanced']['comm_ms'][i]
        bm = max(results['balanced']['per_rank_comp'][i])
        ucp = uc / max(uc + um, 1e-8) * 100
        bcp = bc / max(bc + bm, 1e-8) * 100

        if sp > 1.02:
            tag = "+V2"
        elif sp < 0.98:
            tag = "-STD"
        else:
            tag = "=TIE"

        print(f"    S={S:>6}: {tag} alloc={alloc}, speedup={sp:.3f}x, "
              f"comm_pct: {ucp:.0f}%(STD) vs {bcp:.0f}%(V2)")

    # Cross-over advice
    better_v2 = [i for i in range(n) if speedups[i] > 1.01]
    if better_v2:
        crossover = seq_lens[better_v2[0]]
        print(f"\n  V2 Balanced beneficial at S >= {crossover}")
    else:
        print(f"\n  V2 Balanced NOT beneficial in tested range "
              f"({min(seq_lens)}-{max(seq_lens)} tokens)")

    if max(seq_lens) > 50000:
        # Extrapolate
        print(f"\n  Note: test longer S to find the crossover point where")
        print(f"  compute O(S^2) finally outweighs extra V2 communication.")

    print(f"  {'='*60}")
    print()


# =============================================================================
# Section B: GPU Benchmark (torchrun --nproc_per_node=2)
# =============================================================================


def _run_gpu_benchmark(args):
    """Actual GPU benchmark using synthetic data.  Runs under torch.distributed."""
    import torch
    import torch.distributed as dist

    dist.init_process_group(backend='nccl')
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get('LOCAL_RANK', rank))
    torch.cuda.set_device(local_rank)

    if rank == 0:
        print(f"GPU Benchmark: world_size={world_size}, seq_lens={args.seq_lens}")
        print(f"  Warmup: {args.warmup_steps}, Bench: {args.bench_steps}")
        print()

    # Import SVG modules
    try:
        from svg.models.wan.sparse_ulysses_v2 import _uniform_a2a_seq_to_head, _uniform_a2a_head_to_seq
        from svg.kmeans_utils import kmeans_cluster_with_count, identify_dynamic_map_simple
        from svg.flashinfer_patch import dynamic_block_sparse_fwd_flashinfer
        from svg.permute_utils import permute_by_labels, inverse_permute_by_labels
    except ImportError as e:
        if rank == 0:
            print(f"ERROR: Cannot import SVG modules: {e}")
        dist.destroy_process_group()
        return

    cp_group = dist.new_group(list(range(world_size)))

    results: List[Dict] = []
    for S in args.seq_lens:
        S_local = S // world_size
        if rank == 0:
            print(f"[S={S}] Testing...", end=' ', flush=True)

        torch.manual_seed(42 + rank)
        q = torch.randn(1, args.num_heads, S, args.head_dim,
                        device=f'cuda:{local_rank}', dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)

        q_shard = q[:, :, rank * S_local:(rank + 1) * S_local, :].contiguous()

        # === Uniform A2A Fwd ===
        for _ in range(args.warmup_steps):
            _ = _uniform_a2a_seq_to_head(q_shard, cp_group)
        torch.cuda.synchronize()
        dist.barrier(cp_group)
        t0 = time.time()
        for _ in range(args.bench_steps):
            q_u = _uniform_a2a_seq_to_head(q_shard, cp_group)
            torch.cuda.synchronize()
        t1 = time.time()
        a2a_fwd_ms = (t1 - t0) / args.bench_steps * 1000.0

        # === K-Means ===
        H_local = args.num_heads // world_size
        q_local = q_u[:, :H_local, :, :].contiguous()
        centroids = None
        for _ in range(args.warmup_steps):
            _, _, _, _, _, _, _, _ = kmeans_cluster_with_count(
                q_local, q_local, layer_idx=0,
                num_q_centroids=args.num_qc, num_k_centroids=args.num_kc,
                n_iter=50)
            torch.cuda.synchronize()
        centroids = None
        dist.barrier(cp_group)
        t0 = time.time()
        for _ in range(args.bench_steps):
            ql, qc, qsz, qi, kl, kc, ksz, ki = kmeans_cluster_with_count(
                q_local, q_local, layer_idx=0,
                num_q_centroids=args.num_qc, num_k_centroids=args.num_kc,
                n_iter=2, init_centroids=centroids)
            torch.cuda.synchronize()
            centroids = (qc.detach(), kc.detach())
        t1 = time.time()
        kmeans_ms = (t1 - t0) / args.bench_steps * 1000.0

        # === Block-sparse Attention ===
        qc_v = qc.view(1, H_local, args.num_qc, args.head_dim)
        kc_v = kc.view(1, H_local, args.num_kc, args.head_dim)
        qsz_v = qsz.view(1, H_local, args.num_qc)
        ksz_v = ksz.view(1, H_local, args.num_kc)

        dmap = identify_dynamic_map_simple(
            qc_v, kc_v, qsz_v, ksz_v,
            top_p=args.top_p, min_kc_ratio=args.min_kc_ratio)

        ql_flat = ql.view(1 * H_local, S)
        kl_flat = kl.view(1 * H_local, S)
        q_perm, q_sorted = permute_by_labels(q_local, ql_flat, dim=2)
        k_perm, k_sorted = permute_by_labels(q_local, kl_flat, dim=2)
        v_perm, _ = permute_by_labels(q_local, kl_flat, dim=2,
                                       sorted_indices=k_sorted)

        for _ in range(args.warmup_steps):
            _ = dynamic_block_sparse_fwd_flashinfer(
                q_perm, k_perm, v_perm,
                dmap.view(1, H_local, args.num_qc, args.num_kc),
                qsz_v, ksz_v, is_cpu=False)
            torch.cuda.synchronize()

        dist.barrier(cp_group)
        t0 = time.time()
        for _ in range(args.bench_steps):
            _ = dynamic_block_sparse_fwd_flashinfer(
                q_perm, k_perm, v_perm,
                dmap.view(1, H_local, args.num_qc, args.num_kc),
                qsz_v, ksz_v, is_cpu=False)
            torch.cuda.synchronize()
        t1 = time.time()
        compute_ms = (t1 - t0) / args.bench_steps * 1000.0

        # === Uniform A2A Rev ===
        q_u_shard = q_local[:, :, rank * S_local:(rank + 1) * S_local, :].contiguous()
        dist.barrier(cp_group)
        t0 = time.time()
        for _ in range(args.bench_steps):
            _ = _uniform_a2a_head_to_seq(q_local, cp_group)
            torch.cuda.synchronize()
        t1 = time.time()
        a2a_rev_ms = (t1 - t0) / args.bench_steps * 1000.0

        local = {
            'S': S, 'rank': rank,
            'a2a_fwd_ms': a2a_fwd_ms,
            'a2a_rev_ms': a2a_rev_ms,
            'kmeans_ms': kmeans_ms,
            'compute_ms': compute_ms,
            'total_ms': a2a_fwd_ms + a2a_rev_ms + kmeans_ms + compute_ms,
            'heads_local': H_local,
        }

        all_local = [None] * world_size
        dist.all_gather_object(all_local, local, group=cp_group)
        results.append(all_local)

        if rank == 0:
            r0 = all_local[0]
            r1 = all_local[1]
            c0, c1 = r0['compute_ms'], r1['compute_ms']
            imb = max(c0, c1) / (min(c0, c1) + 1e-8)
            print(f"R0={c0:.2f}ms R1={c1:.2f}ms imb={imb:.3f}x | "
                  f"total: R0={r0['total_ms']:.1f}ms R1={r1['total_ms']:.1f}ms")

        del q, k, v, q_shard, q_u, q_local
        torch.cuda.empty_cache()

    if rank == 0:
        _print_benchmark_summary(results)

    dist.destroy_process_group()


def _print_benchmark_summary(results):
    """Final summary table for GPU benchmark."""
    print()
    print("=" * 80)
    print("  GPU BENCHMARK SUMMARY: Imbalance vs Sequence Length")
    print("=" * 80)
    header = (f"  {'S':>8} | {'R0 comp':>8} {'R1 comp':>8} {'Imb':>7} | "
              f"{'R0 total':>8} {'R1 total':>8} | {'KMeans':>8} {'A2A Fwd':>8}")
    print(header)
    print(f"  {'-'*8}-+-{'-'*8}-{'-'*8}-{'-'*7}-+-"
          f"{'-'*8}-{'-'*8}-+-{'-'*8}-{'-'*8}")

    for pair in results:
        r0 = pair[0]
        r1 = pair[1]
        imb = max(r0['compute_ms'], r1['compute_ms']) / (min(r0['compute_ms'], r1['compute_ms']) + 1e-8)
        print(f"  {r0['S']:>8} | {r0['compute_ms']:8.2f} {r1['compute_ms']:8.2f} {imb:6.3f}x | "
              f"{r0['total_ms']:8.1f} {r1['total_ms']:8.1f} | "
              f"{r0['kmeans_ms']:8.2f} {r0['a2a_fwd_ms']:8.2f}")

    print()
    print("  NOTE: This measures ONLY uniform [H/P, H/P] allocation.")
    print("  Imbalance >1.0x with equal heads = natural head-level variation.")
    print("  This is the imbalance V2 *could* fix, at the cost of extra comm.")
    print("=" * 80)


# =============================================================================
# Main
# =============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark compute imbalance vs sequence length")
    parser.add_argument('--mode', type=str, default='analyze',
                        choices=['analyze', 'benchmark'],
                        help="analyze (no GPU) | benchmark (torchrun)")
    parser.add_argument('--seq-lens', type=int, nargs='+',
                        default=[500, 1000, 2000, 3000, 4000, 6240, 8000,
                                 12000, 16000, 24000, 48000, 96000],
                        help="Sequence lengths (tokens)")
    parser.add_argument('--num-heads', type=int, default=12)
    parser.add_argument('--head-dim', type=int, default=128)
    parser.add_argument('--num-qc', type=int, default=200)
    parser.add_argument('--num-kc', type=int, default=800)
    parser.add_argument('--top-p', type=float, default=0.9)
    parser.add_argument('--min-kc-ratio', type=float, default=0.10)
    parser.add_argument('--sparsity-spread', type=float, default=0.15,
                        help="Per-head sparsity variation (+/- from top_p)")
    parser.add_argument('--heavy-head-ratio', type=float, default=0.0,
                        help="Fraction of heads that are 3-5x more expensive (0-1)")
    # GPU benchmark options
    parser.add_argument('--warmup-steps', type=int, default=5)
    parser.add_argument('--bench-steps', type=int, default=10)

    args = parser.parse_args()

    if args.mode == 'analyze':
        results = compute_expected_imbalance(
            seq_lens=args.seq_lens,
            num_heads=args.num_heads,
            world_size=2,
            head_dim=args.head_dim,
            num_qc=args.num_qc,
            num_kc=args.num_kc,
            top_p=args.top_p,
            min_kc_ratio=args.min_kc_ratio,
            spread=args.sparsity_spread,
            heavy_head_ratio=args.heavy_head_ratio,
        )
        print_analysis_report(results, args)

    elif args.mode == 'benchmark':
        if 'RANK' not in os.environ and 'LOCAL_RANK' not in os.environ:
            print("ERROR: --mode benchmark requires torchrun.")
            print("Usage: torchrun --nproc_per_node=2 "
                  "scripts/bench_seqlen_imbalance.py --mode benchmark")
            sys.exit(1)
        _run_gpu_benchmark(args)


if __name__ == '__main__':
    main()
