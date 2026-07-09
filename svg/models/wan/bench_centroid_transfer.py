"""
Benchmark: centroid transfer vs recompute for V2 EAR path.

Compares:
  A) Transfer: redistribute centroids via all-to-all (current approach)
  B) Recompute: re-run K-Means locally on balanced layout after QKV redistribution

Launch:
    torchrun --nproc_per_node=2 --master_port=29530 \
        svg/models/wan/bench_centroid_transfer.py

Configurable via env vars:
    S=sequence_length  H=num_heads  D=head_dim  QC=num_qc  KC=num_kc
    ITERS_INIT=kmeans_iter_init  ITERS_STEP=kmeans_iter_step
    WARMUP=warmup_steps  BENCH=bencmark_steps
"""

import os
import sys
import time
import torch
import torch.distributed as dist

# ── Config from env ──────────────────────────────────────────────
S = int(os.environ.get("S", "15600"))       # sequence length (Wan 1.3B typical)
H = int(os.environ.get("H", "12"))          # total heads
D = int(os.environ.get("D", "128"))         # head dim
QC = int(os.environ.get("QC", "300"))       # Q centroids
KC = int(os.environ.get("KC", "800"))       # K centroids
ITERS_INIT = int(os.environ.get("ITERS_INIT", "50"))
ITERS_STEP = int(os.environ.get("ITERS_STEP", "2"))
WARMUP = int(os.environ.get("WARMUP", "5"))
BENCH = int(os.environ.get("BENCH", "50"))

# ── Setup ────────────────────────────────────────────────────────
rank = int(os.environ["RANK"])
world_size = int(os.environ["WORLD_SIZE"])
local_rank = int(os.environ.get("LOCAL_RANK", rank)) % torch.cuda.device_count()
torch.cuda.set_device(local_rank)
dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
device = torch.device(f"cuda:{local_rank}")

P = world_size
assert H % P == 0, f"H ({H}) must be divisible by P ({P})"
H_per_rank = H // P

# Add repo root to path (same pattern as production scripts)
_repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _repo_root)
from svg.kmeans_utils import batch_kmeans_Euclid

# Import V2 comm primitives
from sparse_ulysses_v2 import _balanced_head_redistribute


def build_uneven_allocation(H, P):
    """Deterministic uneven allocation (same pattern as prod)."""
    base = H // P
    idx_list = list(range(H))
    num_list = [base] * P
    if P >= 2 and base >= 1:
        num_list[0] += 1
        num_list[-1] -= 1
    return idx_list, num_list


def bench_transfer(q_u, k_u, idx_list, num_list, src_num_list, cp_group):
    """
    Approach A (current): redistribute centroids via all-to-all.

    Simulates: _redistribute_head_meta(qcentroids) + _redistribute_head_meta(kcentroids)
    """
    B, H_u, S_full, D = q_u.shape

    # Compute centroids on uniform layout (this cost is SHARED, not timed)
    qc_u = torch.randn(B, H_u, QC, D, device=device, dtype=q_u.dtype)
    kc_u = torch.randn(B, H_u, KC, D, device=device, dtype=k_u.dtype)

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Redistribute qcentroids
    qc_b = _balanced_head_redistribute(
        qc_u, cp_group, idx_list, num_list, src_num_list
    )
    # Redistribute kcentroids
    kc_b = _balanced_head_redistribute(
        kc_u, cp_group, idx_list, num_list, src_num_list
    )

    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms, qc_b, kc_b


def bench_recompute(q_b, k_b, idx_list, num_list, src_num_list, cp_group):
    """
    Approach B (alternative): re-run K-Means locally on balanced layout.

    No centroid communication needed. Recomputes from q_b, k_b.
    Uses cold-start (warm centroids from uniform layout don't map 1:1).
    """
    B, H_b, S_full, D = q_b.shape

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Re-run K-Means on balanced layout
    qlabels, qcentroids, qc_sizes, qiter = batch_kmeans_Euclid(
        q_b.reshape(B * H_b, S_full, D),
        n_clusters=QC,
        max_iters=ITERS_STEP,  # could be cold or warm — use step budget
        init_centroids=None,    # no warm start available
    )
    klabels, kcentroids, kc_sizes, kiter = batch_kmeans_Euclid(
        k_b.reshape(B * H_b, S_full, D),
        n_clusters=KC,
        max_iters=ITERS_STEP,
        init_centroids=None,
    )

    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Reshape back
    qcentroids = qcentroids.reshape(B, H_b, QC, D)
    kcentroids = kcentroids.reshape(B, H_b, KC, D)

    return elapsed_ms, qcentroids, kcentroids


def bench_recompute_warm(q_b, k_b, qc_u, kc_u, old_head_ids, new_head_ids,
                          idx_list, num_list, src_num_list, cp_group):
    """
    Approach C (hybrid): map uniform centroids to balanced heads locally,
    then use them as warm-start for K-Means on balanced layout.
    Avoids A2A but gets faster convergence.
    """
    B, H_b, S_full, D = q_b.shape
    H_u = qc_u.shape[1]

    # Build mapping from uniform head IDs → new balanced head IDs
    # old_head_ids[i] = global head id of uniform local head i
    # new_head_ids[j] = global head id of balanced local head j
    old_to_new = {}
    for old_local, gid in enumerate(old_head_ids):
        if gid in new_head_ids:
            new_local = new_head_ids.index(gid)
            old_to_new[old_local] = new_local

    # Build init_centroids for balanced layout (local mapping only — heads that
    # stayed on this rank keep their centroids; missing heads get zeros).
    init_qc = torch.zeros(B, H_b, QC, D, device=device, dtype=q_b.dtype)
    init_kc = torch.zeros(B, H_b, KC, D, device=device, dtype=q_b.dtype)
    for old_local, new_local in old_to_new.items():
        init_qc[:, new_local] = qc_u[:, old_local]
        init_kc[:, new_local] = kc_u[:, old_local]

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    qlabels, qcentroids, qc_sizes, qiter = batch_kmeans_Euclid(
        q_b.reshape(B * H_b, S_full, D),
        n_clusters=QC,
        max_iters=ITERS_STEP,
        init_centroids=init_qc.reshape(B * H_b, QC, D),
    )
    klabels, kcentroids, kc_sizes, kiter = batch_kmeans_Euclid(
        k_b.reshape(B * H_b, S_full, D),
        n_clusters=KC,
        max_iters=ITERS_STEP,
        init_centroids=init_kc.reshape(B * H_b, KC, D),
    )

    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    qcentroids = qcentroids.reshape(B, H_b, QC, D)
    kcentroids = kcentroids.reshape(B, H_b, KC, D)

    return elapsed_ms, qcentroids, kcentroids


def main():
    if rank == 0:
        print("=" * 70)
        print("  Centroid Transfer vs Recompute Benchmark")
        print(f"  S={S}  H={H}  D={D}  QC={QC}  KC={KC}  P={P}")
        print(f"  iters_init={ITERS_INIT}  iters_step={ITERS_STEP}")
        print(f"  warmup={WARMUP}  bench={BENCH}")
        print("=" * 70)
        print()
        print(f"{'Approach':<20} {'mean(ms)':>10} {'std(ms)':>10} {'min(ms)':>10} {'max(ms)':>10}")
        print("-" * 60)

    B = 1
    S_local = S // P
    idx_list, num_list = build_uneven_allocation(H, P)
    src_num_list = [H_per_rank] * P

    # ── Build synthetic Q/K in UNIFORM layout (post step ①) ──────
    # These are per-rank: [B, H/P, S_full, D]
    q_u = torch.randn(B, H_per_rank, S, D, device=device, dtype=torch.float32)
    k_u = torch.randn(B, H_per_rank, S, D, device=device, dtype=torch.float32)

    # Pre-compute balanced Q/K (we need q_b, k_b for recompute approaches)
    # This redistributes QKV — same as step ④ in production
    q_b = _balanced_head_redistribute(q_u, dist.group.WORLD, idx_list, num_list, src_num_list)
    k_b = _balanced_head_redistribute(k_u, dist.group.WORLD, idx_list, num_list, src_num_list)
    H_b = q_b.shape[1]

    # Build head ID mappings for this rank
    my_rank = rank
    uniform_start = my_rank * H_per_rank
    old_head_ids = list(range(uniform_start, uniform_start + H_per_rank))
    my_balanced_start = sum(num_list[:my_rank])
    new_head_ids = list(idx_list[my_balanced_start:my_balanced_start + num_list[my_rank]])

    # Pre-compute centroids for uniform layout (shared cost, not timed)
    qc_u_full = torch.randn(B, H_per_rank, QC, D, device=device, dtype=torch.float32)
    kc_u_full = torch.randn(B, H_per_rank, KC, D, device=device, dtype=torch.float32)

    # ── Benchmark ─────────────────────────────────────────────────
    results = {"transfer": [], "recompute": [], "recompute_warm": []}

    for i in range(WARMUP + BENCH):
        # A: Transfer
        t_ms, _, _ = bench_transfer(
            q_u, k_u, idx_list, num_list, src_num_list, dist.group.WORLD
        )
        if i >= WARMUP:
            results["transfer"].append(t_ms)

        # B: Recompute (cold)
        t_ms, _, _ = bench_recompute(
            q_b, k_b, idx_list, num_list, src_num_list, dist.group.WORLD
        )
        if i >= WARMUP:
            results["recompute"].append(t_ms)

        # C: Recompute (warm-start from mapped centroids)
        t_ms, _, _ = bench_recompute_warm(
            q_b, k_b, qc_u_full, kc_u_full,
            old_head_ids, new_head_ids,
            idx_list, num_list, src_num_list, dist.group.WORLD
        )
        if i >= WARMUP:
            results["recompute_warm"].append(t_ms)

    # ── Report (rank 0 aggregates) ─────────────────────────────────
    for name in ["transfer", "recompute", "recompute_warm"]:
        local_t = torch.tensor([float(sum(results[name])), float(len(results[name]))], device=device)
        # All-reduce to get cross-rank average
        dist.all_reduce(local_t, op=dist.ReduceOp.SUM, group=dist.group.WORLD)
        total_ms, total_count = local_t[0].item(), local_t[1].item()
        avg_ms = total_ms / total_count

        # Also compute per-rank stats
        arr = torch.tensor(results[name], device=device)
        local_mean = arr.mean().item()
        local_std = arr.std().item()
        local_min = arr.min().item()
        local_max = arr.max().item()

        label = {
            "transfer": "A) Transfer",
            "recompute": "B) Recompute(cold)",
            "recompute_warm": "C) Recompute(warm)",
        }[name]

        print(f"[rank {rank}] {label:<20} {local_mean:10.4f} {local_std:10.4f} {local_min:10.4f} {local_max:10.4f}")

    # ── Rank 0 summary ────────────────────────────────────────────
    if rank == 0:
        print()
        print("Note: Transfer = 2 NCCL all-to-all calls for centroids")
        print("      Recompute(cold) = local K-Means with ITERS_STEP iters, no init")
        print("      Recompute(warm) = local K-Means with ITERS_STEP iters, mapped centroids as init")
        print()
        print("This measures ONLY the centroid step. Full QKV redistribution is NOT included")
        print("(it's identical cost for both approaches).")
        print("=" * 70)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
