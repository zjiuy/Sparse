"""Benchmark dense vs sparse ring — long sequences × variable sparsity.

Sparse wins when:  bw_saved > pack/unpack overhead (~2-3ms).
This requires  long S  AND  low density (<0.3).

Run:
    torchrun --nproc_per_node=2 scripts/bench_ring_dense_vs_sparse.py
    torchrun --nproc_per_node=4 scripts/bench_ring_dense_vs_sparse.py
"""

import json, os, time
from collections import defaultdict
from datetime import datetime
from typing import Dict, Tuple

import numpy as np
import torch
import torch.distributed as dist

from svg.models.wan.sparse_ulysses_v3 import (
    _compute_k_needed_mask,
    _ring_build_union,
    _pack_kv_sparse,
    ring_p2p_sequential_attention,
    ring_p2p_overlap_attention,
    ring_p2p_sparse_attention,
    ring_p2p_overlap_sparse_attention,
    ring_all_gather_sparse_attention,
)

LOG_DIR = os.environ.get("BENCH_LOG_DIR", "./logs/bench")
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

# ═══════════════════════════════════════════════════════════════════════
# Config grid
# ═══════════════════════════════════════════════════════════════════════

# (B, H, S, D, label)
SEQ_CONFIGS = [
    (1, 16,  32768,  128,  "32K,  16 heads"),
    (1, 16,  65536,  128,  "65K,  16 heads"),
    (1, 16,  131072, 128,  "131K, 16 heads"),
    (1, 8,   262144, 128,  "262K,  8 heads"),
    (1, 4,   524288, 128,  "524K,  4 heads"),
]

# Target densities (lower = sparser)
DENSITY_TARGETS = [0.10, 0.20, 0.30, 0.50]

NUM_QC = 50
NUM_KC = 200
KMEANS_ITERS = 3
SCALE = 128 ** -0.5


# ═══════════════════════════════════════════════════════════════════════
# Sparse metadata generation
# ═══════════════════════════════════════════════════════════════════════

def make_sparse_meta(q, k, cp_group, num_qc, num_kc, target_density, max_iters):
    """Seq-parallel K-Means → threshold blocks to hit target_density."""
    from svg.kmeans_utils import batch_kmeans_euclid_sp

    B, H, S_local, D = q.shape
    device = q.device

    t0 = time.time()
    qlabels, _, qc_sizes, _ = batch_kmeans_euclid_sp(
        q.reshape(B * H, S_local, D),
        n_clusters=num_qc, max_iters=max_iters,
        init_centroids=None, cp_group=cp_group,
    )
    klabels, _, kc_sizes, _ = batch_kmeans_euclid_sp(
        k.reshape(B * H, S_local, D),
        n_clusters=num_kc, max_iters=max_iters,
        init_centroids=None, cp_group=cp_group,
    )
    torch.cuda.synchronize()
    kmeans_ms = (time.time() - t0) * 1000.0

    # Build dynamic_map at target density
    qc_v = qc_sizes.view(B, H, num_qc).float()
    kc_v = kc_sizes.view(B, H, num_kc).float()
    block_mass = qc_v[:, :, :, None] * kc_v[:, :, None, :]
    flat = block_mass.reshape(B, H, -1)
    k = max(1, int(flat.shape[-1] * target_density))
    threshold = flat.topk(k, dim=-1, largest=True).values[:, :, -1:]
    dynamic_map = block_mass >= threshold.unsqueeze(-1)

    return qlabels, klabels, dynamic_map, kmeans_ms


def compute_metrics(qlabels, klabels, dynamic_map, k, v, cp_group):
    """Actual density, active blocks, bandwidth saving %."""
    B, H, S_local, D = k.shape
    P = dist.get_world_size(cp_group) if cp_group is not None else 1

    density = dynamic_map.float().mean().item()
    active_blocks = dynamic_map.sum(dim=(2, 3)).float().mean().item()

    needed_mask = _compute_k_needed_mask(qlabels, dynamic_map)
    if P > 1:
        ranks = list(range(P))
        my_rank = dist.get_rank(cp_group)
        send_to = ranks[(my_rank + 1) % P]
        recv_from = ranks[(my_rank - 1) % P]
        union_mask = _ring_build_union(needed_mask, P, send_to, recv_from, cp_group)
    else:
        union_mask = needed_mask

    klabels_flat = klabels.reshape(B * H, S_local)
    _, _, _, union_rows = _pack_kv_sparse(k, v, klabels_flat, union_mask)
    full_rows = B * H * S_local
    est_save = (1.0 - union_rows / max(full_rows, 1)) * 100
    return density, active_blocks, est_save


# ═══════════════════════════════════════════════════════════════════════
# Bench helper
# ═══════════════════════════════════════════════════════════════════════

def bench(fn, args, warmup=2, iters=5):
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn(*args)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(times)), float(np.min(times)), float(np.max(times))


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    P = dist.get_world_size()
    local_rank = rank % torch.cuda.device_count()
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    cp_group = dist.group.WORLD

    gpu_name = torch.cuda.get_device_name(local_rank)
    gpu_mem = torch.cuda.get_device_properties(local_rank).total_memory / 1024**3

    LOG_BASE = os.path.join(LOG_DIR, f"ring_long_sparse_P{P}_{TIMESTAMP}")
    LOG_TXT = LOG_BASE + ".txt"
    LOG_JSON = LOG_BASE + ".json"

    def log(s=""):
        if rank == 0:
            print(s, flush=True)
            os.makedirs(LOG_DIR, exist_ok=True)
            with open(LOG_TXT, "a", encoding="utf-8") as f:
                f.write(s + "\n")

    log(f"\n{'='*100}")
    log(f"  Ring Attention — Dense vs Sparse  |  P={P} GPUs ({gpu_name}, {gpu_mem:.0f} GiB)")
    log(f"  K-Means: qc={NUM_QC} kc={NUM_KC}  |  densities: {DENSITY_TARGETS}")
    log(f"{'='*100}")

    json_results = []
    ITERS = 5

    for B, H, S, D, label in SEQ_CONFIGS:
        S_local = S // P
        if S % P != 0:
            log(f"\n  ⏭ {label} SKIP (S={S} not divisible by P={P})")
            continue

        mem_per_gpu = B * H * S_local * D * 2 * 3 / 1024**3
        if mem_per_gpu > 0.80 * gpu_mem:
            log(f"\n  ⏭ {label} SKIP ({mem_per_gpu:.1f}/{gpu_mem:.0f} GiB local)")
            continue

        # ── Create data ──
        torch.manual_seed(42)
        q_full = torch.randn(B, H, S, D, device=device, dtype=torch.float16)
        k_full = torch.randn(B, H, S, D, device=device, dtype=torch.float16)
        v_full = torch.randn(B, H, S, D, device=device, dtype=torch.float16)
        q = q_full[:, :, rank * S_local:(rank+1) * S_local, :].contiguous()
        k = k_full[:, :, rank * S_local:(rank+1) * S_local, :].contiguous()
        v = v_full[:, :, rank * S_local:(rank+1) * S_local, :].contiguous()
        mem_kv = k.numel() * k.element_size() / 1024**2

        # ── Dense baselines (run ONCE) ──
        dense = {}
        for dname, dfn in [
            ("dense_p2p_seq",     ring_p2p_sequential_attention),
            ("dense_p2p_overlap", ring_p2p_overlap_attention),
        ]:
            try:
                dense[dname] = bench(dfn, (q, k, v, cp_group, SCALE), warmup=2, iters=ITERS)
            except torch.cuda.OutOfMemoryError:
                dense[dname] = (float('inf'), float('inf'), float('inf'))

        baseline = dense["dense_p2p_seq"][0]

        log(f"\n  {'─'*95}")
        log(f"  {label}  |  S_full={S}  S_local={S_local}  |  "
            f"local K/V={mem_kv:.0f} MiB  |  P2P bandwidth ≈ {(P-1)*S_local*D*2*2/1e6:.0f} MB/step")
        log(f"  {'Density':>7s}  {'Method':<24s} {'avg ms':>9s} {'min ms':>9s} "
            f"{'max ms':>9s} {'vs dense':>10s}  {'bw_save':>7s}  notes")
        log(f"  {'─'*95}")

        # Dense rows (printed once, before sparse)
        for dname, (avg, lo, hi) in dense.items():
            if avg == float('inf'):
                continue
            tag = f"{baseline/avg:.2f}x ⬆" if avg < baseline * 0.97 else f"{baseline/avg:.2f}x"
            bw = (P-1) * S_local * D * 4 / (avg/1000) / 1e9 if avg > 0 else 0
            log(f"  {'—':>7s}  {dname:<24s} {avg:8.2f}ms  {lo:8.2f}ms  {hi:8.2f}ms  "
                f"{tag:>10s}  {'':>7s}  {'full K/V, serial' if 'seq' in dname else 'full K/V, overlap'}")

        # ── Sparse methods (vary density) ──
        for target_density in DENSITY_TARGETS:
            qlabels, klabels, dynamic_map, kmeans_ms = make_sparse_meta(
                q, k, cp_group, NUM_QC, NUM_KC, target_density, KMEANS_ITERS)
            act_density, act_blocks, est_save = compute_metrics(
                qlabels, klabels, dynamic_map, k, v, cp_group)

            for sname, sfn in [
                ("sparse_p2p",           ring_p2p_sparse_attention),
                ("sparse_all_gather",    ring_all_gather_sparse_attention),
            ]:
                try:
                    avg, lo, hi = bench(
                        sfn, (q, k, v, qlabels, klabels, dynamic_map, cp_group, SCALE),
                        warmup=2, iters=ITERS)
                except torch.cuda.OutOfMemoryError:
                    log(f"  {act_density:6.3f}   {sname:<24s} {'OOM':>9s}")
                    continue

                vs = baseline / avg if avg > 0 else 0
                if vs > 1.05:
                    tag = f"{vs:.2f}x ⬆ WIN"
                elif vs < 0.95:
                    tag = f"{vs:.2f}x ⬇"
                else:
                    tag = f"{vs:.2f}x  —"

                log(f"  {act_density:6.3f}   {sname:<24s} {avg:8.2f}ms  {lo:8.2f}ms  "
                    f"{hi:8.2f}ms  {tag:>10s}  {est_save:5.0f}%   "
                    f"blocks/head={act_blocks:.0f}")

                json_results.append({
                    "P": P, "label": label, "B": B, "H": H, "S": S, "D": D, "S_local": S_local,
                    "target_density": target_density, "actual_density": round(act_density, 4),
                    "active_blocks_per_head": round(act_blocks, 1),
                    "est_bandwidth_save_pct": round(est_save, 1),
                    "kmeans_ms": round(kmeans_ms, 2),
                    "method": sname,
                    "avg_ms": round(avg, 3), "min_ms": round(lo, 3), "max_ms": round(hi, 3),
                    "dense_baseline_ms": round(baseline, 3),
                    "vs_dense": round(vs, 3),
                })

    # ═══ Summary matrix ═══
    log(f"\n  {'='*100}")
    log(f"  Summary: sparse/dense speedup  (>1.00 = sparse WINS)")
    log(f"  {'Config':<22s}", end="")
    for td in DENSITY_TARGETS:
        log(f" {'d={td:.2f} sp_p2p':>14s} {'d={td:.2f} sp_ag':>14s}", end="")
    log()
    log(f"  {'─'*100}")

    by_cfg = defaultdict(dict)
    for r in json_results:
        by_cfg[(r["label"], r["target_density"], r["method"])] = r

    for B, H, S, D, label in SEQ_CONFIGS:
        first = by_cfg.get((label, DENSITY_TARGETS[0], "sparse_p2p"))
        if not first:
            continue
        log(f"  {label:<22s}", end="")
        for td in DENSITY_TARGETS:
            s_p2p = by_cfg.get((label, td, "sparse_p2p"), {}).get("vs_dense", 0)
            s_ag  = by_cfg.get((label, td, "sparse_all_gather"), {}).get("vs_dense", 0)
            p2p_str = f"{s_p2p:5.2f}x" if s_p2p else "    —"
            ag_str  = f"{s_ag:5.2f}x" if s_ag else "    —"
            log(f" {p2p_str:>14s} {ag_str:>14s}", end="")
        log()
    log(f"  {'='*100}")

    out_json = LOG_JSON
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"timestamp": TIMESTAMP, "world_size": P,
                    "gpu_name": gpu_name, "gpu_mem_gib": round(gpu_mem, 1),
                    "results": json_results}, f, indent=2)
    log(f"\n  Report: {LOG_TXT}")
    log(f"  JSON:   {out_json}\n")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
