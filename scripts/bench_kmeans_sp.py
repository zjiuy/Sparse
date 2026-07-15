"""Benchmark K-Means: single-GPU vs sequence-parallel (all-reduce).

Rigorous correctness: Hungarian label matching, centroid alignment, WCSS.
Large-scale: up to 512K tokens, multi-GPU.
Saves results to logs/bench_kmeans_sp_P{N}_{timestamp}.{txt,json}

Run:
    python scripts/bench_kmeans_sp.py                     # P=1 (single GPU baseline)
    torchrun --nproc_per_node=2 scripts/bench_kmeans_sp.py
    torchrun --nproc_per_node=4 scripts/bench_kmeans_sp.py
    torchrun --nproc_per_node=8 scripts/bench_kmeans_sp.py
"""

import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.distributed as dist

dist.init_process_group(backend="nccl")
rank = dist.get_rank()
world_size = dist.get_world_size()
local_rank = rank % torch.cuda.device_count()
torch.cuda.set_device(local_rank)
device = torch.device(f"cuda:{local_rank}")

from svg.kmeans_utils import batch_kmeans_Euclid, batch_kmeans_euclid_sp


# ═══════════════════════════════════════════════════════════
# Logging — rank 0 writes to file, all ranks print to stdout
# ═══════════════════════════════════════════════════════════

LOG_DIR = os.environ.get("BENCH_LOG_DIR", "./logs/bench")
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_BASE = os.path.join(LOG_DIR, f"kmeans_sp_P{world_size}_{TIMESTAMP}")
LOG_TXT = LOG_BASE + ".txt"
LOG_JSON = LOG_BASE + ".json"

# Accumulate structured results on rank 0
_json_results = []


def log_print(*args, **kwargs):
    """Print to stdout (all ranks) AND write to log file (rank 0 only)."""
    msg = " ".join(str(a) for a in args)
    print(msg, **kwargs)
    if rank == 0:
        os.makedirs(LOG_DIR, exist_ok=True)
        with open(LOG_TXT, "a", encoding="utf-8") as f:
            f.write(msg + "\n")


# ── Hungarian matching ──
try:
    from scipy.optimize import linear_sum_assignment as _hungarian
    HAS_HUNGARIAN = True
except ImportError:
    HAS_HUNGARIAN = False
    log_print("⚠ scipy not available — falling back to greedy label matching")

# ── GPU info ──
gpu_name = torch.cuda.get_device_name(local_rank)
gpu_mem = torch.cuda.get_device_properties(local_rank).total_memory / 1024**3


def hungarian_match_labels(ref_labels, tgt_labels, K):
    """Align `tgt_labels` permutation to `ref_labels` via confusion matrix.

    Returns:
        perms: list of [K] tensors — tgt_label i → ref_label perm[i]
        acc:   float                  — per-point agreement after alignment
    """
    B = ref_labels.shape[0]
    total_correct = 0
    total_points = 0
    perms = []
    device_ref = ref_labels.device
    for b in range(B):
        ref = ref_labels[b].ravel().long()
        tgt = tgt_labels[b].ravel().long()
        # Build confusion matrix on CPU (scatter_add on GPU can be slow for this)
        cm = torch.zeros(K, K, dtype=torch.int64, device="cpu")
        idx_cpu = (ref.cpu() * K + tgt.cpu())
        ones = torch.ones(idx_cpu.numel(), dtype=torch.int64)
        cm.put_(idx_cpu, ones, accumulate=True)

        if HAS_HUNGARIAN:
            cm_np = cm.cpu().numpy()
            row_ind, col_ind = _hungarian(-cm_np.astype(np.int64))
            perm = np.zeros(K, dtype=np.int64)
            perm[col_ind] = row_ind
        else:
            perm = np.zeros(K, dtype=np.int64)
            cm_cp = cm.clone()
            for _ in range(K):
                max_val = cm_cp.max()
                if max_val == 0:
                    break
                ri, ci = (cm_cp == max_val).nonzero()[0]
                perm[ci.item()] = ri.item()
                cm_cp[ri, :] = -1
                cm_cp[:, ci] = -1

        perms.append(torch.from_numpy(perm).to(ref_labels.device))
        tgt_mapped = perm[tgt.cpu().numpy()]
        correct = (ref.cpu().numpy() == tgt_mapped).sum()
        total_correct += correct
        total_points += ref.numel()

    acc = total_correct / total_points if total_points > 0 else 0.0
    return perms, acc


def bench_km(fn, *args, warmup=3, iters=10, **kwargs):
    """Return avg ms per call."""
    torch.cuda.synchronize()
    for _ in range(warmup):
        _ = fn(*args, **kwargs)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = fn(*args, **kwargs)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000


# ── Configs — scaled up ──
# (B, S_total, D, K), label
CONFIGS = [
    ((1, 4_096, 128, 200),   "4K tokens, K=200"),
    ((1, 16_384, 128, 200),  "16K tokens, K=200"),
    ((1, 65_536, 128, 200),  "65K tokens, K=200"),
    ((1, 131_072, 128, 200), "131K tokens, K=200"),
    ((1, 262_144, 128, 400), "262K tokens, K=400"),
    ((1, 524_288, 128, 800), "524K tokens, K=800"),
    ((4, 65_536, 128, 200),  "B=4, 65K tokens, K=200"),
    ((4, 131_072, 128, 400), "B=4, 131K tokens, K=400"),
    ((8, 65_536, 128, 200),  "B=8, 65K tokens, K=200"),
]

MAX_ITERS = 10
TOL = 1e-4

cp_group = dist.group.WORLD if world_size > 1 else None

# ── Header ──
SEP_LINE = "─" * 110
log_print(f"\n{'='*110}")
log_print(f"  K-Means: Single-GPU vs Seq-Parallel Correctness Benchmark")
log_print(f"  Date: {TIMESTAMP} | GPUs: {world_size} ({gpu_name}, {gpu_mem:.0f} GiB each)")
log_print(f"  Hungarian matching: {'✓ scipy' if HAS_HUNGARIAN else '⚠ greedy fallback'}")
log_print(f"  Max iters: {MAX_ITERS} | Tol: {TOL}")
log_print(f"{'='*110}")
log_print(f"  {'Config':<26s} {'Single':>8s}  {'SP':>8s}  {'Speedup':>8s}  "
          f"{'LabelAcc':>9s}  {'CtrdMAE':>10s}  {'WCSS-rel':>10s}  {'Iters':>7s}")
log_print(f"  {SEP_LINE}")

for (B, S, D, K), label in CONFIGS:
    # ── Memory guard ──
    mem_est = (B * S * D * 2) / 1024**3  # fp16 tensor GB
    if mem_est > 14:
        log_print(f"  {'SKIP (OOM risk, {:.1f} GiB)':<26s}".format(mem_est))
        continue

    S_local = S // world_size
    if S % world_size != 0:
        log_print(f"  {'SKIP: S not divisible by P':<26s}")
        continue

    # ── Generate data ──
    torch.manual_seed(42)
    if world_size > 1:
        x_full = torch.randn(B, S, D, device=device, dtype=torch.float16)
        x_local = x_full[:, rank * S_local:(rank + 1) * S_local, :].contiguous().clone()
    else:
        x_full = torch.randn(B, S, D, device=device, dtype=torch.float16)
        x_local = x_full

    # ══ Shared initial centroids ══
    if world_size > 1:
        if rank == 0:
            init_indices = torch.randint(0, S_local, (B, K), device=device)
            init_centroids = torch.gather(x_local, dim=1,
                                          index=init_indices[..., None].expand(-1, -1, D))
            global_init_indices = init_indices + rank * S_local
            s_init_centroids = torch.gather(
                x_full, dim=1,
                index=global_init_indices[..., None].expand(-1, -1, D))
        else:
            init_centroids = torch.empty(B, K, D, device=device, dtype=torch.float16)
            s_init_centroids = None
        dist.broadcast(init_centroids, src=0, group=cp_group)
    else:
        init_indices = torch.randint(0, S, (B, K), device=device)
        init_centroids = torch.gather(x_local, dim=1,
                                      index=init_indices[..., None].expand(-1, -1, D))
        s_init_centroids = init_centroids

    torch.cuda.synchronize()

    # ══ Single-GPU K-Means ══
    if world_size > 1:
        if rank == 0:
            s_ms = bench_km(batch_kmeans_Euclid, x_full, K,
                            max_iters=MAX_ITERS, tol=TOL, init_centroids=s_init_centroids)
        else:
            s_ms = 0.0
        t = torch.tensor([s_ms], device=device)
        dist.broadcast(t, src=0)
        s_ms = t[0].item()

        if rank == 0:
            s_labels, s_centroids, s_sizes, s_iters = batch_kmeans_Euclid(
                x_full, K, max_iters=MAX_ITERS, tol=TOL, init_centroids=s_init_centroids)
        else:
            s_centroids = torch.zeros(B, K, D, device=device, dtype=torch.float16)
            s_iters = 0
    else:
        s_ms = bench_km(batch_kmeans_Euclid, x_full, K,
                        max_iters=MAX_ITERS, tol=TOL, init_centroids=s_init_centroids)
        s_labels, s_centroids, s_sizes, s_iters = batch_kmeans_Euclid(
            x_full, K, max_iters=MAX_ITERS, tol=TOL, init_centroids=s_init_centroids)

    torch.cuda.synchronize()

    # ══ Seq-Parallel K-Means ══
    sp_ms = bench_km(batch_kmeans_euclid_sp, x_local, K,
                     cp_group=cp_group, max_iters=MAX_ITERS, tol=TOL,
                     init_centroids=init_centroids)

    sp_labels, sp_centroids, sp_sizes, sp_iters = batch_kmeans_euclid_sp(
        x_local, K, cp_group=cp_group, max_iters=MAX_ITERS, tol=TOL,
        init_centroids=init_centroids)

    torch.cuda.synchronize()

    # ══ Gather SP labels ══
    if world_size > 1:
        sp_labels_gathered = [torch.empty_like(sp_labels) for _ in range(world_size)]
        dist.all_gather(sp_labels_gathered, sp_labels, group=cp_group)
        sp_labels_full = torch.cat(sp_labels_gathered, dim=1)
    else:
        sp_labels_full = sp_labels

    # ══ Correctness (rank 0 only) ══
    if rank == 0:
        perm, label_acc = hungarian_match_labels(s_labels, sp_labels_full, K)

        # Centroid MAE after alignment
        perm_t = torch.stack(perm, dim=0).to(device)
        sp_centroids_aligned = torch.zeros_like(sp_centroids)
        for b in range(B):
            sp_centroids_aligned[b, perm_t[b]] = sp_centroids[b]
        centroid_mae = (sp_centroids_aligned.float() - s_centroids.float()).abs().mean().item()

        # WCSS
        def wcss(x_data, labels_data, centroids_data):
            w = 0.0
            for b in range(x_data.shape[0]):
                c = centroids_data[b]
                l = labels_data[b].long()
                diff = x_data[b].float() - c[l].float()
                w += (diff ** 2).sum().item()
            return w

        wcss_single = wcss(x_full, s_labels, s_centroids)
        wcss_sp = wcss(x_full, sp_labels_full, sp_centroids)
        wcss_rel = abs(wcss_sp - wcss_single) / (abs(wcss_single) + 1e-12)

        speedup = s_ms / sp_ms if s_ms > 0 and sp_ms > 0 else 0.0
        bar = " ⬆" if speedup > 1.05 else (" ⬇" if speedup < 0.95 else "")

        log_print(
            f"  {label:<26s} {s_ms:7.2f}ms {sp_ms:7.2f}ms {speedup:7.2f}x{bar}  "
            f"{label_acc:8.2%}  {centroid_mae:9.3e}  {wcss_rel:9.2e}  "
            f"{s_iters:>3d}/{sp_iters:>3d}"
        )

        # Accumulate JSON
        _json_results.append({
            "B": B, "S": S, "D": D, "K": K, "label": label,
            "S_local": S_local, "P": world_size,
            "single_ms": round(s_ms, 3),
            "sp_ms": round(sp_ms, 3),
            "speedup": round(speedup, 3),
            "label_acc": round(label_acc, 6),
            "centroid_mae": float(centroid_mae),
            "wcss_single": wcss_single,
            "wcss_sp": wcss_sp,
            "wcss_rel": float(wcss_rel),
            "s_iters": int(s_iters),
            "sp_iters": int(sp_iters),
            "hungarian": HAS_HUNGARIAN,
        })

# ── Footer + Save JSON ──
if rank == 0:
    log_print(f"  {SEP_LINE}")
    log_print(f"\n  Summary saved to: {LOG_TXT}")
    # Save structured JSON
    meta = {
        "timestamp": TIMESTAMP,
        "world_size": world_size,
        "gpu_name": gpu_name,
        "gpu_mem_gib": round(gpu_mem, 1),
        "max_iters": MAX_ITERS,
        "tol": TOL,
        "hungarian": HAS_HUNGARIAN,
        "results": _json_results,
    }
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(LOG_JSON, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    log_print(f"  Structured data saved to: {LOG_JSON}")
    log_print(f"\n{'='*110}\n")

dist.destroy_process_group()
