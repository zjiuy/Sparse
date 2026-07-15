"""Benchmark dense vs sparse ring attention — end-to-end comparison.

Compares 5 methods:
  1. dense p2p_seq      — ring P2P, full K/V, serial
  2. dense all_gather   — all_gather full K/V, single FlashInfer
  3. dense p2p_overlap  — ring P2P, full K/V, CUDA-stream overlap
  4. sparse p2p         — ring P2P, union-filtered K/V, serial
  5. sparse all_gather  — all_gather union-filtered K/V, single FlashInfer

Run:
    torchrun --nproc_per_node=4 scripts/bench_sparse_vs_dense.py 2>/dev/null
"""

import json
import os
import time
from datetime import datetime

import torch
import torch.distributed as dist

from svg.models.wan.sparse_ulysses_v3 import (
    ring_all_gather_attention,
    ring_p2p_sequential_attention,
    ring_p2p_overlap_attention,
    ring_p2p_sparse_attention,
    ring_all_gather_sparse_attention,
    ring_p2p_overlap_sparse_attention,
)

from svg.kmeans_utils import (
    batch_kmeans_euclid_sp,
    identify_dynamic_map,
)

NUM_Q_CENTROIDS = 50
NUM_K_CENTROIDS = 200
TOP_P = 0.9
WARMUP = 2
ITERS = 5

LOG_DIR = os.environ.get("BENCH_LOG_DIR", "./logs/bench")
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")


def bench_fn(fn, warmup, iters, *args, **kwargs):
    for _ in range(warmup):
        fn(*args, **kwargs)
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn(*args, **kwargs)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return sum(times) / len(times), min(times), max(times)


def run_kmeans(q, k, n_qc, n_kc, cp_group):
    B, H, S_local, D = q.shape
    qlabels, qcentroids, qc_sizes, _ = batch_kmeans_euclid_sp(
        q.reshape(B * H, S_local, D), n_clusters=n_qc, max_iters=3, cp_group=cp_group,
    )
    klabels, kcentroids, kc_sizes, _ = batch_kmeans_euclid_sp(
        k.reshape(B * H, S_local, D), n_clusters=n_kc, max_iters=3, cp_group=cp_group,
    )
    qc_v = qc_sizes.view(B, H, n_qc)
    kc_v = kc_sizes.view(B, H, n_kc)
    qcent_v = qcentroids.view(B, H, n_qc, D)
    kcent_v = kcentroids.view(B, H, n_kc, D)
    dynamic_map = identify_dynamic_map(qcent_v, kcent_v, qc_v, kc_v, TOP_P, min_kc_ratio=0.0)
    density = (dynamic_map.float().sum(dim=(2, 3)) / (n_qc * n_kc)).mean().item()
    return qlabels, klabels, qc_v, kc_v, dynamic_map, density


def run_dense_p2p_seq(q, k, v, cp):
    return ring_p2p_sequential_attention(q, k, v, cp)


def run_dense_ag(q, k, v, cp):
    return ring_all_gather_attention(q, k, v, cp)


def run_dense_overlap(q, k, v, cp):
    return ring_p2p_overlap_attention(q, k, v, cp)


def run_sparse_p2p(q, k, v, ql, kl, dmap, cp):
    return ring_p2p_sparse_attention(q, k, v, ql, kl, dmap, cp)


def run_sparse_ag(q, k, v, ql, kl, dmap, cp):
    return ring_all_gather_sparse_attention(q, k, v, ql, kl, dmap, cp)


def main():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = rank % torch.cuda.device_count()
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    gpu_name = torch.cuda.get_device_name(local_rank)
    gpu_mem = torch.cuda.get_device_properties(local_rank).total_memory / 1024**3

    LOG_BASE = os.path.join(LOG_DIR, f"sparse_vs_dense_P{world_size}_{TIMESTAMP}")
    LOG_TXT = LOG_BASE + ".txt"
    LOG_JSON = LOG_BASE + ".json"

    def log_print(msg=""):
        print(msg)
        if rank == 0:
            os.makedirs(LOG_DIR, exist_ok=True)
            with open(LOG_TXT, "a", encoding="utf-8") as f:
                f.write(msg + "\n")

    if rank == 0:
        log_print(f"\n{'='*120}")
        log_print(f"  Dense vs Sparse Ring Attention — End-to-End Comparison")
        log_print(f"  P={world_size}  |  GPU: {gpu_name} ({gpu_mem:.0f} GiB)")
        log_print(f"  top_p={TOP_P}  |  qc={NUM_Q_CENTROIDS}  kc={NUM_K_CENTROIDS}")
        log_print(f"  warmup={WARMUP}  iters={ITERS}")
        log_print(f"{'='*120}")

    CONFIGS = [
        ((1, 32,  2048, 128),   "2K seq,  32 heads"),
        ((1, 32,  4096, 128),   "4K seq,  32 heads"),
        ((1, 32,  8192, 128),   "8K seq,  32 heads"),
        ((1, 32, 16384, 128),  "16K seq,  32 heads"),
        ((1, 32, 32768, 128),  "32K seq,  32 heads"),
        ((1, 16,  2048, 128),   "2K seq,  16 heads"),
        ((1, 16,  4096, 128),   "4K seq,  16 heads"),
        ((1, 16,  8192, 128),   "8K seq,  16 heads"),
        ((1, 16, 16384, 128),  "16K seq,  16 heads"),
        ((1, 16, 32768, 128),  "32K seq,  16 heads"),
    ]

    METHODS = [
        # (name, fn, is_sparse, is_overlap)
        ("dense_p2p_seq",    run_dense_p2p_seq,    False, False),
        ("dense_all_gather", run_dense_ag,         False, False),
    ]

    json_results = []

    for (B, H, S, D), label in CONFIGS:
        S_local = S // world_size
        if S % world_size != 0:
            if rank == 0:
                log_print(f"  ⏭ {label}  SKIP (S={S} not divisible by P={world_size})")
            continue

        # Memory guard for all_gather (K+V full gather)
        mem_ag = B * H * S * D * 3 * 2 / 1024**3  # fp16, GiB
        can_ag = mem_ag < 0.85 * gpu_mem

        torch.manual_seed(42)
        q_full = torch.randn(B, H, S, D, device=device, dtype=torch.bfloat16)
        k_full = torch.randn(B, H, S, D, device=device, dtype=torch.bfloat16)
        v_full = torch.randn(B, H, S, D, device=device, dtype=torch.bfloat16)

        q = q_full[:, :, rank * S_local:(rank + 1) * S_local, :].contiguous()
        k = k_full[:, :, rank * S_local:(rank + 1) * S_local, :].contiguous()
        v = v_full[:, :, rank * S_local:(rank + 1) * S_local, :].contiguous()

        # ── K-Means (shared) ──
        kms_avg, _, _ = bench_fn(run_kmeans, WARMUP, ITERS, q, k, NUM_Q_CENTROIDS, NUM_K_CENTROIDS, dist.group.WORLD)
        qlabels, klabels, qc_v, kc_v, dynamic_map, density = run_kmeans(
            q, k, NUM_Q_CENTROIDS, NUM_K_CENTROIDS, dist.group.WORLD,
        )

        cp = dist.group.WORLD
        mem_local = k.numel() * k.element_size() / 1024**2

        if rank == 0:
            log_print(f"\n  ── {label} ──  density={density:.1%}  local_KV={mem_local:.0f}MiB  S_local={S_local}")
            log_print(f"      K-Means: {kms_avg:.1f}ms")
            hdr = f"      {'Method':<22s} {'avg':>8s}  {'min':>8s}  {'max':>8s}  {'vs p2p_seq':>11s}  {'notes'}"
            log_print(hdr)

        results = []
        baseline = None

        # ── 1) dense p2p_seq ──
        avg, mn, mx = bench_fn(run_dense_p2p_seq, WARMUP, ITERS, q, k, v, cp)
        baseline = avg
        results.append(("dense_p2p_seq", avg, mn, mx))
        if rank == 0:
            bw = B * H * S_local * D * 2 * (world_size - 1) / (avg / 1000) / 1e9
            log_print(f"      {'dense_p2p_seq':<22s} {avg:7.2f}ms {mn:7.2f}ms {mx:7.2f}ms  {'1.00x':>11s}  {bw:.1f} GB/s")

        # ── 2) dense all_gather ──
        if can_ag:
            avg, mn, mx = bench_fn(run_dense_ag, WARMUP, ITERS, q, k, v, cp)
            speedup = baseline / avg if baseline else 1
            results.append(("dense_all_gather", avg, mn, mx))
            if rank == 0:
                tag = f"{speedup:.2f}x ⬆" if speedup > 1.05 else (f"{speedup:.2f}x ⬇" if speedup < 0.95 else f"{speedup:.2f}x —")
                log_print(f"      {'dense_all_gather':<22s} {avg:7.2f}ms {mn:7.2f}ms {mx:7.2f}ms  {tag:>11s}  all_gather K+V")
        else:
            if rank == 0:
                log_print(f"      {'dense_all_gather':<22s} {'SKIP':>8s}  OOM ({mem_ag:.1f}/{gpu_mem:.0f} GiB)")

        # ── 3) dense p2p_overlap ──
        try:
            avg, mn, mx = bench_fn(run_dense_overlap, WARMUP, ITERS, q, k, v, cp)
            speedup = baseline / avg if baseline else 1
            results.append(("dense_p2p_overlap", avg, mn, mx))
            if rank == 0:
                tag = f"{speedup:.2f}x ⬆" if speedup > 1.05 else (f"{speedup:.2f}x ⬇" if speedup < 0.95 else f"{speedup:.2f}x —")
                log_print(f"      {'dense_p2p_overlap':<22s} {avg:7.2f}ms {mn:7.2f}ms {mx:7.2f}ms  {tag:>11s}  2-stream overlap")
        except Exception as e:
            if rank == 0:
                log_print(f"      {'dense_p2p_overlap':<22s} {'ERR':>8s}  {e}")

        # ── 4) sparse p2p ──
        try:
            avg, mn, mx = bench_fn(run_sparse_p2p, WARMUP, ITERS, q, k, v, qlabels, klabels, dynamic_map, cp)
            speedup = baseline / avg if baseline else 1
            results.append(("sparse_p2p", avg, mn, mx))
            if rank == 0:
                tag = f"{speedup:.2f}x ⬆" if speedup > 1.05 else (f"{speedup:.2f}x ⬇" if speedup < 0.95 else f"{speedup:.2f}x —")
                log_print(f"      {'sparse_p2p':<22s} {avg:7.2f}ms {mn:7.2f}ms {mx:7.2f}ms  {tag:>11s}  union-filter, dens={density:.1%}")
        except Exception as e:
            if rank == 0:
                log_print(f"      {'sparse_p2p':<22s} {'ERR':>8s}  {e}")

        # ── 5) sparse all_gather ──
        if can_ag:
            try:
                avg, mn, mx = bench_fn(run_sparse_ag, WARMUP, ITERS, q, k, v, qlabels, klabels, dynamic_map, cp)
                speedup = baseline / avg if baseline else 1
                results.append(("sparse_all_gather", avg, mn, mx))
                if rank == 0:
                    tag = f"{speedup:.2f}x ⬆" if speedup > 1.05 else (f"{speedup:.2f}x ⬇" if speedup < 0.95 else f"{speedup:.2f}x —")
                    log_print(f"      {'sparse_all_gather':<22s} {avg:7.2f}ms {mn:7.2f}ms {mx:7.2f}ms  {tag:>11s}  sparse AG, dens={density:.1%}")
            except Exception as e:
                if rank == 0:
                    log_print(f"      {'sparse_all_gather':<22s} {'ERR':>8s}  {e}")

        # ── 6) sparse p2p_overlap ──
        try:
            avg, mn, mx = bench_fn(
                lambda q_, k_, v_, ql_, kl_, dm_, cp_: ring_p2p_overlap_sparse_attention(q_, k_, v_, ql_, kl_, dm_, cp_),
                WARMUP, ITERS, q, k, v, qlabels, klabels, dynamic_map, cp,
            )
            speedup = baseline / avg if baseline else 1
            results.append(("sparse_p2p_overlap", avg, mn, mx))
            if rank == 0:
                tag = f"{speedup:.2f}x ⬆" if speedup > 1.05 else (f"{speedup:.2f}x ⬇" if speedup < 0.95 else f"{speedup:.2f}x —")
                log_print(f"      {'sparse_p2p_overlap':<22s} {avg:7.2f}ms {mn:7.2f}ms {mx:7.2f}ms  {tag:>11s}  sparse overlap, dens={density:.1%}")
        except Exception as e:
            if rank == 0:
                log_print(f"      {'sparse_p2p_overlap':<22s} {'ERR':>8s}  {e}")

        # ── Save JSON ──
        for name, avg, mn, mx in results:
            json_results.append({
                "P": world_size, "label": label, "B": B, "H": H, "S": S, "D": D,
                "S_local": S_local, "density": round(density, 4),
                "method": name,
                "avg_ms": round(avg, 3), "min_ms": round(mn, 3), "max_ms": round(mx, 3),
                "kmeans_ms": round(kms_avg, 1),
                "speedup_vs_p2p_seq": round(baseline / avg, 3) if avg > 0 and baseline else 1,
            })

    # ── Summary table (rank 0) ──
    if rank == 0 and json_results:
        log_print(f"\n  {'='*120}")
        log_print(f"  Summary: speedup vs dense_p2p_seq")
        log_print(f"  {'Config':<18s} {'dense_all_gather':>16s} {'dense_overlap':>16s} {'sparse_p2p':>16s} {'sparse_ag':>16s}")
        by_label = {}
        for r in json_results:
            by_label.setdefault(r["label"], {})[r["method"]] = r["speedup_vs_p2p_seq"]
        for label in by_label:
            d = by_label[label]
            ag = f"{d.get('dense_all_gather', 0):.2f}x" if 'dense_all_gather' in d else "    —"
            ov = f"{d.get('dense_p2p_overlap', 0):.2f}x" if 'dense_p2p_overlap' in d else "    —"
            sp = f"{d.get('sparse_p2p', 0):.2f}x" if 'sparse_p2p' in d else "    —"
            sa = f"{d.get('sparse_all_gather', 0):.2f}x" if 'sparse_all_gather' in d else "    —"
            log_print(f"  {label:<18s} {ag:>16s} {ov:>16s} {sp:>16s} {sa:>16s}")

    if rank == 0:
        os.makedirs(LOG_DIR, exist_ok=True)
        with open(LOG_JSON, "w") as f:
            json.dump({"timestamp": TIMESTAMP, "world_size": world_size,
                        "top_p": TOP_P, "results": json_results}, f, indent=2)
        log_print(f"\n  JSON: {LOG_JSON}\n{'='*120}\n")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
