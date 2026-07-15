"""Benchmark 5 ring attention methods (dense + sparse) at scale.

Run:
    torchrun --nproc_per_node=2 scripts/bench_ring_all5.py
    torchrun --nproc_per_node=4 scripts/bench_ring_all5.py
"""

import json, os, time
from datetime import datetime

import torch
import torch.distributed as dist

from svg.models.wan.sparse_ulysses_v3 import (
    ring_all_gather_attention,
    ring_p2p_sequential_attention,
    ring_p2p_overlap_attention,
    ring_p2p_sparse_attention,
    ring_p2p_overlap_sparse_attention,
    ring_all_gather_sparse_attention,
)

METHODS = {
    "p2p_seq":              (ring_p2p_sequential_attention,       False),
    "p2p_overlap":          (ring_p2p_overlap_attention,          False),
    "all_gather":           (ring_all_gather_attention,           False),
    "p2p_sparse":           (ring_p2p_sparse_attention,           True),
    "p2p_overlap_sparse":   (ring_p2p_overlap_sparse_attention,   True),
    "all_gather_sparse":    (ring_all_gather_sparse_attention,    True),
}

LOG_DIR = os.environ.get("BENCH_LOG_DIR", "./logs/bench")
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")


def make_fake_sparse_meta(q, k, num_qc=50, num_kc=200):
    """Generate synthetic K-Means labels + dynamic_map for sparse ring methods."""
    B, H, S_local, D = q.shape
    device = q.device

    # Simple random cluster assignments
    qlabels = torch.randint(0, num_qc, (B * H, S_local), device=device, dtype=torch.int64)
    klabels = torch.randint(0, num_kc, (B * H, S_local), device=device, dtype=torch.int64)

    # Sparse dynamic_map: ~30% of Q×K blocks active
    dynamic_map = torch.rand(B, H, num_qc, num_kc, device=device) < 0.3

    return qlabels, klabels, dynamic_map


def bench_one(method_name, fn, q, k, v, cp_group, scale,
              is_sparse, qlabels, klabels, dynamic_map,
              warmup=3, iters=5):
    """Return (avg_ms, min_ms, max_ms)."""
    for _ in range(warmup):
        if is_sparse:
            _ = fn(q, k, v, qlabels, klabels, dynamic_map, cp_group, scale)
        else:
            _ = fn(q, k, v, cp_group, scale)
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        if is_sparse:
            _ = fn(q, k, v, qlabels, klabels, dynamic_map, cp_group, scale)
        else:
            _ = fn(q, k, v, cp_group, scale)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)

    avg = sum(times) / len(times)
    return avg, min(times), max(times)


def main():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = rank % torch.cuda.device_count()
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    P = world_size
    gpu_name = torch.cuda.get_device_name(local_rank)
    gpu_mem = torch.cuda.get_device_properties(local_rank).total_memory / 1024**3

    LOG_BASE = os.path.join(LOG_DIR, f"ring_all5_P{P}_{TIMESTAMP}")
    LOG_TXT = LOG_BASE + ".txt"
    LOG_JSON = LOG_BASE + ".json"

    def log_print(msg=""):
        print(msg)
        if rank == 0:
            os.makedirs(LOG_DIR, exist_ok=True)
            with open(LOG_TXT, "a", encoding="utf-8") as f:
                f.write(msg + "\n")

    if rank == 0:
        log_print(f"\n{'='*100}")
        log_print(f"  Ring Attention — 5-Method Benchmark (dense + sparse)")
        log_print(f"  Date: {TIMESTAMP} | GPUs: {P} ({gpu_name}, {gpu_mem:.0f} GiB)")
        log_print(f"{'='*100}")

    # Configs: (B, H, S, D), label
    CONFIGS = [
        ((1, 32, 2048, 128),   "2K seq, 32 heads"),
        ((1, 32, 4096, 128),   "4K seq, 32 heads"),
        ((1, 32, 8192, 128),   "8K seq, 32 heads"),
        ((1, 32, 16384, 128),  "16K seq, 32 heads"),
    ]

    scale = 128 ** -0.5
    SEP = "─" * 100

    json_results = []
    ITERS_LARGE = 3
    ITERS_SMALL = 5

    for (B, H, S, D), label in CONFIGS:
        S_local = S // P
        if S % P != 0:
            if rank == 0:
                log_print(f"  ⏭ {label:<28s} SKIP (S={S} not divisible by P={P})")
            continue

        # Create data
        torch.manual_seed(42)
        q_full = torch.randn(B, H, S, D, device=device, dtype=torch.float16)
        k_full = torch.randn(B, H, S, D, device=device, dtype=torch.float16)
        v_full = torch.randn(B, H, S, D, device=device, dtype=torch.float16)

        # Scatter to seq-parallel shards
        q = q_full[:, :, rank * S_local:(rank + 1) * S_local, :].contiguous()
        k = k_full[:, :, rank * S_local:(rank + 1) * S_local, :].contiguous()
        v = v_full[:, :, rank * S_local:(rank + 1) * S_local, :].contiguous()

        # Pre-compute sparse metadata once (shared by all sparse methods)
        qlabels, klabels, dynamic_map = make_fake_sparse_meta(q, k)

        n_iters = ITERS_LARGE if S >= 32768 else ITERS_SMALL
        mem_kv = k.numel() * k.element_size() / 1024**2

        if rank == 0:
            log_print(f"\n  ── {label} ──")
            log_print(f"      local K/V per GPU: {mem_kv:.1f} MiB | S_full={S}, S_local={S_local}")
            log_print(f"      {'Method':<22s} {'avg ms':>9s} {'min ms':>9s} {'max ms':>9s} {'vs p2p_seq':>10s} {'notes'}")

        results = []
        for method_name in ["p2p_seq", "p2p_overlap", "all_gather",
                            "p2p_sparse", "p2p_overlap_sparse", "all_gather_sparse"]:
            fn, is_sparse = METHODS[method_name]

            if method_name == "all_gather":
                mem_ag = k_full.numel() * k_full.element_size() * 2 / 1024**3
                notes = f"K+V gather {mem_ag:.2f} GiB"
            elif method_name == "all_gather_sparse":
                notes = "sparse union all_gather"
            elif "overlap" in method_name:
                notes = "dual-stream overlap"
            elif "sparse" in method_name:
                notes = "P2P sparse K/V ring"
            else:
                notes = "baseline"

            try:
                avg, best, worst = bench_one(
                    method_name, fn, q, k, v, dist.group.WORLD, scale,
                    is_sparse, qlabels, klabels, dynamic_map,
                    warmup=2, iters=n_iters,
                )
                results.append((method_name, avg, best, worst, notes))
            except torch.cuda.OutOfMemoryError:
                if rank == 0:
                    log_print(f"      {method_name:<22s} {'OOM':>9s}")
                results.append((method_name, float('inf'), float('inf'), float('inf'), "OOM"))

        if rank == 0:
            baseline = results[0][1] if results and results[0][1] != float('inf') else 1
            for name, avg, best, worst, notes in results:
                if avg == float('inf'):
                    log_print(f"      {name:<22s} {'OOM':>9s}  {'—':>9s}  {'—':>9s}  {'—':>10s}   {notes}")
                else:
                    speedup = baseline / avg
                    bar = f"{speedup:.2f}x ⬆" if speedup > 1.05 else (f"{speedup:.2f}x ⬇" if speedup < 0.95 else f"{speedup:.2f}x  ")
                    log_print(
                        f"      {name:<22s} {avg:8.2f}ms  {best:8.2f}ms  {worst:8.2f}ms  {bar:>10s}   {notes}"
                    )
                    json_results.append({
                        "P": P, "label": label,
                        "B": B, "H": H, "S": S, "D": D, "S_local": S_local,
                        "method": name,
                        "avg_ms": round(avg, 3), "min_ms": round(best, 3), "max_ms": round(worst, 3),
                        "speedup_vs_p2p_seq": round(speedup, 3),
                        "notes": notes,
                    })

    # ═══════════════════════════════════════════════════════════════════
    # Save
    # ═══════════════════════════════════════════════════════════════════
    if rank == 0:
        log_print(f"\n  {SEP}")
        log_print(f"\n  Report: {LOG_TXT}")
        with open(LOG_JSON, "w", encoding="utf-8") as f:
            json.dump({
                "timestamp": TIMESTAMP, "world_size": P,
                "gpu_name": gpu_name, "gpu_mem_gib": round(gpu_mem, 1),
                "results": json_results,
            }, f, indent=2, ensure_ascii=False)
        log_print(f"  JSON:   {LOG_JSON}")
        log_print(f"\n{'='*100}\n")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
