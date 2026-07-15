"""Benchmark three ring attention communication methods at scale.

Run:
    torchrun --nproc_per_node=2 scripts/bench_ring_methods.py
    torchrun --nproc_per_node=4 scripts/bench_ring_methods.py
    torchrun --nproc_per_node=8 scripts/bench_ring_methods.py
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
)

METHODS = {
    "p2p_seq":    ring_p2p_sequential_attention,
    "p2p_overlap": ring_p2p_overlap_attention,
    "all_gather": ring_all_gather_attention,
}

# ═══════════════════════════════════════════════════════════
# Logging
# ═══════════════════════════════════════════════════════════

LOG_DIR = os.environ.get("BENCH_LOG_DIR", "./logs/bench")
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")


def bench_one(method_name, fn, q, k, v, cp_group, scale, warmup=3, iters=5):
    """Return (avg_ms, min_ms, max_ms) over `iters` runs."""
    for _ in range(warmup):
        _ = fn(q, k, v, cp_group, scale)
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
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

    gpu_name = torch.cuda.get_device_name(local_rank)
    gpu_mem = torch.cuda.get_device_properties(local_rank).total_memory / 1024**3

    LOG_BASE = os.path.join(LOG_DIR, f"ring_methods_P{world_size}_{TIMESTAMP}")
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
        log_print(f"  Ring Attention — 3-Method Benchmark")
        log_print(f"  Date: {TIMESTAMP} | GPUs: {world_size} ({gpu_name}, {gpu_mem:.0f} GiB)")
        log_print(f"{'='*100}")

    # ══ Configs — scaled up ══
    # (B, H, S, D), label
    CONFIGS = [
        ((1, 32, 2048, 128),   "2K seq, 32 heads"),
        ((1, 32, 4096, 128),   "4K seq, 32 heads"),
        ((1, 32, 8192, 128),   "8K seq, 32 heads"),
        ((1, 32, 16384, 128),  "16K seq, 32 heads"),
        ((1, 32, 32768, 128),  "32K seq, 32 heads"),
        ((1, 32, 65536, 128),  "65K seq, 32 heads"),
        ((1, 16, 131072, 128), "131K seq, 16 heads"),
        ((1, 16, 262144, 128), "262K seq, 16 heads"),
    ]

    scale = 128 ** -0.5  # 1/sqrt(D)
    SEP = "─" * 100

    json_results = []
    # Use fewer iters for large configs
    ITERS_LARGE = 3   # S >= 32768
    ITERS_SMALL = 5

    for (B, H, S, D), label in CONFIGS:
        S_local = S // world_size
        if S % world_size != 0:
            if rank == 0:
                log_print(f"  ⏭ {label:<28s} SKIP (S={S} not divisible by P={world_size})")
            continue

        # Memory guard
        mem_per_tensor = B * H * S * D * 2 / 1024**3  # fp16, GiB
        mem_all_gather = mem_per_tensor * 3  # Q + gathered_K + gathered_V ≈ 3×
        if mem_all_gather > 0.85 * gpu_mem:
            if rank == 0:
                log_print(f"  ⏭ {label:<28s} SKIP (all_gather OOM risk, need {mem_all_gather:.1f}/{gpu_mem:.0f} GiB)")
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

        n_iters = ITERS_LARGE if S >= 32768 else ITERS_SMALL

        if rank == 0:
            mem_kv = k.numel() * k.element_size() / 1024**2
            log_print(f"\n  ── {label} ──")
            log_print(f"      local K/V per GPU: {mem_kv:.1f} MiB | S_full={S}, S_local={S_local}, iters={n_iters}")
            log_print(f"      {'Method':<14s} {'avg ms':>9s}  {'min ms':>9s}  {'max ms':>9s}  {'vs p2p_seq':>10s}  {'notes'}")

        results = []
        for method_name in ["p2p_seq", "p2p_overlap", "all_gather"]:
            fn = METHODS[method_name]

            if method_name == "all_gather":
                mem_ag = k_full.numel() * k_full.element_size() * 2 / 1024**3  # K+V in GiB
                notes = f"K+V gather: {mem_ag:.2f} GiB"
            elif method_name == "p2p_overlap":
                notes = "dual-buffer, 2 streams"
            else:
                notes = "single-buffer"

            try:
                avg, best, worst = bench_one(method_name, fn, q, k, v,
                                             dist.group.WORLD, scale,
                                             warmup=2, iters=n_iters)
                results.append((method_name, avg, best, worst, notes))
            except torch.cuda.OutOfMemoryError:
                if rank == 0:
                    log_print(f"      {method_name:<14s} {'OOM':>9s}")
                results.append((method_name, float('inf'), float('inf'), float('inf'), "OOM"))

        if rank == 0:
            baseline = results[0][1] if results else 1  # p2p_seq avg
            for name, avg, best, worst, notes in results:
                if avg == float('inf'):
                    log_print(f"      {name:<14s} {'OOM':>9s}  {'—':>9s}  {'—':>9s}  {'—':>10s}   {notes}")
                else:
                    speedup = baseline / avg
                    bar = f"{speedup:.2f}x"
                    if speedup > 1.05:
                        bar += " ⬆"
                    elif speedup < 0.95:
                        bar += " ⬇"
                    log_print(
                        f"      {name:<14s} {avg:8.2f}ms  {best:8.2f}ms  {worst:8.2f}ms  {bar:>10s}   {notes}"
                    )
                    json_results.append({
                        "P": world_size, "label": label,
                        "B": B, "H": H, "S": S, "D": D, "S_local": S_local,
                        "method": name,
                        "avg_ms": round(avg, 3),
                        "min_ms": round(best, 3),
                        "max_ms": round(worst, 3),
                        "speedup_vs_p2p_seq": round(speedup, 3),
                        "notes": notes,
                    })

    # Save
    if rank == 0:
        log_print(f"\n  {SEP}")
        log_print(f"\n  Report saved: {LOG_TXT}")
        os.makedirs(LOG_DIR, exist_ok=True)
        with open(LOG_JSON, "w", encoding="utf-8") as f:
            json.dump({
                "timestamp": TIMESTAMP, "world_size": world_size,
                "gpu_name": gpu_name, "gpu_mem_gib": round(gpu_mem, 1),
                "results": json_results,
            }, f, indent=2, ensure_ascii=False)
        log_print(f"  JSON saved:   {LOG_JSON}")
        log_print(f"\n{'='*100}\n")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
