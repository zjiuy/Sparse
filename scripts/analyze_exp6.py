"""Analyze Exp 6: V3 SP / CP / SP+CP Comparison.

Reads wall-time files + V3 timing JSONL and computes:
  - Throughput: wall time, FPS, steps/sec
  - Per-step latency: mean, P50, P95, P99
  - Communication ratio (comm / total)
  - K-Means / Compute / Comm breakdown

Usage:
    python scripts/analyze_exp6.py --dir ./logs/exp6_v3_sp_cp/20260712_XXXXXX
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from datetime import datetime

import numpy as np

# ── Config ──
NUM_FRAMES = 33
NUM_STEPS = 20
NUM_GPUS = 4

# mode_key → (jsonl_filename, wall_filename, display_label)
CONFIGS = {
    "ulysses_balanced": (
        "sp_ulysses_balanced.jsonl", "wall_sp.txt",
        "SP  (ulysses_balanced)",
    ),
    "ring": (
        "cp_ring.jsonl", "wall_cp.txt",
        "CP  (ring p2p_overlap)",
    ),
    "hybrid": (
        "hybrid.jsonl", "wall_hybrid.txt",
        "SP+CP (hybrid uniform U=2 R=2)",
    ),
    "hybrid_balanced": (
        "hybrid_balanced.jsonl", "wall_hybrid_balanced.txt",
        "SP+CP (hybrid balanced U=2 R=2)",
    ),
}


def parse_wall_time(path: str) -> float | None:
    """Read wall-clock seconds from a wall_*.txt file."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        s = f.read().strip()
    try:
        return float(s)
    except ValueError:
        return None


def parse_jsonl(path: str) -> list:
    records = []
    if not os.path.exists(path):
        return records
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def per_step_stats(records: list) -> dict:
    """Sum layer-level records → per-step totals with comm breakdown."""
    steps = defaultdict(lambda: {"total": 0, "compute": 0, "comm": 0, "kmeans": 0, "count": 0})

    for r in records:
        ts = r.get("step", 0)
        mode = r.get("mode", "")
        total = r.get("total_ms", 0)

        if mode == "ulysses_balanced":
            comm = r.get("kmeans_ms", 0) + r.get("a2a_fwd_ms", 0) + r.get("a2a_rev_ms", 0)
            comp = r.get("compute_ms", 0) + r.get("stats_ms", 0)
            kmeans = r.get("kmeans_ms", 0)
        elif mode == "ring":
            comm = r.get("kmeans_ms", 0) + r.get("gather_ms", 0)
            comp = r.get("compute_ms", 0)
            kmeans = r.get("kmeans_ms", 0)
        elif mode == "hybrid":
            comm = r.get("a2a_fwd_ms", 0) + r.get("kmeans_ms", 0) + r.get("a2a_rev_ms", 0)
            comp = r.get("compute_ms", 0)
            kmeans = r.get("kmeans_ms", 0)
        elif mode == "hybrid_balanced":
            comm = (r.get("kmeans_ms", 0) + r.get("stats_ms", 0) +
                    r.get("a2a_fwd_ms", 0) + r.get("a2a_rev_ms", 0))
            comp = r.get("compute_ms", 0)
            kmeans = r.get("kmeans_ms", 0)
        else:
            comm = 0
            comp = total
            kmeans = 0

        steps[ts]["total"] += total
        steps[ts]["compute"] += comp
        steps[ts]["comm"] += comm
        steps[ts]["kmeans"] += kmeans
        steps[ts]["count"] += 1

    return {ts: d for ts, d in steps.items()}


def latency_percentiles(step_stats: dict) -> dict:
    """P50/P95/P99 over step totals (excludes step 0 = warmup)."""
    totals   = [v["total"]   for ts, v in step_stats.items() if ts > 0]
    computes = [v["compute"] for ts, v in step_stats.items() if ts > 0]
    comms    = [v["comm"]    for ts, v in step_stats.items() if ts > 0]
    kmeanses = [v["kmeans"]  for ts, v in step_stats.items() if ts > 0]

    if not totals:
        return {}

    t = np.array(totals)
    c = np.array(computes)
    m = np.array(comms)
    k = np.array(kmeanses)

    return {
        "n_steps": len(totals),
        "mean_total_ms":   float(np.mean(t)),
        "std_total_ms":    float(np.std(t)),
        "p50_total_ms":    float(np.percentile(t, 50)),
        "p95_total_ms":    float(np.percentile(t, 95)),
        "p99_total_ms":    float(np.percentile(t, 99)),
        "mean_compute_ms": float(np.mean(c)),
        "mean_comm_ms":    float(np.mean(m)),
        "mean_kmeans_ms":  float(np.mean(k)),
        "comm_ratio_pct":  float(np.mean(m) / np.mean(t) * 100) if np.mean(t) > 0 else 0,
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze Exp 6: V3 SP / CP / SP+CP")
    parser.add_argument("--dir", required=True, help="Run directory with wall_*.txt and *.jsonl files")
    args = parser.parse_args()

    if not os.path.isdir(args.dir):
        print(f"ERROR: directory not found: {args.dir}")
        sys.exit(1)

    results = {}

    for mode, (jsonl_fn, wall_fn, label) in CONFIGS.items():
        jsonl_path = os.path.join(args.dir, jsonl_fn)
        wall_path  = os.path.join(args.dir, wall_fn)

        wall_s = parse_wall_time(wall_path)
        records = parse_jsonl(jsonl_path)

        if not records:
            print(f"  ⚠ {label}: no timing records ({jsonl_fn})")
            results[mode] = {"label": label, "wall_time_s": wall_s}
            continue

        ps = per_step_stats(records)
        lp = latency_percentiles(ps)

        results[mode] = {
            "label": label,
            "wall_time_s": wall_s,
            "latency": lp,
            "n_records": len(records),
            "n_steps": len(ps),
            "layers_per_step": len(records) // max(len(ps), 1),
        }

    # ══════════════════════════════════════════════════════════════════
    # Print Report
    # ══════════════════════════════════════════════════════════════════
    print()
    print("=" * 88)
    print("  Exp 6: V3 SP / CP / SP+CP")
    print(f"  4 GPUs | 480×832×33 | {NUM_STEPS} steps | 200qc/800kc")
    print("=" * 88)

    # ── Throughput ──
    print()
    print("  ── End-to-End Throughput ──")
    print(f"  {'Mode':<28s} {'Wall(s)':>8s} {'FPS':>8s} {'Step/s':>8s}")
    print("  " + "-" * 56)
    best_fps = 0
    for mode in ["ulysses_balanced", "ring", "hybrid", "hybrid_balanced"]:
        r = results.get(mode)
        if r is None:
            continue
        w = r.get("wall_time_s")
        if w and w > 0:
            fps = NUM_FRAMES / w
            sps = NUM_STEPS / w
            if fps > best_fps:
                best_fps = fps
            print(f"  {r['label']:<28s} {w:7.1f}  {fps:7.3f}  {sps:7.3f}")
        else:
            print(f"  {r['label']:<28s} {'N/A':>8s}  {'N/A':>8s}  {'N/A':>8s}")

    # Speedup vs SP
    sp_wall = results.get("ulysses_balanced", {}).get("wall_time_s")
    if sp_wall and sp_wall > 0:
        print()
        print(f"  ── Speedup vs SP ──")
        print(f"  {'Mode':<28s} {'Wall(s)':>8s} {'Speedup':>9s}")
        print("  " + "-" * 50)
        print(f"  {'SP  (ulysses_balanced)':<28s} {sp_wall:7.1f}  {'1.00x':>9s}")
        for mode in ["ring", "hybrid", "hybrid_balanced"]:
            r = results.get(mode)
            if r is None:
                continue
            w = r.get("wall_time_s")
            if w and w > 0:
                speedup = sp_wall / w
                print(f"  {r['label']:<28s} {w:7.1f}  {speedup:8.2f}x")

    # ── Per-Step Latency ──
    print()
    print("  ── Per-Step Latency (P50 / P95 / P99) ──")
    print(f"  {'Mode':<28s} {'Mean(ms)':>8s} {'P50(ms)':>8s} "
          f"{'P95(ms)':>8s} {'P99(ms)':>8s}  {'Comm%':>6s}")
    print("  " + "-" * 74)
    for mode in ["ulysses_balanced", "ring", "hybrid", "hybrid_balanced"]:
        r = results.get(mode)
        if r is None:
            continue
        lp = r.get("latency", {})
        if lp:
            print(f"  {r['label']:<28s} {lp['mean_total_ms']:7.1f}  {lp['p50_total_ms']:7.1f}  "
                  f"{lp['p95_total_ms']:7.1f}  {lp['p99_total_ms']:7.1f}  {lp['comm_ratio_pct']:5.1f}%")
        else:
            print(f"  {r['label']:<28s} {'N/A':>8s}")

    # ── Breakdown ──
    print()
    print("  ── Per-Step Breakdown (ms) ──")
    print(f"  {'Mode':<28s} {'Total':>8s} {'KMeans':>8s} {'Compute':>8s} {'Comm':>8s}")
    print("  " + "-" * 66)
    for mode in ["ulysses_balanced", "ring", "hybrid", "hybrid_balanced"]:
        r = results.get(mode)
        if r is None:
            continue
        lp = r.get("latency", {})
        if lp:
            print(f"  {r['label']:<28s} {lp['mean_total_ms']:7.1f}  {lp['mean_kmeans_ms']:7.1f}  "
                  f"{lp['mean_compute_ms']:7.1f}  {lp['mean_comm_ms']:7.1f}")

    # ── Data quality ──
    print()
    print("  ── Data Quality ──")
    print(f"  {'Mode':<28s} {'Records':>8s} {'Steps':>6s} {'Layers/step':>13s}")
    print("  " + "-" * 59)
    for mode in ["ulysses_balanced", "ring", "hybrid", "hybrid_balanced"]:
        r = results.get(mode)
        if r is None:
            continue
        if "n_records" in r:
            print(f"  {r['label']:<28s} {r['n_records']:>8} {r['n_steps']:>6} {r['layers_per_step']:>13}")
        else:
            print(f"  {r['label']:<28s} {'N/A':>8s}")

    print()
    print("=" * 88)

    # ── Save JSON ──
    out_json = os.path.join(args.dir, "exp6_results.json")
    serializable = {}
    for mode, r in results.items():
        if r is None:
            serializable[mode] = None
            continue
        lp = r.get("latency", {})
        serializable[mode] = {
            "label": r["label"],
            "wall_time_s": r.get("wall_time_s"),
            "fps": NUM_FRAMES / r["wall_time_s"] if r.get("wall_time_s") else None,
            "steps_per_sec": NUM_STEPS / r["wall_time_s"] if r.get("wall_time_s") else None,
            "n_records": r.get("n_records"),
            "n_steps": r.get("n_steps"),
            "layers_per_step": r.get("layers_per_step"),
            "latency": {k: v for k, v in lp.items()} if lp else None,
        }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "run_dir": args.dir,
            "config": {
                "num_frames": NUM_FRAMES, "num_steps": NUM_STEPS,
                "num_gpus": NUM_GPUS, "height": 480, "width": 832,
            },
            "results": serializable,
        }, f, indent=2, ensure_ascii=False)
    print(f"  JSON → {out_json}")
    print()


if __name__ == "__main__":
    main()
