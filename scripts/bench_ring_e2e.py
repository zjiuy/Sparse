"""Analyze ring e2e inference timing from V3 timing logs.

Usage:
    python scripts/bench_ring_e2e.py \
        --logs ./logs/bench_exp4_p2p_seq.jsonl \
               ./logs/bench_exp4_p2p_overlap.jsonl \
               ./logs/bench_exp4_all_gather.jsonl \
        --names p2p_seq p2p_overlap all_gather
"""

import argparse
import json
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np


def parse_logs(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                records.append(rec)
            except json.JSONDecodeError:
                continue
    return records


def compute_step_stats(records):
    """Aggregate per-step timing (sum of all layers in one step)."""
    steps = defaultdict(lambda: {"kmeans": [], "compute": [], "gather": [], "total": []})
    for r in records:
        ts = r.get("step", r.get("ts", 0))
        steps[ts]["kmeans"].append(r.get("kmeans_ms", 0))
        steps[ts]["compute"].append(r.get("compute_ms", 0))
        steps[ts]["gather"].append(r.get("gather_ms", 0))
        steps[ts]["total"].append(r.get("total_ms", 0))

    result = {}
    for ts, d in steps.items():
        result[ts] = {k: np.sum(v) for k, v in d.items()}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", nargs="+", required=True)
    parser.add_argument("--names", nargs="+", default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    if args.names is None:
        args.names = [Path(p).stem.replace("bench_exp4_", "").replace("ring_e2e_", "")
                      for p in args.logs]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.out:
        out_dir = args.out
    else:
        out_dir = os.path.join("logs", "bench", f"ring_e2e_{timestamp}")
    os.makedirs(out_dir, exist_ok=True)
    out_txt = os.path.join(out_dir, "report.txt")
    out_json = os.path.join(out_dir, "report.json")

    lines = []
    def emit(s=""):
        print(s)
        lines.append(s)

    emit(f"\n{'='*90}")
    emit(f"  Ring Attention — End-to-End Inference Comparison (4 GPU)")
    emit(f"  Date: {timestamp}")
    emit(f"{'='*90}")

    all_results = {}
    for name, path in zip(args.names, args.logs):
        records = parse_logs(path)
        if not records:
            emit(f"\n  {name}: ⚠ no records in {path}")
            continue

        step_stats = compute_step_stats(records)

        # Average across steps (skip step 0 = warmup)
        sparse_totals = [d["total"] for ts, d in step_stats.items() if ts > 0]
        sparse_kmeans = [d["kmeans"] for ts, d in step_stats.items() if ts > 0]
        sparse_compute = [d["compute"] for ts, d in step_stats.items() if ts > 0]
        sparse_gather = [d["gather"] for ts, d in step_stats.items() if ts > 0]

        avg_total = np.mean(sparse_totals) if sparse_totals else 0
        avg_kmeans = np.mean(sparse_kmeans) if sparse_kmeans else 0
        avg_compute = np.mean(sparse_compute) if sparse_compute else 0
        avg_gather = np.mean(sparse_gather) if sparse_gather else 0

        all_results[name] = {
            "avg_step_ms": float(avg_total),
            "avg_kmeans_ms": float(avg_kmeans),
            "avg_compute_ms": float(avg_compute),
            "avg_gather_ms": float(avg_gather),
            "n_steps": len(sparse_totals),
            "n_records": len(records),
            "log_file": path,
        }

        emit(f"\n  ── {name} ──")
        emit(f"    Records: {len(records):5d}  |  Sparse steps: {len(sparse_totals):2d}")
        emit(f"    Per-step (ms):  kmeans={avg_kmeans:7.2f}  compute={avg_compute:8.2f}  "
             f"gather={avg_gather:7.2f}  total={avg_total:8.2f}")

    # Comparison
    if len(all_results) >= 2:
        baseline = list(all_results.values())[0]
        emit(f"\n  {'─'*80}")
        emit(f"  {'Method':<20s} {'Step(ms)':>9s} {'KMeans':>8s} {'Compute':>9s} "
             f"{'Gather':>8s} {'Rel speed':>10s}")
        emit(f"  {'─'*80}")
        for name, res in all_results.items():
            rel = baseline["avg_step_ms"] / res["avg_step_ms"] if res["avg_step_ms"] > 0 else 0
            bar = " ⬆" if rel > 1.03 else (" ⬇" if rel < 0.97 else "")
            emit(f"  {name:<20s} {res['avg_step_ms']:8.2f}  {res['avg_kmeans_ms']:7.2f}  "
                 f"{res['avg_compute_ms']:8.2f}  {res['avg_gather_ms']:7.2f}  "
                 f"{rel:9.2f}x{bar}")
        emit(f"  {'─'*80}\n")

    # Save
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"timestamp": timestamp, "results": all_results}, f, indent=2, ensure_ascii=False)
    emit(f"  Report: {out_txt}")
    emit(f"  JSON:   {out_json}\n")


if __name__ == "__main__":
    main()
