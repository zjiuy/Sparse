"""Benchmark: Ulysses Standard vs Balanced with different allocation metrics.

Runs full inference with each variant and extracts per-layer compute-time
breakdown + imbalance ratio from the step logs.

Run (2 GPUs):
    torchrun --nproc_per_node=2 wan_t2v_inference.py \
        --sparse_ulysses_v3 --su_v3_mode ulysses_standard \
        --su_v3_attn_mode block_sparse \
        --model_id "/root/autodl-tmp/Wan2.1-T2V-1.3B-Diffusers" \
        --prompt "A cat walks on the grass, realistic" \
        --height 480 --width 832 --num_frames 33 \
        --num_inference_steps 20 --seed 0 --pattern "EAR" \
        --num_q_centroids 200 --num_k_centroids 800 \
        --top_p_kmeans 0.9 --min_kc_ratio 0.10 \
        --kmeans_iter_init 10 --kmeans_iter_step 2 \
        --first_times_fp 0.2 --first_layers_fp 0.03 \
        --zero_step_kmeans_init \
        --output_file /tmp/out_std.mp4 \
        --logging_file ./logs/bench_std.jsonl

    torchrun --nproc_per_node=2 wan_t2v_inference.py \
        ... --su_v3_mode ulysses_balanced --su_v3_alloc_metric active_blocks \
        --logging_file ./logs/bench_bal_mma.jsonl

    torchrun --nproc_per_node=2 wan_t2v_inference.py \
        ... --su_v3_mode ulysses_balanced --su_v3_alloc_metric sparsity \
        --logging_file ./logs/bench_bal_sp.jsonl

Then analyze with:
    python scripts/bench_ulysses_balance.py --logs ./logs/bench_std.jsonl ./logs/bench_bal_mma.jsonl ./logs/bench_bal_sp.jsonl
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

# Parse V3 timing log lines (JSONL format)
# Each line: {"mode": "ulysses_balanced", "rank": 0, "ts": 42, "layer": 5,
#             "kmeans_ms": 0.5, "stats_ms": 1.2, "a2a_fwd_ms": 3.1,
#             "compute_ms": 15.2, "a2a_rev_ms": 2.8, "total_ms": 22.8, ...}


def parse_logs(path):
    """Parse JSONL step logs into list of records."""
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


def compute_imbalance(records):
    """Compute per-timestep compute imbalance across ranks."""
    # Group by timestep + layer
    groups = defaultdict(lambda: defaultdict(list))
    for r in records:
        ts = r.get("ts", r.get("step", 0))
        layer = r.get("layer", r.get("L", 0))
        comp = r.get("compute_ms", 0)
        rank = r.get("rank", 0)
        groups[ts][layer].append((rank, comp))

    imbalances = []
    for ts, layers in groups.items():
        for layer, entries in layers.items():
            comp_times = [e[1] for e in entries]
            if len(comp_times) < 2:
                continue
            ratio = max(comp_times) / (np.mean(comp_times) + 1e-8)
            imbalances.append(ratio)

    return {
        "mean_imbalance": np.mean(imbalances) if imbalances else 0,
        "max_imbalance": np.max(imbalances) if imbalances else 0,
        "p95_imbalance": np.percentile(imbalances, 95) if imbalances else 0,
        "ratio_gt_1_2": np.mean(np.array(imbalances) > 1.2) if imbalances else 0,
    }


def compute_step_stats(records):
    """Aggregate per-step timing across all layers."""
    steps = defaultdict(lambda: {"kmeans": [], "a2a_fwd": [], "compute": [],
                                   "a2a_rev": [], "stats": [], "total": []})
    for r in records:
        ts = r.get("ts", r.get("step", 0))
        steps[ts]["kmeans"].append(r.get("kmeans_ms", 0))
        steps[ts]["a2a_fwd"].append(r.get("a2a_fwd_ms", 0))
        steps[ts]["compute"].append(r.get("compute_ms", 0))
        steps[ts]["a2a_rev"].append(r.get("a2a_rev_ms", 0))
        steps[ts]["stats"].append(r.get("stats_ms", 0))
        steps[ts]["total"].append(r.get("total_ms", 0))

    # Average across layers per step
    result = {}
    for ts, d in steps.items():
        result[ts] = {k: np.mean(v) for k, v in d.items()}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", nargs="+", required=True,
                        help="Paths to JSONL log files")
    parser.add_argument("--names", nargs="+", default=None,
                        help="Display names for each log")
    parser.add_argument("--out", type=str, default=None,
                        help="Output directory for results (default: auto-generated)")
    args = parser.parse_args()

    if args.names is None:
        args.names = [Path(p).stem for p in args.logs]

    # Setup output
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.out:
        out_dir = args.out
    else:
        out_dir = os.path.join("logs", "bench", f"ulysses_balance_{timestamp}")
    os.makedirs(out_dir, exist_ok=True)
    out_txt = os.path.join(out_dir, "report.txt")
    out_json = os.path.join(out_dir, "report.json")

    lines = []  # collect all output lines
    def emit(s=""):
        print(s)
        lines.append(s)

    emit(f"\n{'='*80}")
    emit(f" Ulysses Standard vs Balanced — Load Balance Analysis")
    emit(f" Date: {timestamp}")
    emit(f"{'='*80}\n")

    all_results = {}
    for name, path in zip(args.names, args.logs):
        records = parse_logs(path)
        if not records:
            emit(f" {name}: ⚠ no records found in {path}")
            continue

        imb = compute_imbalance(records)
        step_stats = compute_step_stats(records)

        # Average per-step total across sparse steps
        sparse_totals = [d["total"] for ts, d in step_stats.items()
                         if ts > 0]  # skip step 0 (may include warmup overhead)
        avg_total = np.mean(sparse_totals) if sparse_totals else 0

        all_results[name] = {
            "imbalance": imb,
            "avg_step_ms": float(avg_total),
            "n_sparse_steps": len(sparse_totals),
            "log_file": path,
        }

        emit(f" ── {name} ──")
        emit(f"   Log file:            {path}")
        emit(f"   Total records:       {len(records)}")
        emit(f"   Avg sparse step:     {avg_total:.2f} ms")
        emit(f"   Mean imbalance:      {imb['mean_imbalance']:.3f}")
        emit(f"   Max imbalance:       {imb['max_imbalance']:.3f}")
        emit(f"   P95 imbalance:       {imb['p95_imbalance']:.3f}")
        emit(f"   Ratio > 1.2x:        {imb['ratio_gt_1_2']:.1%}")
        emit()

    # Comparison table
    if len(all_results) >= 2:
        baseline = list(all_results.values())[0]
        emit(f" {'─'*70}")
        emit(f" {'Variant':<35s} {'Step(ms)':>10s} {'Imbal':>8s} {'Rel speed':>10s}")
        emit(f" {'─'*70}")
        for name, res in all_results.items():
            rel = baseline["avg_step_ms"] / res["avg_step_ms"] if res["avg_step_ms"] > 0 else 0
            emit(f" {name:<35s} {res['avg_step_ms']:9.2f}  {res['imbalance']['mean_imbalance']:7.3f}  {rel:9.2f}x")
        emit(f" {'─'*70}\n")

    # Save
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(out_json, "w", encoding="utf-8") as f:
        # Convert numpy types for JSON serialization
        json.dump({
            "timestamp": timestamp,
            "variants": {k: {
                "avg_step_ms": v["avg_step_ms"],
                "n_sparse_steps": v["n_sparse_steps"],
                "log_file": v["log_file"],
                "mean_imbalance": v["imbalance"]["mean_imbalance"],
                "max_imbalance": v["imbalance"]["max_imbalance"],
                "p95_imbalance": v["imbalance"]["p95_imbalance"],
                "ratio_gt_1_2": v["imbalance"]["ratio_gt_1_2"],
            } for k, v in all_results.items()},
        }, f, indent=2, ensure_ascii=False)
    emit(f" Report saved: {out_txt}")
    emit(f" JSON saved:   {out_json}")


if __name__ == "__main__":
    main()
