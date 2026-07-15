"""Analyze ring attention timing logs from multiple methods.

Usage:
    python scripts/analyze_ring_comparison.py \
        --logs logs/ring_timing_p2p_seq.jsonl \
               logs/ring_timing_all_gather.jsonl \
               logs/ring_timing_p2p_overlap.jsonl \
               logs/ring_timing_p2p_sparse.jsonl \
               logs/ring_timing_p2p_overlap_sparse.jsonl \
               logs/ring_timing_all_gather_sparse.jsonl \
        --names p2p_seq all_gather p2p_overlap p2p_sparse p2p_overlap_sparse all_gather_sparse
"""

import argparse, json, os
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np


def parse_logs(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try: records.append(json.loads(line))
            except json.JSONDecodeError: continue
    return records


def compute_step_stats(records):
    """Aggregate per-step timing: sum all layers in one denoising step."""
    steps = defaultdict(lambda: {"kmeans": [], "compute": [], "gather": [],
                                  "a2a_fwd": [], "a2a_rev": [], "total": []})
    for r in records:
        step_id = r.get("step", r.get("ts", 0))
        steps[step_id]["kmeans"].append(r.get("kmeans_ms", 0))
        steps[step_id]["compute"].append(r.get("compute_ms", 0))
        steps[step_id]["gather"].append(r.get("gather_ms", 0))
        steps[step_id]["a2a_fwd"].append(r.get("a2a_fwd_ms", 0))
        steps[step_id]["a2a_rev"].append(r.get("a2a_rev_ms", 0))
        steps[step_id]["total"].append(r.get("total_ms", 0))

    result = {}
    for ts, d in steps.items():
        result[ts] = {k: np.sum(v) for k, v in d.items()}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", nargs="+", required=True)
    parser.add_argument("--names", nargs="+", default=None)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--skip_warmup", type=int, default=1,
                        help="Skip first N steps as warmup.")
    args = parser.parse_args()

    if args.names is None:
        args.names = [Path(p).stem.replace("ring_timing_", "") for p in args.logs]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out or os.path.join("logs", "bench", f"ring_cmp_{timestamp}")
    os.makedirs(out_dir, exist_ok=True)

    lines = []
    def emit(s=""):
        print(s); lines.append(s)

    emit(f"\n{'='*100}")
    emit(f"  Ring Attention — Dense vs Sparse Comparison (2 GPU)")
    emit(f"  Date: {timestamp}")
    emit(f"{'='*100}")

    all_results = {}
    for name, path in zip(args.names, args.logs):
        records = parse_logs(path)
        if not records:
            emit(f"\n  {name}: ⚠ no records in {path}")
            continue

        step_stats = compute_step_stats(records)

        # Filter warmup steps
        valid = {ts: d for ts, d in step_stats.items()
                 if ts > args.skip_warmup}

        totals   = [d["total"] for d in valid.values()]
        kmeans   = [d["kmeans"] for d in valid.values()]
        computes = [d["compute"] for d in valid.values()]
        gathers  = [d["gather"] for d in valid.values()]

        emit(f"\n  ── {name} ──")
        emit(f"    Steps (excl warmup): {len(totals)}")
        emit(f"    Per-step (ms):")
        emit(f"      kmeans  mean={np.mean(kmeans):8.2f}  max={np.max(kmeans):8.2f}")
        emit(f"      compute mean={np.mean(computes):8.2f}  max={np.max(computes):8.2f}")
        emit(f"      gather  mean={np.mean(gathers):8.2f}  max={np.max(gathers):8.2f}")
        emit(f"      TOTAL   mean={np.mean(totals):8.2f}  max={np.max(totals):8.2f}")

        all_results[name] = {
            "avg_step_ms": float(np.mean(totals)),
            "avg_kmeans_ms": float(np.mean(kmeans)),
            "avg_compute_ms": float(np.mean(computes)),
            "avg_gather_ms": float(np.mean(gathers)),
            "n_steps": len(totals), "n_records": len(records),
        }

    # ═══ Comparison table ═══
    if len(all_results) >= 2:
        baseline = list(all_results.values())[0]
        emit(f"\n  {'─'*90}")
        hdr = f"  {'Method':<24s} {'Step(ms)':>9s} {'KMeans':>8s} {'Compute':>9s} {'Gather':>8s} {'Rel speed':>10s}"
        emit(hdr)
        emit(f"  {'─'*90}")
        for name, res in all_results.items():
            rel = baseline["avg_step_ms"] / res["avg_step_ms"] if res["avg_step_ms"] > 0 else 0
            tag = " ⬆ faster" if rel > 1.03 else (" ⬇ slower" if rel < 0.97 else "")
            emit(f"  {name:<24s} {res['avg_step_ms']:8.2f}  {res['avg_kmeans_ms']:7.2f}  "
                 f"{res['avg_compute_ms']:8.2f}  {res['avg_gather_ms']:7.2f}  "
                 f"{rel:9.2f}x{tag}")
        emit(f"  {'─'*90}")

        # Dense vs Sparse subgroup comparison
        emit(f"\n  ── Dense vs Sparse summary ──")
        dense_methods = [n for n in args.names if "sparse" not in n]
        sparse_methods = [n for n in args.names if "sparse" in n]

        if dense_methods and sparse_methods:
            best_dense = min(dense_methods, key=lambda n: all_results.get(n, {}).get("avg_step_ms", float("inf")))
            best_sparse = min(sparse_methods, key=lambda n: all_results.get(n, {}).get("avg_step_ms", float("inf")))
            d = all_results.get(best_dense, {})
            s = all_results.get(best_sparse, {})
            if d and s:
                speedup = d["avg_step_ms"] / s["avg_step_ms"] if s["avg_step_ms"] > 0 else 0
                emit(f"    Best dense:   {best_dense:<22s} {d['avg_step_ms']:.2f} ms")
                emit(f"    Best sparse:  {best_sparse:<22s} {s['avg_step_ms']:.2f} ms")
                emit(f"    Sparse speedup: {speedup:.2f}x")

    # Save
    out_txt = os.path.join(out_dir, "report.txt")
    out_json = os.path.join(out_dir, "report.json")
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"timestamp": timestamp, "results": all_results}, f, indent=2)
    emit(f"\n  Report: {out_txt}")
    emit(f"  JSON:   {out_json}\n")


if __name__ == "__main__":
    main()
