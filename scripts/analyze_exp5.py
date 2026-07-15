"""Analyze Exp 5: CP+SP Full System Comparison.

Reads experiment logs and V3 timing data, then computes:
  - Total wall time, throughput (frames/sec, steps/sec)
  - Per-step latency: mean, P50, P95, P99
  - Per-step communication ratio
  - GPU memory (if available)

Usage:
    python scripts/analyze_exp5.py --dir ./logs/exp5_cp_sp/20260712_XXXXXX
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# ── Config ──
NUM_FRAMES = 33
NUM_STEPS = 20
NUM_GPUS = 4

EXPECTED_CONFIGS = [
    "single_dense",
    "v2",
    "v3_ulysses_standard",
    "v3_ulysses_balanced",
    "v3_ring",
    "v3_hybrid",
]

CONFIG_LABELS = {
    "single_dense": "Single-GPU Dense",
    "v2": "V2 (SP + rebalance)",
    "v3_ulysses_standard": "V3 Ulysses Std",
    "v3_ulysses_balanced": "V3 Ulysses Bal",
    "v3_ring": "V3 Ring (p2p_ov)",
    "v3_hybrid": "V3 Hybrid (2×2)",
}

TIMING_LOG_MAP = {
    "v3_ulysses_standard": "v3_ulysses_standard_timing.jsonl",
    "v3_ulysses_balanced": "v3_ulysses_balanced_timing.jsonl",
    "v3_ring": "v3_ring_timing.jsonl",
    "v3_hybrid": "v3_hybrid_timing.jsonl",
}


def parse_wall_time(log_path: str) -> Optional[float]:
    """Extract WALL_TIME=xxx from a log file."""
    if not os.path.exists(log_path):
        return None
    with open(log_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.search(r"WALL_TIME=(\d+\.?\d*)", line)
            if m:
                return float(m.group(1))
    return None


def parse_exit_code(log_path: str) -> Optional[int]:
    """Extract EXIT_CODE=xxx from a log file."""
    if not os.path.exists(log_path):
        return None
    with open(log_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.search(r"EXIT_CODE=(\d+)", line)
            if m:
                return int(m.group(1))
    return None


def parse_gpu_memory(log_path: str) -> Optional[Dict]:
    """Extract peak GPU memory from log (nvidia-smi or torch.cuda lines)."""
    if not os.path.exists(log_path):
        return None
    mems = []
    with open(log_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            # Look for torch.cuda memory summary or nvidia-smi output
            m = re.search(r"(\d+\.?\d*)\s*(GiB|MiB|GB|MB).*allocated", line, re.IGNORECASE)
            if m:
                val = float(m.group(1))
                unit = m.group(2).lower()
                if unit in ("gib", "gb"):
                    val *= 1024
                mems.append(val)
    if mems:
        return {"max_mem_mib": max(mems), "n_hits": len(mems)}
    return None


def parse_v3_timing(jsonl_path: str) -> List[Dict]:
    """Parse a V3 timing JSONL file."""
    records = []
    if not os.path.exists(jsonl_path):
        return records
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def compute_per_step_stats(records: List[Dict]) -> Dict:
    """Aggregate per-step timing from layer-level records.

    Each step's total_ms = sum of total_ms across all layers.
    """
    if not records:
        return {}

    # Group by step
    step_data = defaultdict(lambda: {
        "total": [], "compute": [], "comm": [], "kmeans": [],
    })

    for r in records:
        ts = r.get("step", 0)
        mode = r.get("mode", "")
        total = r.get("total_ms", 0)

        # Communication time varies by mode
        if mode == "ring":
            comm = r.get("kmeans_ms", 0) + r.get("gather_ms", 0)
            comp = r.get("compute_ms", 0)
            kmeans = r.get("kmeans_ms", 0)
        elif mode == "ulysses_standard":
            comm = r.get("kmeans_ms", 0) + r.get("a2a_fwd_ms", 0) + r.get("a2a_rev_ms", 0)
            comp = r.get("compute_ms", 0)
            kmeans = r.get("kmeans_ms", 0)
        elif mode == "ulysses_balanced":
            comm = r.get("kmeans_ms", 0) + r.get("a2a_fwd_ms", 0) + r.get("a2a_rev_ms", 0)
            comp = r.get("compute_ms", 0) + r.get("stats_ms", 0)
            kmeans = r.get("kmeans_ms", 0)
        elif mode == "hybrid":
            comm = r.get("a2a_fwd_ms", 0) + r.get("kmeans_ms", 0) + r.get("a2a_rev_ms", 0)
            comp = r.get("compute_ms", 0)
            kmeans = r.get("kmeans_ms", 0)
        else:
            comm = 0
            comp = total
            kmeans = 0

        step_data[ts]["total"].append(total)
        step_data[ts]["compute"].append(comp)
        step_data[ts]["comm"].append(comm)
        step_data[ts]["kmeans"].append(kmeans)

    # Sum across layers for each step
    per_step = {}
    for ts, d in step_data.items():
        per_step[ts] = {
            "total_ms": sum(d["total"]),
            "compute_ms": sum(d["compute"]),
            "comm_ms": sum(d["comm"]),
            "kmeans_ms": sum(d["kmeans"]),
        }

    return per_step


def compute_latency_percentiles(step_stats: Dict) -> Dict:
    """Compute P50/P95/P99 latency from per-step data.

    Filters step 0 (warmup / centroid initialization).
    """
    totals = [v["total_ms"] for ts, v in step_stats.items() if ts > 0]
    computes = [v["compute_ms"] for ts, v in step_stats.items() if ts > 0]
    comms = [v["comm_ms"] for ts, v in step_stats.items() if ts > 0]
    kmeanses = [v["kmeans_ms"] for ts, v in step_stats.items() if ts > 0]

    if not totals:
        return {}

    arr_t = np.array(totals)
    arr_c = np.array(computes)
    arr_m = np.array(comms)
    arr_k = np.array(kmeanses)

    return {
        "n_steps": len(totals),
        "mean_total_ms": float(np.mean(arr_t)),
        "std_total_ms": float(np.std(arr_t)),
        "p50_total_ms": float(np.percentile(arr_t, 50)),
        "p95_total_ms": float(np.percentile(arr_t, 95)),
        "p99_total_ms": float(np.percentile(arr_t, 99)),
        "mean_compute_ms": float(np.mean(arr_c)),
        "mean_comm_ms": float(np.mean(arr_m)),
        "mean_kmeans_ms": float(np.mean(arr_k)),
        "comm_ratio_pct": float(np.mean(arr_m) / np.mean(arr_t) * 100) if np.mean(arr_t) > 0 else 0,
    }


def print_report(results: Dict, output_lines: List[str]):
    """Pretty-print the Exp 5 comparison report."""
    def emit(s=""):
        print(s)
        output_lines.append(s)

    emit()
    emit("=" * 100)
    emit("  Exp 5: CP+SP Full System Comparison")
    emit(f"  Wan 2.1 T2V 1.3B | {NUM_FRAMES} frames | {NUM_STEPS} steps | 480×832 | {NUM_GPUS} GPUs")
    emit("=" * 100)

    # ── Summary Table ──
    emit()
    emit("  ── End-to-End Throughput ──")
    hdr = (f"  {'Method':<24s} {'Wall(s)':>8s} {'FPS':>8s} "
           f"{'Step/s':>8s} {'Status':>8s}")
    emit(hdr)
    emit("  " + "-" * 64)
    for cfg in EXPECTED_CONFIGS:
        r = results.get(cfg, {})
        label = CONFIG_LABELS.get(cfg, cfg)
        wall = r.get("wall_time_s")
        if wall and wall > 0:
            fps = NUM_FRAMES / wall
            sps = NUM_STEPS / wall
            status = r.get("exit_code", "?")
            status_str = "OK" if status == 0 else f"ERR({status})"
            emit(f"  {label:<24s} {wall:7.2f}  {fps:7.3f}  {sps:7.3f}  {status_str:>8s}")
        else:
            emit(f"  {label:<24s} {'N/A':>8s}  {'N/A':>8s}  {'N/A':>8s}  {'NO_DATA':>8s}")

    emit()
    emit("  ── Per-Step Latency (P50 / P95 / P99) ──")
    hdr2 = (f"  {'Method':<24s} {'Mean(ms)':>9s} {'P50(ms)':>9s} "
            f"{'P95(ms)':>9s} {'P99(ms)':>9s} {'Comm%':>7s}")
    emit(hdr2)
    emit("  " + "-" * 75)
    for cfg in EXPECTED_CONFIGS:
        r = results.get(cfg, {})
        label = CONFIG_LABELS.get(cfg, cfg)
        lat = r.get("latency")
        if lat:
            emit(f"  {label:<24s} {lat['mean_total_ms']:8.2f}  {lat['p50_total_ms']:8.2f}  "
                 f"{lat['p95_total_ms']:8.2f}  {lat['p99_total_ms']:8.2f}  "
                 f"{lat['comm_ratio_pct']:6.1f}%")
        else:
            emit(f"  {label:<24s} {'N/A (no V3 log)':>48s}")

    # ── Speedup vs single-GPU dense ──
    if results.get("single_dense", {}).get("wall_time_s"):
        base_wall = results["single_dense"]["wall_time_s"]
        emit()
        emit("  ── Speedup vs Single-GPU Dense ──")
        emit(f"  {'Method':<24s} {'Wall(s)':>8s} {'Speedup':>9s} {'Per-GPU Eff':>12s}")
        emit("  " + "-" * 58)
        emit(f"  {'Single-GPU Dense':<24s} {base_wall:7.2f}  {'1.00x':>9s}  {'1.00x':>12s}")
        for cfg in EXPECTED_CONFIGS[1:]:  # skip baseline
            r = results.get(cfg, {})
            wall = r.get("wall_time_s")
            if wall and wall > 0:
                speedup = base_wall / wall
                eff = speedup / NUM_GPUS  # per-GPU efficiency
                label = CONFIG_LABELS.get(cfg, cfg)
                emit(f"  {label:<24s} {wall:7.2f}  {speedup:8.2f}x  {eff:11.2f}x")

    # ── Detailed V3 Mode Comparison ──
    v3_configs = [c for c in EXPECTED_CONFIGS if c.startswith("v3_")]
    v3_data = {c: results.get(c, {}) for c in v3_configs if results.get(c, {}).get("latency")}
    if len(v3_data) >= 2:
        emit()
        emit("  ── V3 Mode Breakdown (per-step) ──")
        emit(f"  {'Mode':<24s} {'Total':>8s} {'KMeans':>8s} {'Compute':>9s} "
             f"{'Comm':>8s} {'Comm%':>7s}")
        emit("  " + "-" * 70)
        for cfg in v3_configs:
            r = results.get(cfg, {})
            lat = r.get("latency")
            if lat:
                label = CONFIG_LABELS.get(cfg, cfg)
                emit(f"  {label:<24s} {lat['mean_total_ms']:7.2f}  {lat['mean_kmeans_ms']:7.2f}  "
                     f"{lat['mean_compute_ms']:8.2f}  {lat['mean_comm_ms']:7.2f}  "
                     f"{lat['comm_ratio_pct']:6.1f}%")

    # ── Sparse Steps Count ──
    emit()
    emit("  ── Data Quality ──")
    emit(f"  {'Method':<24s} {'Records':>8s} {'Sparse Steps':>13s} {'Layers/Step':>13s}")
    emit("  " + "-" * 62)
    for cfg in EXPECTED_CONFIGS:
        r = results.get(cfg, {})
        q = r.get("data_quality", {})
        if q:
            label = CONFIG_LABELS.get(cfg, cfg)
            emit(f"  {label:<24s} {q.get('n_records','?'):>8} "
                 f"{q.get('n_steps','?'):>13} {q.get('layers_per_step','?'):>13}")
        else:
            label = CONFIG_LABELS.get(cfg, cfg)
            emit(f"  {label:<24s} {'N/A':>8s}")

    emit()
    emit("=" * 100)


def main():
    parser = argparse.ArgumentParser(
        description="Analyze Exp 5: CP+SP Full System Comparison")
    parser.add_argument("--dir", required=True,
                        help="Experiment run directory containing logs and timing JSONL files")
    parser.add_argument("--out", type=str, default=None,
                        help="Output directory for report (default: same as --dir)")
    parser.add_argument("--json", type=str, default=None,
                        help="Save results as JSON to this path")
    args = parser.parse_args()

    run_dir = args.dir
    if not os.path.isdir(run_dir):
        print(f"ERROR: directory not found: {run_dir}")
        sys.exit(1)

    results = {}

    for cfg in EXPECTED_CONFIGS:
        log_path = os.path.join(run_dir, f"{cfg}.log")
        wall = parse_wall_time(log_path)
        exit_code = parse_exit_code(log_path)
        mem = parse_gpu_memory(log_path)

        result = {
            "config": cfg,
            "label": CONFIG_LABELS[cfg],
            "wall_time_s": wall,
            "exit_code": exit_code,
            "memory": mem,
        }

        # Parse V3 timing logs (if available)
        timing_file = TIMING_LOG_MAP.get(cfg)
        if timing_file:
            jsonl_path = os.path.join(run_dir, timing_file)
            records = parse_v3_timing(jsonl_path)
            if records:
                step_stats = compute_per_step_stats(records)
                latency = compute_latency_percentiles(step_stats)
                result["latency"] = latency
                # Data quality
                result["data_quality"] = {
                    "n_records": len(records),
                    "n_steps": len(step_stats),
                    "layers_per_step": len(records) // max(len(step_stats), 1),
                }

        results[cfg] = result

    # ── Output ──
    out_dir = args.out or run_dir
    os.makedirs(out_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_txt = os.path.join(out_dir, "exp5_report.txt")
    out_json = args.json or os.path.join(out_dir, "exp5_results.json")

    output_lines = []
    print_report(results, output_lines)

    # Save txt report
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(output_lines) + "\n")
    print(f"\n  Report: {out_txt}")

    # Save structured JSON
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": timestamp,
            "run_dir": run_dir,
            "config": {
                "num_frames": NUM_FRAMES,
                "num_steps": NUM_STEPS,
                "num_gpus": NUM_GPUS,
                "height": 480,
                "width": 832,
            },
            "results": results,
        }, f, indent=2, ensure_ascii=False, default=str)
    print(f"  JSON:   {out_json}")

    # ── Quick Summary ──
    print()
    valid = [(cfg, r) for cfg, r in results.items() if r.get("wall_time_s")]
    if valid:
        best_cfg, best_r = min(valid, key=lambda x: x[1]["wall_time_s"])
        print(f"  Fastest: {CONFIG_LABELS.get(best_cfg, best_cfg)} "
              f"({best_r['wall_time_s']:.1f}s wall, "
              f"{NUM_FRAMES/best_r['wall_time_s']:.2f} FPS)")

    print()


if __name__ == "__main__":
    main()
