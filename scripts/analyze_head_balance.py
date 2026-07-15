"""Analyze per-head workload distribution from single-GPU V3 timing logs.

Computes head-level imbalance metrics and simulates what balanced-allocation
(Ulysses balanced A2A) would achieve vs uniform (Ulysses standard).

Usage:
    1. Run single-GPU inference:
       python wan_t2v_inference.py \\
           --sparse_ulysses_v3 --su_v3_mode ulysses_standard \\
           --su_v3_attn_mode block_sparse \\
           --model_id "/root/autodl-tmp/Wan2.1-T2V-1.3B-Diffusers" \\
           --prompt "A cat walks on the grass, realistic" \\
           --height 480 --width 832 --num_frames 33 \\
           --num_inference_steps 20 --seed 0 --pattern "EAR" \\
           --num_q_centroids 200 --num_k_centroids 800 \\
           --top_p_kmeans 0.9 --min_kc_ratio 0.10 \\
           --kmeans_iter_init 10 --kmeans_iter_step 2 \\
           --first_times_fp 0.2 --first_layers_fp 0.03 \\
           --zero_step_kmeans_init \\
           --logging_file ./logs/head_balance_single.jsonl \\
           --output_file /tmp/head_balance.mp4

    2. Analyze:
       python scripts/analyze_head_balance.py --log ./logs/head_balance_single.jsonl \\
           --num-gpus 4
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from datetime import datetime

import numpy as np

# ── Config ──
# Auto-detected from data; fallback for Wan 2.1 T2V 1.3B = 12 heads


def parse_logs(path):
    """Parse JSONL timing log into list of records."""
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


def analyze_head_distribution(records, num_gpus=4):
    """Analyze per-head workload distribution across all layers and timesteps.

    Returns:
        summary: dict with overall stats
        per_layer: dict mapping layer_idx → stats
        per_ts_layer: list of (ts, layer, head_density, head_blocks) records
    """
    # Auto-detect number of heads from first record with per-head data
    num_heads = None
    for r in records:
        hd = r.get("head_density")
        if hd and len(hd) > 0:
            num_heads = len(hd)
            break
    if num_heads is None:
        num_heads = 12  # Wan 2.1 T2V 1.3B fallback

    heads_per_gpu = num_heads // num_gpus
    all_densities = []  # list of [H] arrays
    all_blocks = []     # list of [H] arrays
    per_layer_dens = defaultdict(list)
    per_layer_blocks = defaultdict(list)

    for r in records:
        head_density = r.get("head_density")
        head_blocks = r.get("head_blocks")
        if head_density is None or head_blocks is None:
            continue
        if not head_density or not head_blocks:
            continue

        layer = r.get("layer", 0)
        ts = r.get("step", r.get("ts", 0))

        dens = np.array(head_density, dtype=np.float64)
        blks = np.array(head_blocks, dtype=np.float64)

        if len(dens) == 0:
            continue

        all_densities.append(dens)
        all_blocks.append(blks)
        per_layer_dens[layer].append(dens)
        per_layer_blocks[layer].append(blks)

    if not all_densities:
        print("ERROR: No per-head data found in log. Make sure the log was")
        print("       generated with the updated sparse_ulysses_v3.py that")
        print("       includes head_density / head_blocks fields.")
        sys.exit(1)

    # ── Global stats (pooled across all layers/steps) ──
    all_dens = np.concatenate([d.flatten() for d in all_densities])
    all_blks = np.concatenate([b.flatten() for b in all_blocks])

    # Per-head-position stats (average density/block for each head index)
    # Stack: [N_samples, H]
    dens_stack = np.array(all_densities)  # [N, H]
    blks_stack = np.array(all_blocks)     # [N, H]

    head_mean_dens = dens_stack.mean(axis=0)  # [H]
    head_mean_blks = blks_stack.mean(axis=0)  # [H]

    # Imbalance metrics (head-level)
    dens_imbalance = head_mean_dens.max() / (head_mean_dens.mean() + 1e-8)
    blks_imbalance = head_mean_blks.max() / (head_mean_blks.mean() + 1e-8)

    head_std_dens = head_mean_dens.std()
    head_std_blks = head_mean_blks.std()

    # ── Balanced-allocation simulation ──
    # Standard: each GPU gets heads_per_gpu consecutive heads (0-7, 8-15, ...)
    # Balanced: sort heads by burden, assign top heads round-robin (or greedy)

    # Greedy balanced allocation: assign heaviest heads to lightest GPUs
    head_burden = head_mean_blks  # use active_blocks as burden metric
    sorted_idx = np.argsort(-head_burden)  # descending

    # Standard allocation
    standard_gpu_loads = np.zeros(num_gpus)
    for g in range(num_gpus):
        start_h = g * heads_per_gpu
        end_h = start_h + heads_per_gpu
        standard_gpu_loads[g] = head_burden[start_h:end_h].sum()

    # Balanced allocation (greedy: assign heads in descending order to lightest GPU)
    balanced_gpu_loads = np.zeros(num_gpus)
    for h_idx in sorted_idx:
        lightest_gpu = np.argmin(balanced_gpu_loads)
        balanced_gpu_loads[lightest_gpu] += head_burden[h_idx]

    standard_imbal = standard_gpu_loads.max() / (standard_gpu_loads.mean() + 1e-8)
    balanced_imbal = balanced_gpu_loads.max() / (balanced_gpu_loads.mean() + 1e-8)

    # ── Per-layer stats ──
    layer_stats = {}
    for layer, dens_list in sorted(per_layer_dens.items()):
        dl = np.array(dens_list)  # [N, H]
        bl = np.array(per_layer_blocks[layer])  # [N, H]
        lm_dens = dl.mean(axis=0)  # [H]
        lm_blks = bl.mean(axis=0)
        layer_stats[layer] = {
            "mean_density": float(lm_dens.mean()),
            "std_density": float(lm_dens.std()),
            "min_head_density": float(lm_dens.min()),
            "max_head_density": float(lm_dens.max()),
            "imbalance_density": float(lm_dens.max() / (lm_dens.mean() + 1e-8)),
            "mean_blocks": float(lm_blks.mean()),
            "std_blocks": float(lm_blks.std()),
            "imbalance_blocks": float(lm_blks.max() / (lm_blks.mean() + 1e-8)),
            "n_samples": len(dens_list),
        }

    return {
        "num_heads": num_heads,
        "num_gpus": num_gpus,
        "heads_per_gpu": heads_per_gpu,
        "total_records": len(records),
        "sparse_records": len(all_densities),
        # Global head imbalance
        "head_imbalance_density": float(dens_imbalance),
        "head_imbalance_blocks": float(blks_imbalance),
        "head_std_density": float(head_std_dens),
        "head_std_blocks": float(head_std_blks),
        "mean_density": float(all_dens.mean()),
        "std_density": float(all_dens.std()),
        "mean_blocks": float(all_blks.mean()),
        "std_blocks": float(all_blks.std()),
        # Per-head average
        "head_mean_density": head_mean_dens.tolist(),
        "head_mean_blocks": head_mean_blks.tolist(),
        # GPU allocation simulation
        "standard_gpu_loads": standard_gpu_loads.tolist(),
        "balanced_gpu_loads": balanced_gpu_loads.tolist(),
        "standard_imbalance": float(standard_imbal),
        "balanced_imbalance": float(balanced_imbal),
        "imbalance_reduction_pct": float(
            (standard_imbal - balanced_imbal) / standard_imbal * 100
        ) if standard_imbal > 1 else 0.0,
        # Per-layer
        "per_layer": layer_stats,
    }


def print_report(summary, output_lines=None):
    """Pretty-print the analysis report."""
    if output_lines is None:
        output_lines = []

    def emit(s=""):
        print(s)
        output_lines.append(s)

    num_heads = summary["num_heads"]
    num_gpus = summary["num_gpus"]
    hpg = summary["heads_per_gpu"]

    emit(f"\n{'='*80}")
    emit(f"  Per-Head Workload Distribution Analysis")
    emit(f"  Total sparse records: {summary['sparse_records']} | "
         f"GPU target: {num_gpus} ({hpg} heads/GPU)")
    emit(f"{'='*80}")

    # ── Global imbalance ──
    emit(f"\n── Global Head-Level Imbalance ──")
    emit(f"  {'Metric':<24s} {'Value':>10s}  {'Description'}")
    emit(f"  {'─'*24} {'─'*10}  {'─'*40}")
    emit(f"  {'Head density imbalance':<24s} {summary['head_imbalance_density']:9.3f}x  "
         f"max-head-density / mean-head-density")
    emit(f"  {'Head blocks imbalance':<24s} {summary['head_imbalance_blocks']:9.3f}x  "
         f"max-head-blocks / mean-head-blocks")
    emit(f"  {'Mean density':<24s} {summary['mean_density']:9.4f}   across all heads/layers/steps")
    emit(f"  {'Mean active blocks':<24s} {summary['mean_blocks']:9.1f}   across all heads/layers/steps")
    emit()

    # ── Per-head breakdown ──
    emit(f"── Per-Head Average Workload ──")
    hdr = f"  {'Head':>5s}  "
    for h in range(num_heads):
        hdr += f"{h:8d}"
    emit(hdr)
    emit(f"  {'Dens':>5s}  " + "".join(f"{d:8.4f}" for d in summary["head_mean_density"]))
    emit(f"  {'Blks':>5s}  " + "".join(f"{b:8.1f}" for b in summary["head_mean_blocks"]))
    emit()

    # ── GPU allocation simulation ──
    emit(f"── GPU Load Distribution ({num_gpus} GPUs, {hpg} heads/GPU) ──")
    emit(f"  {'GPU':>5s}  {'Standard':>12s}  {'Balanced':>12s}  {'Δ':>10s}")
    emit(f"  {'─'*5}  {'─'*12}  {'─'*12}  {'─'*10}")
    for g in range(num_gpus):
        s = summary["standard_gpu_loads"][g]
        b = summary["balanced_gpu_loads"][g]
        delta = ((b - s) / s * 100) if s > 0 else 0
        emit(f"  {g:5d}  {s:11.1f}   {b:11.1f}   {delta:+9.1f}%")
    emit(f"  {'─'*5}  {'─'*12}  {'─'*12}  {'─'*10}")
    emit(f"  {'Imbal':>5s}  {summary['standard_imbalance']:11.3f}x  "
         f"{summary['balanced_imbalance']:11.3f}x  "
         f"{-summary['imbalance_reduction_pct']:8.1f}% reduction")
    emit()

    # ── Per-layer worst offenders ──
    emit(f"── Per-Layer Imbalance (top-5 worst by block imbalance) ──")
    emit(f"  {'Layer':>6s}  {'Imbal':>7s}  {'MeanBlks':>9s}  {'MinH':>7s}  "
         f"{'MaxH':>7s}  {'N':>5s}")
    emit(f"  {'─'*6}  {'─'*7}  {'─'*9}  {'─'*7}  {'─'*7}  {'─'*5}")
    sorted_layers = sorted(
        summary["per_layer"].items(),
        key=lambda x: x[1]["imbalance_blocks"], reverse=True,
    )
    for layer, ls in sorted_layers[:8]:
        emit(f"  {layer:6d}  {ls['imbalance_blocks']:6.3f}x  "
             f"{ls['mean_blocks']:8.1f}   {ls['min_head_density']:6.4f}  "
             f"{ls['max_head_density']:6.4f}  {ls['n_samples']:5d}")

    emit()
    emit(f"  Conclusion: balanced allocation reduces GPU imbalance from "
         f"{summary['standard_imbalance']:.3f}x → {summary['balanced_imbalance']:.3f}x "
         f"({summary['imbalance_reduction_pct']:.1f}% reduction).")

    return output_lines


def main():
    parser = argparse.ArgumentParser(
        description="Analyze per-head workload distribution from V3 timing logs")
    parser.add_argument("--log", required=True,
                        help="Path to JSONL log file from single-GPU inference")
    parser.add_argument("--num-gpus", type=int, default=4,
                        help="Number of GPUs for allocation simulation (default: 4)")
    parser.add_argument("--out", type=str, default=None,
                        help="Output directory for report + JSON (default: auto-generated)")
    args = parser.parse_args()

    if not os.path.exists(args.log):
        print(f"ERROR: log file not found: {args.log}")
        sys.exit(1)

    records = parse_logs(args.log)
    print(f"Loaded {len(records)} records from {args.log}")

    summary = analyze_head_distribution(records, num_gpus=args.num_gpus)

    # ── Output ──
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.out:
        out_dir = args.out
    else:
        out_dir = os.path.join("logs", "bench", f"head_balance_{timestamp}")
    os.makedirs(out_dir, exist_ok=True)

    out_txt = os.path.join(out_dir, "report.txt")
    out_json = os.path.join(out_dir, "report.json")

    output_lines = []
    print_report(summary, output_lines)

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(output_lines) + "\n")

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": timestamp,
            "log_file": args.log,
            **summary,
        }, f, indent=2, ensure_ascii=False)

    print(f"\n  Report saved: {out_txt}")
    print(f"  JSON saved:   {out_json}")

    # ── Recommendation ──
    imbalance = summary["head_imbalance_blocks"]
    reduction = summary["imbalance_reduction_pct"]
    print(f"\n{'='*80}")
    if reduction > 15:
        print(f"  ✓ Balanced mode recommended: {reduction:.0f}% imbalance reduction")
        print(f"    Run 4-GPU comparison: standard vs balanced")
    elif reduction > 5:
        print(f"  ~ Moderate benefit from balanced mode: {reduction:.0f}% reduction")
        print(f"    Run 4-GPU comparison to check end-to-end impact")
    else:
        print(f"  ✗ Heads are well-balanced already (imbalance={imbalance:.2f}x)")
        print(f"    Balanced mode may not help much. Standard is sufficient.")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
