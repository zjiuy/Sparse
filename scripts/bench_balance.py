#!/usr/bin/env python3
"""
Benchmark: Balanced (V2) vs Uniform (Standard) Ulysses.

Compares per-device compute load, imbalance, and step time from the
step-level log files written by sparse_ulysses_v2 / sparse_ulysses_standard.

Usage:
    python scripts/bench_balance.py [--v2 log/step_v2] [--std log/step_std]

If no log paths are given, defaults to log/step_v2_rank*.log and
log/step_std_rank*.log.
"""
import argparse
import math
import os
import re
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np


# ═══════════════════════════════════════════════════════════════════════════════
# Log parsing
# ═══════════════════════════════════════════════════════════════════════════════

V2_PAT = re.compile(
    r"rank=(\d+).*?ts=(\d+).*?"
    r"a2a1=([\d.]+).*?kms=([\d.]+).*?"
    r"a2a2=([\d.]+).*?comp=([\d.]+).*?"
    r"rev=([\d.]+).*?total=([\d.]+).*?"
    r"layers=(\d+)"
)

STD_PAT = re.compile(
    r"rank=(\d+).*?ts=(\d+).*?"
    r"a2a_fwd=([\d.]+).*?kms=([\d.]+).*?"
    r"comp=([\d.]+).*?rev=([\d.]+).*?"
    r"total=([\d.]+).*?"
    r"layers=(\d+)"
)


def parse_logs(pattern, *paths):
    """Parse step-log files into {rank: [{ts, comp, total, ...}, ...]}."""
    records: Dict[int, List[dict]] = defaultdict(list)
    for path in paths:
        if not os.path.exists(path):
            print(f"  [WARN] missing: {path}")
            continue
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                m = pattern.search(line)
                if not m:
                    continue
                groups = m.groups()
                rec = {
                    "rank": int(groups[0]),
                    "ts": int(groups[1]),
                    "comp": float(groups[4 if pattern is V2_PAT else 3]),
                    "total": float(groups[6 if pattern is V2_PAT else 5]),
                }
                if pattern is V2_PAT:
                    rec["a2a1"] = float(groups[2])
                    rec["kms"] = float(groups[3])
                    rec["a2a2"] = float(groups[4])
                    rec["comp"] = float(groups[5])
                    rec["rev"] = float(groups[6])
                    rec["total"] = float(groups[7])
                else:
                    rec["a2a_fwd"] = float(groups[2])
                    rec["kms"] = float(groups[3])
                    rec["comp"] = float(groups[4])
                    rec["rev"] = float(groups[5])
                    rec["total"] = float(groups[6])
                records[rec["rank"]].append(rec)
    return dict(records)


def warm_mask(records: Dict[int, List[dict]]):
    """Return a dict of bool arrays: True for warm (non-cold-start) steps."""
    masks = {}
    for rank, recs in records.items():
        totals = np.array([r["total"] for r in recs])
        masks[rank] = totals < 5000  # cold starts are >5s
    # Intersection: only keep steps warm on ALL ranks
    common = np.ones(len(next(iter(records.values()))), dtype=bool)
    for m in masks.values():
        common = common & m
    return {r: m & common for r, m in masks.items()}, common


def align_by_ts(records: Dict[int, List[dict]], mask):
    """Extract warm steps aligned by timestep across ranks."""
    ranks = sorted(records.keys())
    # Get the first rank's timesteps
    ts_list = [r["ts"] for r in records[ranks[0]]]
    ts_arr = np.array(ts_list)
    warm_ts = set(ts_arr[mask[ranks[0]]].tolist())

    # For each rank, build ts->comp mapping, intersect warm timesteps
    comp_by_rank = {}
    total_by_rank = {}
    for rank in ranks:
        comp_map = {}
        total_map = {}
        for r in records[rank]:
            comp_map[r["ts"]] = r["comp"]
            total_map[r["ts"]] = r["total"]
        # Only keep timesteps present in all ranks
        common = warm_ts & set(comp_map.keys())
        comp_by_rank[rank] = np.array([comp_map[t] for t in sorted(common, reverse=True)])
        total_by_rank[rank] = np.array([total_map[t] for t in sorted(common, reverse=True)])
    steps = len(comp_by_rank[ranks[0]])
    return comp_by_rank, total_by_rank, steps


# ═══════════════════════════════════════════════════════════════════════════════
# Analysis helpers
# ═══════════════════════════════════════════════════════════════════════════════

def compute_imbalance(comp_by_rank):
    """Per-step imbalance ratio: max(comp) / min(comp)."""
    ranks = sorted(comp_by_rank.keys())
    comps = np.array([comp_by_rank[r] for r in ranks])  # [R, steps]
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = np.min(comps, axis=0)
        denom = np.where(denom == 0, 1.0, denom)
        return np.max(comps, axis=0) / denom


def rank_load_stats(comp_by_rank):
    """Per-rank mean, std, min, max of compute time."""
    ranks = sorted(comp_by_rank.keys())
    stats = {}
    for r in ranks:
        c = comp_by_rank[r]
        stats[r] = {
            "mean": np.mean(c),
            "median": np.median(c),
            "std": np.std(c),
            "min": np.min(c),
            "max": np.max(c),
        }
    return stats


# ═══════════════════════════════════════════════════════════════════════════════
# ASCII rendering
# ═══════════════════════════════════════════════════════════════════════════════

BAR_CHARS = " ▏▎▍▌▋▊▉█"


def sparkline(values, width=40, vmin=None, vmax=None):
    """Tiny ASCII sparkline for a 1-D array."""
    if vmin is None:
        vmin = np.min(values)
    if vmax is None:
        vmax = np.max(values)
    rng = max(vmax - vmin, 1e-8)
    idx = np.clip(
        ((np.array(values) - vmin) / rng * (len(BAR_CHARS) - 1)).astype(int),
        0,
        len(BAR_CHARS) - 1,
    )
    n = len(values)
    if n <= width:
        return "".join(BAR_CHARS[i] for i in idx)
    # Downsample
    step = n / width
    out = []
    for j in range(width):
        lo = int(j * step)
        hi = int((j + 1) * step)
        avg = int(round(np.mean(idx[lo:max(lo + 1, hi)])))
        out.append(BAR_CHARS[avg])
    return "".join(out)


def hbar(value, max_val, width=30):
    """Horizontal bar."""
    n = int(round(value / max(max_val, 1e-8) * width))
    return "█" * n + "░" * (width - n)


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Benchmark Balanced vs Uniform Ulysses")
    parser.add_argument("--v2", type=str, default="log/step_v2",
                        help="V2 step-log prefix (reads {prefix}_rank*.log)")
    parser.add_argument("--std", type=str, default="log/step_std",
                        help="Standard step-log prefix")
    parser.add_argument("--bar-width", type=int, default=40,
                        help="Sparkline bar width (default 40)")
    args = parser.parse_args()

    v2_base = args.v2
    std_base = args.std

    # Discover rank files
    v2_files = [f"{v2_base}_rank{r}.log" for r in range(8)
                if os.path.exists(f"{v2_base}_rank{r}.log")]
    std_files = [f"{std_base}_rank{r}.log" for r in range(8)
                 if os.path.exists(f"{std_base}_rank{r}.log")]

    if not v2_files or not std_files:
        print("ERROR: Could not find log files.")
        print(f"  V2  prefix: {v2_base}  → found: {v2_files or 'none'}")
        print(f"  STD prefix: {std_base}  → found: {std_files or 'none'}")
        sys.exit(1)

    print(f"Reading V2  logs: {v2_files}")
    v2_records = parse_logs(V2_PAT, *v2_files)
    print(f"Reading STD logs: {std_files}")
    std_records = parse_logs(STD_PAT, *std_files)

    # ── Warm-step filtering ──
    v2_masks, v2_common = warm_mask(v2_records)
    std_masks, std_common = warm_mask(std_records)

    v2_comp, v2_total, v2_steps = align_by_ts(v2_records, v2_masks)
    std_comp, std_total, std_steps = align_by_ts(std_records, std_masks)

    ranks_v2 = sorted(v2_comp.keys())
    ranks_std = sorted(std_comp.keys())

    print(f"\n  V2  warm steps: {v2_steps}  |  STD warm steps: {std_steps}")
    print(f"  V2  ranks: {ranks_v2}        |  STD ranks: {ranks_std}")

    # ═══════════════════════════════════════════════════════════════
    # SECTION 1: Per-rank compute load distribution
    # ═══════════════════════════════════════════════════════════════
    bw = args.bar_width
    print()
    print("=" * 80)
    print("  SECTION 1 — PER-RANK COMPUTE LOAD DISTRIBUTION")
    print("=" * 80)

    for label, comp_data, total_data in [
        ("V2  (Balanced)", v2_comp, v2_total),
        ("STD (Uniform)", std_comp, std_total),
    ]:
        ranks = sorted(comp_data.keys())
        all_comps = np.concatenate([comp_data[r] for r in ranks])
        gmin, gmax = np.min(all_comps), np.max(all_comps)
        print(f"\n  ┌─ {label} ─{'─' * (68 - len(label))}")
        print(f"  │ {'Rank':>5} │ {'mean':>8}  {'median':>8}  {'std':>8}  "
              f"{'min':>8}  {'max':>8} │ {'Distribution':^{bw}}")
        print(f"  │ {'─'*5}─┼─{'─'*8}──{'─'*8}──{'─'*8}──{'─'*8}──{'─'*8}─┼─{'─'*bw}")

        for r in ranks:
            c = comp_data[r]
            s = f"  │ {r:5d} │ {np.mean(c):8.1f}  {np.median(c):8.1f}  {np.std(c):8.1f}  " \
                f"{np.min(c):8.1f}  {np.max(c):8.1f} │ {sparkline(c, bw, gmin, gmax)}"
            print(s)

        # Rank comparison
        means = [np.mean(comp_data[r]) for r in ranks]
        imb = max(means) / min(means) if min(means) > 0 else float("inf")
        max_diff = max(means) - min(means)
        max_diff_pct = max_diff / np.mean(means) * 100
        print(f"  │ {'─'*5}─┴─{'─'*8}──{'─'*8}──{'─'*8}──{'─'*8}──{'─'*8}─┴─{'─'*bw}")
        print(f"  │  Imbalance: {imb:.4f}x   max diff: {max_diff:.1f} ms ({max_diff_pct:.1f}% of mean)")

    # ═══════════════════════════════════════════════════════════════
    # SECTION 2: Per-step imbalance trend
    # ═══════════════════════════════════════════════════════════════
    print()
    print("=" * 80)
    print("  SECTION 2 — PER-STEP COMPUTE DELTA  (|rank0 − rank1|)")
    print("              Ｌower = better load balance")
    print("=" * 80)

    # Per-step absolute delta
    v2_delta = np.abs(v2_comp[ranks_v2[0]] - v2_comp[ranks_v2[1]])
    std_delta = np.abs(std_comp[ranks_std[0]] - std_comp[ranks_std[1]])
    n = min(len(v2_delta), len(std_delta))
    v2_d = v2_delta[:n]
    std_d = std_delta[:n]

    max_d = max(np.max(v2_d), np.max(std_d))
    bar_w = 35

    print(f"\n  Step-by-step |rank0 compute − rank1 compute| (ms)")
    print(f"  {'Step':>4} │ {'V2 (Balanced)':^{bar_w+12}} │ {'STD (Uniform)':^{bar_w+12}}")
    print(f"  {'─'*4}─┼─{'─'*(bar_w+12)}─┼─{'─'*(bar_w+12)}")
    for i in range(n):
        bv = hbar(v2_d[i], max_d, bar_w)
        bs = hbar(std_d[i], max_d, bar_w)
        marker_v2 = " ←" if v2_d[i] > 20 else ""
        marker_std = " ←" if std_d[i] > 20 else ""
        print(f"  {i:4d} │ {bv} {v2_d[i]:5.1f}{marker_v2} │ {bs} {std_d[i]:5.1f}{marker_std}")

    print(f"  {'─'*4}─┴─{'─'*(bar_w+12)}─┴─{'─'*(bar_w+12)}")
    v2_mean_d = np.mean(v2_d)
    std_mean_d = np.mean(std_d)
    v2_lt = int(np.sum(v2_d < std_d))
    std_lt = int(np.sum(std_d < v2_d))
    print(f"  Mean delta:  V2={v2_mean_d:.1f}ms   STD={std_mean_d:.1f}ms")
    print(f"  V2  tighter: {v2_lt}/{n} steps ({v2_lt/n*100:.0f}%)  │  "
          f"STD tighter: {std_lt}/{n} steps ({std_lt/n*100:.0f}%)")
    if v2_mean_d < std_mean_d:
        print(f"  >>> V2 compute load is {(1-v2_mean_d/std_mean_d)*100:.0f}% more balanced on average")
    else:
        print(f"  >>> STD compute load is {(1-std_mean_d/v2_mean_d)*100:.0f}% more balanced on average")

    # Also compute per-step compute imbalance ratio
    v2_imb = compute_imbalance(v2_comp)
    std_imb = compute_imbalance(std_comp)
    v2_imb_n = v2_imb[:n]
    std_imb_n = std_imb[:n]

    # ═══════════════════════════════════════════════════════════════
    # SECTION 3: Total step time comparison
    # ═══════════════════════════════════════════════════════════════
    print()
    print("=" * 80)
    print("  SECTION 3 — TOTAL STEP TIME (all layers aggregated)")
    print("=" * 80)

    # Average total step time across ranks
    v2_step_totals = np.mean([v2_total[r] for r in ranks_v2], axis=0)
    std_step_totals = np.mean([std_total[r] for r in ranks_std], axis=0)

    n_t = min(len(v2_step_totals), len(std_step_totals))
    v2_step_totals = v2_step_totals[:n_t]
    std_step_totals = std_step_totals[:n_t]

    v2_mean_total = np.mean(v2_step_totals)
    std_mean_total = np.mean(std_step_totals)
    delta = v2_mean_total - std_mean_total
    delta_pct = delta / std_mean_total * 100

    print(f"\n  {'':>20} │ {'mean':>10} {'median':>10} {'min':>10} {'max':>10}")
    print(f"  {'─'*20}─┼─{'─'*10}─{'─'*10}─{'─'*10}─{'─'*10}")
    print(f"  {'V2  step total (ms)':>20} │ {np.mean(v2_step_totals):10.1f} "
          f"{np.median(v2_step_totals):10.1f} {np.min(v2_step_totals):10.1f} "
          f"{np.max(v2_step_totals):10.1f}")
    print(f"  {'STD step total (ms)':>20} │ {np.mean(std_step_totals):10.1f} "
          f"{np.median(std_step_totals):10.1f} {np.min(std_step_totals):10.1f} "
          f"{np.max(std_step_totals):10.1f}")
    print(f"  {'─'*20}─┼─{'─'*10}─{'─'*10}─{'─'*10}─{'─'*10}")
    print(f"  {'V2 overhead':>20} │ {delta:+10.1f} ms ({delta_pct:+.1f}%)")

    # Per-layer estimate
    print(f"\n  Per-layer estimate (÷60 layers):")
    print(f"  V2:  {v2_mean_total/60:.1f} ms/layer")
    print(f"  STD: {std_mean_total/60:.1f} ms/layer")
    print(f"  Δ:   {delta/60:+.1f} ms/layer")

    # ═══════════════════════════════════════════════════════════════
    # SECTION 4: Communication vs Compute breakdown
    # ═══════════════════════════════════════════════════════════════
    print()
    print("=" * 80)
    print("  SECTION 4 — COMMUNICATION vs COMPUTE BREAKDOWN")
    print("=" * 80)

    # V2: a2a1 + a2a2 = total communication
    # STD: a2a_fwd + rev = total communication
    v2_all = defaultdict(list)
    std_all = defaultdict(list)
    for rank, recs in v2_records.items():
        for i, r in enumerate(recs):
            if v2_masks.get(rank, np.ones(len(recs), dtype=bool))[i]:
                v2_all["a2a1"].append(r.get("a2a1", 0))
                v2_all["a2a2"].append(r.get("a2a2", 0))
                v2_all["kms"].append(r.get("kms", 0))
                v2_all["comp"].append(r["comp"])
                v2_all["rev"].append(r.get("rev", 0))
                v2_all["total"].append(r["total"])
    for rank, recs in std_records.items():
        for i, r in enumerate(recs):
            if std_masks.get(rank, np.ones(len(recs), dtype=bool))[i]:
                std_all["a2a_fwd"].append(r.get("a2a_fwd", 0))
                std_all["kms"].append(r.get("kms", 0))
                std_all["comp"].append(r["comp"])
                std_all["rev"].append(r.get("rev", 0))
                std_all["total"].append(r["total"])

    def pct(arr, total_arr):
        return np.mean(arr) / np.mean(total_arr) * 100

    v2_mean = np.mean(v2_all["total"])
    std_mean = np.mean(std_all["total"])

    print(f"\n  {'Component':>18} │ {'V2  (Balanced)':>25} │ {'STD (Uniform)':>25}")
    print(f"  {'─'*18}─┼─{'─'*25}─┼─{'─'*25}")
    print(f"  {'all-to-all (fwd)':>18} │ {np.mean(v2_all['a2a1']):7.1f} ms ({pct(v2_all['a2a1'], v2_all['total']):5.1f}%)   "
          f"       │ {np.mean(std_all['a2a_fwd']):7.1f} ms ({pct(std_all['a2a_fwd'], std_all['total']):5.1f}%)")
    if v2_all["a2a2"]:
        print(f"  {'all-to-all (bal)':>18} │ {np.mean(v2_all['a2a2']):7.1f} ms ({pct(v2_all['a2a2'], v2_all['total']):5.1f}%)   "
              f"       │ {'—':>25}")
    print(f"  {'k-means':>18} │ {np.mean(v2_all['kms']):7.1f} ms ({pct(v2_all['kms'], v2_all['total']):5.1f}%)   "
          f"       │ {np.mean(std_all['kms']):7.1f} ms ({pct(std_all['kms'], std_all['total']):5.1f}%)")
    print(f"  {'compute (attn)':>18} │ {np.mean(v2_all['comp']):7.1f} ms ({pct(v2_all['comp'], v2_all['total']):5.1f}%)   "
          f"       │ {np.mean(std_all['comp']):7.1f} ms ({pct(std_all['comp'], std_all['total']):5.1f}%)")
    print(f"  {'reverse a2a':>18} │ {np.mean(v2_all['rev']):7.1f} ms ({pct(v2_all['rev'], v2_all['total']):5.1f}%)   "
          f"       │ {np.mean(std_all['rev']):7.1f} ms ({pct(std_all['rev'], std_all['total']):5.1f}%)")
    print(f"  {'─'*18}─┼─{'─'*25}─┼─{'─'*25}")
    print(f"  {'TOTAL':>18} │ {v2_mean:7.1f} ms                 │ {std_mean:7.1f} ms")

    # ═══════════════════════════════════════════════════════════════
    # SECTION 5: Cold start comparison
    # ═══════════════════════════════════════════════════════════════
    print()
    print("=" * 80)
    print("  SECTION 5 — COLD START (FIRST STEP)")
    print("=" * 80)

    for label, records, masks in [("V2", v2_records, v2_masks), ("STD", std_records, std_masks)]:
        for rank in sorted(records.keys()):
            recs = records[rank]
            m = masks.get(rank, np.zeros(len(recs), dtype=bool))
            cold = [r for i, r in enumerate(recs) if not m[i]]
            if cold:
                r = cold[0]
                print(f"  {label} rank{rank} ts={r['ts']}: comp={r['comp']:.1f}ms  total={r['total']:.1f}ms")

    # ═══════════════════════════════════════════════════════════════
    # SECTION 6: Efficiency scorecard
    # ═══════════════════════════════════════════════════════════════
    print()
    print("=" * 80)
    print("  SECTION 6 — EFFICIENCY SCORECARD")
    print("=" * 80)

    # Compute "efficiency": useful compute / total time
    v2_comp_total = np.mean(v2_all["comp"])
    std_comp_total = np.mean(std_all["comp"])
    v2_eff = v2_comp_total / v2_mean * 100
    std_eff = std_comp_total / std_mean * 100

    print(f"\n  {'':>25} │ {'V2  (Balanced)':>15} │ {'STD (Uniform)':>15}")
    print(f"  {'─'*25}─┼─{'─'*15}─┼─{'─'*15}")
    print(f"  {'Compute efficiency':>25} │ {v2_eff:>14.1f}% │ {std_eff:>14.1f}%")
    print(f"  {'  (= compute/total)':>25} │ {'':>15} │ {'':>15}")
    print(f"  {'Comm overhead':>25} │ {100-v2_eff:>14.1f}% │ {100-std_eff:>14.1f}%")

    v2_imb_m = np.mean(v2_imb_n)
    std_imb_m = np.mean(std_imb_n)
    print(f"  {'Compute imbalance':>25} │ {v2_imb_m:>14.4f}x │ {std_imb_m:>14.4f}x")

    # Relative score (lower = better for imbalance, higher = better for efficiency)
    print(f"\n  ── Overall ──")
    print(f"  STD is {delta_pct:+.0f}% faster per step than V2")
    if std_imb_m < v2_imb_m:
        print(f"  STD has {v2_imb_m/std_imb_m - 1:.0%} better compute balance than V2")
    else:
        print(f"  V2  has {std_imb_m/v2_imb_m - 1:.0%} better compute balance than STD")

    print()
    print("=" * 80)


if __name__ == "__main__":
    main()
