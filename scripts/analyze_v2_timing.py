#!/usr/bin/env python3
"""
Analyze V2 timing logs to compare fused vs no-fusion performance.

Usage:
    python scripts/analyze_v2_timing.py log_v2_fused.txt log_v2_nofusion.txt
"""
import re
import sys
import numpy as np

PAT = re.compile(
    r"\[SU-v2\] step=\s*\d+ L=\s*\d+ heads=\s*\d+ "
    r"a2a1=\s*([\d.]+) kms=\s*([\d.]+) a2a2=\s*([\d.]+) "
    r"comp=\s*([\d.]+) rev=\s*([\d.]+) \(ms\)"
)

def parse_log(path):
    data = {"a2a1": [], "kmeans": [], "a2a2": [], "compute": [], "rev": [], "total": []}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = PAT.search(line)
            if m:
                a2a1 = float(m.group(1))
                kms  = float(m.group(2))
                a2a2 = float(m.group(3))
                comp = float(m.group(4))
                rev  = float(m.group(5))
                data["a2a1"].append(a2a1)
                data["kmeans"].append(kms)
                data["a2a2"].append(a2a2)
                data["compute"].append(comp)
                data["rev"].append(rev)
                data["total"].append(a2a1 + kms + a2a2 + comp + rev)
    return {k: np.array(v) for k, v in data.items()}

def stats(arr):
    return np.mean(arr), np.median(arr), np.std(arr), np.min(arr), np.max(arr)

def main():
    fused = parse_log(sys.argv[1])
    nofus = parse_log(sys.argv[2])

    print(f"{'='*75}")
    print(f"  V2 NCCL Fusion: Before vs After")
    print(f"  fused: {len(fused['total'])} records | no-fusion: {len(nofus['total'])} records")
    print(f"{'='*75}")
    print()
    print(f"  {'metric':>10} │ {'no-fusion (ms)':^35} │ {'fused (ms)':^35} │ {'Δ%':>7}")
    print(f"  {'':>10} │ {'mean':>7} {'median':>7} {'p99':>7} {'max':>7} │ {'mean':>7} {'median':>7} {'p99':>7} {'max':>7} │")
    print(f"  {'─'*10}─┼─{'─'*35}─┼─{'─'*35}─┼─{'─'*7}")

    for key, label in [("a2a1", "① a2a1"), ("kmeans", "② kmeans"),
                        ("a2a2", "④ a2a2"), ("compute", "⑤ compute"),
                        ("rev", "⑥ rev"), ("total", "total")]:
        n_mean, n_med, n_std, n_min, n_max = stats(nofus[key])
        f_mean, f_med, f_std, f_min, f_max = stats(fused[key])

        # Exclude first-step cold-start outliers (>100ms) from mean for fair comparison
        n_warm = nofus[key][nofus[key] < 100]
        f_warm = fused[key][fused[key] < 100]
        n_wm = np.mean(n_warm) if len(n_warm) > 0 else n_mean
        f_wm = np.mean(f_warm) if len(f_warm) > 0 else f_mean

        n_p99 = np.percentile(nofus[key], 99)
        f_p99 = np.percentile(fused[key], 99)

        delta = (f_mean - n_mean) / n_mean * 100 if n_mean > 0 else 0

        print(f"  {label:>10} │ {n_mean:7.2f} {n_med:7.2f} {n_p99:7.2f} {n_max:7.2f} │ "
              f"{f_mean:7.2f} {f_med:7.2f} {f_p99:7.2f} {f_max:7.2f} │ {delta:+6.1f}%")

    print()
    print(f"  ── Warm-only (excl. cold-start >100ms) ──")
    print(f"  {'metric':>10} │ {'no-fusion mean':>14} │ {'fused mean':>14} │ {'Δ%':>7}")
    print(f"  {'─'*10}─┼─{'─'*14}─┼─{'─'*14}─┼─{'─'*7}")
    for key, label in [("a2a1", "① a2a1"), ("a2a2", "④ a2a2"), ("total", "total")]:
        n_warm = nofus[key][nofus[key] < 100]
        f_warm = fused[key][fused[key] < 100]
        n_wm = np.mean(n_warm)
        f_wm = np.mean(f_warm)
        delta = (f_wm - n_wm) / n_wm * 100 if n_wm > 0 else 0
        print(f"  {label:>10} │ {n_wm:14.2f} │ {f_wm:14.2f} │ {delta:+6.1f}%")

    # NCCL calls per step comparison
    print()
    print(f"  ── NCCL call count per attention layer ──")
    print(f"  {'':>10} │ {'no-fusion':>12} │ {'fused':>12}")
    print(f"  {'─'*10}─┼─{'─'*12}─┼─{'─'*12}")
    print(f"  {'all_to_all':>10} │ {11:12d} │ {4:12d}")
    print(f"  {'all_gather':>10} │ {8:12d} │ {3:12d}")
    print(f"  {'total NCCL':>10} │ {19:12d} │ {7:12d}")
    print()
    print(f"{'='*75}")

if __name__ == "__main__":
    main()
