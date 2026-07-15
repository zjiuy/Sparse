#!/usr/bin/env python3
"""Compare per-step compute load across ranks for V2 vs Standard."""
import re
import sys
import numpy as np
# Fix Windows GBK encoding issue
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

def parse_v2(path):
    data = {'ts': [], 'comp': [], 'total': [], 'a2a1': [], 'a2a2': [], 'rev': []}
    with open(path) as f:
        for line in f:
            m = re.search(r'ts=(\d+).*?a2a1=([\d.]+).*?kms=([\d.]+).*?a2a2=([\d.]+).*?comp=([\d.]+).*?rev=([\d.]+).*?total=([\d.]+)', line)
            if m:
                data['ts'].append(int(m.group(1)))
                data['a2a1'].append(float(m.group(2)))
                data['a2a2'].append(float(m.group(4)))
                data['comp'].append(float(m.group(5)))
                data['rev'].append(float(m.group(6)))
                data['total'].append(float(m.group(7)))
    return data

def parse_std(path):
    data = {'ts': [], 'comp': [], 'total': [], 'a2a_fwd': [], 'rev': []}
    with open(path) as f:
        for line in f:
            m = re.search(r'ts=(\d+).*?a2a_fwd=([\d.]+).*?kms=([\d.]+).*?comp=([\d.]+).*?rev=([\d.]+).*?total=([\d.]+)', line)
            if m:
                data['ts'].append(int(m.group(1)))
                data['a2a_fwd'].append(float(m.group(2)))
                data['comp'].append(float(m.group(4)))
                data['rev'].append(float(m.group(5)))
                data['total'].append(float(m.group(6)))
    return data

v2_r0 = parse_v2('log/step_v2_rank0.log')
v2_r1 = parse_v2('log/step_v2_rank1.log')
std_r0 = parse_std('log/step_std_rank0.log')
std_r1 = parse_std('log/step_std_rank1.log')

print('=' * 95)
print('  PER-STEP COMPUTE LOAD: RANK0 vs RANK1')
print('=' * 95)

# ── V2 ──
print()
print('  ┌──────────────────────────────────────────────────────────────────────────────┐')
print('  │  V2 - Balanced Ulysses                                                        │')
print('  └──────────────────────────────────────────────────────────────────────────────┘')
print(f'  {"Step":>4}  {"ts":>5} │ {"R0 comp":>8}  {"R1 comp":>8} │ {"Diff":>8}  {"Diff%":>7} │ {"R0 total":>8}  {"R1 total":>8} │ {"R0/R1":>7} │ Note')
print(f'  {"─"*4}  {"─"*5}─┼─{"─"*8}──{"─"*8}─┼─{"─"*8}──{"─"*7}─┼─{"─"*8}──{"─"*8}─┼─{"─"*7}─┼─{"─"*20}')

v2_comp_diffs = []
v2_total_diffs = []
for i in range(len(v2_r0['ts'])):
    ts = v2_r0['ts'][i]
    c0, c1 = v2_r0['comp'][i], v2_r1['comp'][i]
    t0, t1 = v2_r0['total'][i], v2_r1['total'][i]
    diff = abs(c0 - c1)
    diff_pct = diff / max(c0, c1) * 100
    ratio = max(t0, t1) / min(t0, t1)
    is_cold = t0 > 5000 or t1 > 5000
    note = ''
    if is_cold:
        note = '*** COLD START ***'
    elif diff > 50:
        note = '!! R0>>R1' if c0 > c1 else '!! R1>>R0'
    elif diff_pct < 1.0:
        note = 'OK near-perfect'
    else:
        note = ''
    print(f'  {i:>4}  {ts:>5} │ {c0:8.1f}  {c1:8.1f} │ {diff:8.1f}  {diff_pct:6.1f}% │ {t0:8.1f}  {t1:8.1f} │ {ratio:6.4f}x │ {note}')
    if not is_cold:
        v2_comp_diffs.append(diff_pct)
        v2_total_diffs.append(abs(t0 - t1) / max(t0, t1) * 100)

# ── STD ──
print()
print('  ┌──────────────────────────────────────────────────────────────────────────────┐')
print('  │  STD - Uniform Ulysses                                                        │')
print('  └──────────────────────────────────────────────────────────────────────────────┘')
print(f'  {"Step":>4}  {"ts":>5} │ {"R0 comp":>8}  {"R1 comp":>8} │ {"Diff":>8}  {"Diff%":>7} │ {"R0 total":>8}  {"R1 total":>8} │ {"R0/R1":>7} │ Note')
print(f'  {"─"*4}  {"─"*5}─┼─{"─"*8}──{"─"*8}─┼─{"─"*8}──{"─"*7}─┼─{"─"*8}──{"─"*8}─┼─{"─"*7}─┼─{"─"*20}')

std_comp_diffs = []
std_total_diffs = []
for i in range(len(std_r0['ts'])):
    ts = std_r0['ts'][i]
    c0, c1 = std_r0['comp'][i], std_r1['comp'][i]
    t0, t1 = std_r0['total'][i], std_r1['total'][i]
    diff = abs(c0 - c1)
    diff_pct = diff / max(c0, c1) * 100
    ratio = max(t0, t1) / min(t0, t1)
    is_cold = t0 > 5000 or t1 > 5000
    note = ''
    if is_cold:
        note = '*** COLD START ***'
    elif diff > 50:
        note = '!! R0>>R1' if c0 > c1 else '!! R1>>R0'
    elif diff_pct < 1.0:
        note = 'OK near-perfect'
    else:
        note = ''
    print(f'  {i:>4}  {ts:>5} │ {c0:8.1f}  {c1:8.1f} │ {diff:8.1f}  {diff_pct:6.1f}% │ {t0:8.1f}  {t1:8.1f} │ {ratio:6.4f}x │ {note}')
    if not is_cold:
        std_comp_diffs.append(diff_pct)
        std_total_diffs.append(abs(t0 - t1) / max(t0, t1) * 100)

# ── Summary Statistics ──
print()
print('=' * 95)
print('  SUMMARY: Compute Load Imbalance (warm steps only)')
print('=' * 95)
print()
print(f'  {"Metric":>30} │ {"V2":>15} │ {"STD":>15}')
print(f'  {"─"*30}─┼─{"─"*15}─┼─{"─"*15}')

metrics = [
    ('Compute diff mean (%)', np.mean(v2_comp_diffs), np.mean(std_comp_diffs)),
    ('Compute diff median (%)', np.median(v2_comp_diffs), np.median(std_comp_diffs)),
    ('Compute diff max (%)', np.max(v2_comp_diffs), np.max(std_comp_diffs)),
    ('Compute diff std (%)', np.std(v2_comp_diffs), np.std(std_comp_diffs)),
    ('Total time diff mean (%)', np.mean(v2_total_diffs), np.mean(std_total_diffs)),
]

for name, v2v, stdv in metrics:
    winner = 'V2' if v2v < stdv else 'STD'
    print(f'  {name:>30} │ {v2v:>7.2f}% {"✓" if v2v < stdv else " "}    │ {stdv:>7.2f}% {"✓" if stdv <= v2v else " "}    │ {"← " + winner if abs(v2v - stdv) > 0.01 else ""}')

# ── Trend analysis ──
print()
print('=' * 95)
print('  TREND: Does compute load diverge over denoising steps?')
print('=' * 95)

def trend_analysis(name, r0_ts, r0_comp, r1_comp, r0_total):
    warm_mask = np.array(r0_total) < 5000
    ts_arr = np.array(r0_ts)[warm_mask]
    r0_arr = np.array(r0_comp)[warm_mask]
    r1_arr = np.array(r1_comp)[warm_mask]
    diff_arr = np.abs(r0_arr - r1_arr)
    diff_pct_arr = diff_arr / np.maximum(r0_arr, r1_arr) * 100

    if len(ts_arr) < 3:
        return

    # Correlation: does imbalance grow as timestep decreases?
    corr = np.corrcoef(ts_arr, diff_pct_arr)[0, 1]

    # Linear fit
    from numpy.polynomial import polynomial as P
    x_norm = (ts_arr - ts_arr.min()) / (ts_arr.max() - ts_arr.min())  # 0..1
    coef = np.polyfit(x_norm, diff_pct_arr, 1)
    trend_slope = coef[0]

    print(f'  {name}:')
    print(f'    Timestep range:       {ts_arr.min():.0f} → {ts_arr.max():.0f}')
    print(f'    Imbalance range:      {diff_pct_arr.min():.2f}% → {diff_pct_arr.max():.2f}%')
    print(f'    Correlation (ts,imb): {corr:+.3f}  ({"grows" if corr > 0.3 else "shrinks" if corr < -0.3 else "no trend"})')
    print(f'    Trend slope:          {trend_slope:+.3f}% per normalized-timestep')
    print(f'    Early steps (ts > 800): {np.mean(diff_pct_arr[ts_arr > 800]):.2f}% avg imbalance')
    mid = (ts_arr > 400) & (ts_arr <= 800)
    late = ts_arr <= 400
    if mid.any():
        print(f'    Mid  steps (400-800):  {np.mean(diff_pct_arr[mid]):.2f}% avg imbalance')
    if late.any():
        print(f'    Late steps (ts ≤ 400): {np.mean(diff_pct_arr[late]):.2f}% avg imbalance')

trend_analysis('V2  (Balanced)', v2_r0['ts'], v2_r0['comp'], v2_r1['comp'], v2_r0['total'])
print()
trend_analysis('STD (Uniform)', std_r0['ts'], std_r0['comp'], std_r1['comp'], std_r0['total'])

# ── Per-step data table for quick reference ──
print()
print('=' * 95)
print('  QUICK COMPARISON TABLE')
print('=' * 95)
print(f'  {"ts":>5} │ {"V2 R0":>7}  {"V2 R1":>7}  {"V2 Δ%":>6} │ {"STD R0":>7}  {"STD R1":>7}  {"STD Δ%":>6} │ {"Winner":>8}')
print(f'  {"─"*5}─┼─{"─"*7}──{"─"*7}──{"─"*6}─┼─{"─"*7}──{"─"*7}──{"─"*6}─┼─{"─"*8}')

# Align by timestep
v2_by_ts = {v2_r0['ts'][i]: (v2_r0['comp'][i], v2_r1['comp'][i]) for i in range(len(v2_r0['ts']))}
std_by_ts = {std_r0['ts'][i]: (std_r0['comp'][i], std_r1['comp'][i]) for i in range(len(std_r0['ts']))}

common_ts = sorted(set(v2_by_ts.keys()) & set(std_by_ts.keys()), reverse=True)
for ts in common_ts:
    v2_c0, v2_c1 = v2_by_ts[ts]
    std_c0, std_c1 = std_by_ts[ts]
    v2_diff = abs(v2_c0 - v2_c1) / max(v2_c0, v2_c1) * 100
    std_diff = abs(std_c0 - std_c1) / max(std_c0, std_c1) * 100
    winner = 'V2' if v2_diff < std_diff else 'STD' if std_diff < v2_diff else 'tie'
    # Only print if warm
    v2_t = v2_r0['total'][v2_r0['ts'].index(ts)] if ts in v2_r0['ts'] else 99999
    std_t = std_r0['total'][std_r0['ts'].index(ts)] if ts in std_r0['ts'] else 99999
    if v2_t < 5000 and std_t < 5000:
        print(f'  {ts:>5} │ {v2_c0:7.1f}  {v2_c1:7.1f}  {v2_diff:5.1f}% │ {std_c0:7.1f}  {std_c1:7.1f}  {std_diff:5.1f}% │ {winner:>8}')

# ── Winner count ──
v2_wins = 0
std_wins = 0
for ts in common_ts:
    v2_c0, v2_c1 = v2_by_ts[ts]
    std_c0, std_c1 = std_by_ts[ts]
    v2_diff = abs(v2_c0 - v2_c1) / max(v2_c0, v2_c1) * 100
    std_diff = abs(std_c0 - std_c1) / max(std_c0, std_c1) * 100
    v2_t = v2_r0['total'][v2_r0['ts'].index(ts)]
    std_t = std_r0['total'][std_r0['ts'].index(ts)]
    if v2_t < 5000 and std_t < 5000:
        if v2_diff < std_diff:
            v2_wins += 1
        elif std_diff < v2_diff:
            std_wins += 1

print()
print(f'  V2  more balanced: {v2_wins} steps')
print(f'  STD more balanced: {std_wins} steps')
