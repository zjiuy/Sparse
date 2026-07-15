#!/usr/bin/env python3
"""Analyze V2 vs Standard sparse ulysses timing from log files."""
import re
import sys
import numpy as np

def parse_v2(path):
    data = {'a2a1': [], 'kms': [], 'a2a2': [], 'comp': [], 'rev': [], 'total': [], 'ts': []}
    with open(path) as f:
        for line in f:
            m = re.search(
                r'ts=(\d+).*?a2a1=([\d.]+).*?kms=([\d.]+).*?a2a2=([\d.]+).*?comp=([\d.]+).*?rev=([\d.]+).*?total=([\d.]+)',
                line)
            if m:
                data['ts'].append(int(m.group(1)))
                data['a2a1'].append(float(m.group(2)))
                data['kms'].append(float(m.group(3)))
                data['a2a2'].append(float(m.group(4)))
                data['comp'].append(float(m.group(5)))
                data['rev'].append(float(m.group(6)))
                data['total'].append(float(m.group(7)))
    return {k: np.array(v) for k, v in data.items()}

def parse_std(path):
    data = {'a2a_fwd': [], 'kms': [], 'comp': [], 'rev': [], 'total': [], 'ts': []}
    with open(path) as f:
        for line in f:
            m = re.search(
                r'ts=(\d+).*?a2a_fwd=([\d.]+).*?kms=([\d.]+).*?comp=([\d.]+).*?rev=([\d.]+).*?total=([\d.]+)',
                line)
            if m:
                data['ts'].append(int(m.group(1)))
                data['a2a_fwd'].append(float(m.group(2)))
                data['kms'].append(float(m.group(3)))
                data['comp'].append(float(m.group(4)))
                data['rev'].append(float(m.group(5)))
                data['total'].append(float(m.group(6)))
    return {k: np.array(v) for k, v in data.items()}

# Load data from both ranks
v2_r0 = parse_v2('log/step_v2_rank0.log')
v2_r1 = parse_v2('log/step_v2_rank1.log')
std_r0 = parse_std('log/step_std_rank0.log')
std_r1 = parse_std('log/step_std_rank1.log')

# Combine ranks
v2 = {}
for k in ['a2a1', 'kms', 'a2a2', 'comp', 'rev', 'total']:
    v2[k] = np.concatenate([v2_r0[k], v2_r1[k]])

std = {}
for k in ['a2a_fwd', 'kms', 'comp', 'rev', 'total']:
    std[k] = np.concatenate([std_r0[k], std_r1[k]])

# --- Cold vs Warm ---
print('=' * 85)
print('  1. COLD START (First Step) - CUDA kernel compilation dominates')
print('=' * 85)
print(f'  V2  rank0  ts={v2_r0["ts"][0]:>4}:  total={v2_r0["total"][0]:8.1f}ms  '
      f'a2a1={v2_r0["a2a1"][0]:7.1f}  kms={v2_r0["kms"][0]:7.1f}  '
      f'a2a2={v2_r0["a2a2"][0]:6.1f}  comp={v2_r0["comp"][0]:6.1f}  rev={v2_r0["rev"][0]:6.1f}')
print(f'  V2  rank1  ts={v2_r1["ts"][0]:>4}:  total={v2_r1["total"][0]:8.1f}ms  '
      f'a2a1={v2_r1["a2a1"][0]:7.1f}  kms={v2_r1["kms"][0]:7.1f}  '
      f'a2a2={v2_r1["a2a2"][0]:6.1f}  comp={v2_r1["comp"][0]:6.1f}  rev={v2_r1["rev"][0]:6.1f}')
print(f'  STD rank0  ts={std_r0["ts"][0]:>4}:  total={std_r0["total"][0]:8.1f}ms  '
      f'a2a_fwd={std_r0["a2a_fwd"][0]:6.1f}  kms={std_r0["kms"][0]:7.1f}  '
      f'comp={std_r0["comp"][0]:6.1f}  rev={std_r0["rev"][0]:6.1f}')
print(f'  STD rank1  ts={std_r1["ts"][0]:>4}:  total={std_r1["total"][0]:8.1f}ms  '
      f'a2a_fwd={std_r1["a2a_fwd"][0]:6.1f}  kms={std_r1["kms"][0]:7.1f}  '
      f'comp={std_r1["comp"][0]:6.1f}  rev={std_r1["rev"][0]:6.1f}')
# 2nd iteration cold starts
for label, d in [('STD rank0', std_r0), ('STD rank1', std_r1)]:
    cold_mask = d['total'] > 5000
    cold_idx = np.where(cold_mask)[0]
    for i in cold_idx:
        print(f'  {label}  ts={d["ts"][i]:>4}:  total={d["total"][i]:8.1f}ms  (cold start #{i})')

# Warm mask: exclude cold starts
v2_warm_mask = v2['total'] < 5000
std_warm_mask = std['total'] < 5000

v2w = {k: v2[k][v2_warm_mask] for k in v2}
stdw = {k: std[k][std_warm_mask] for k in std}

print(f'\n  V2  warm steps: {len(v2w["total"])}  |  STD warm steps: {len(stdw["total"])}')

# --- Main Comparison ---
print()
print('=' * 85)
print('  2. STEADY-STATE PER-STEP COMPARISON (all 60 layers aggregated, warm only)')
print('=' * 85)
print(f'  {"Component":>20} | {"Standard (ms)":>30} | {"V2 (ms)":>30} | {"Delta":>10} | {"Change":>8}')
print(f'  {"":>20} | {"mean":>8} {"median":>8} {"std":>8} | {"mean":>8} {"median":>8} {"std":>8} | {"(ms)":>8} |')
print(f'  {"─"*20}─┼─{"─"*30}─┼─{"─"*30}─┼─{"─"*10}─┼─{"─"*8}')

v2_comm = v2w['a2a1'] + v2w['a2a2']

comparisons = [
    ('all-to-all (fwd)', stdw['a2a_fwd'], v2_comm, True),
    ('  a2a1 (probe)', None, v2w['a2a1'], False),
    ('  a2a2 (balanced)', None, v2w['a2a2'], False),
    ('k-means', stdw['kms'], v2w['kms'], True),
    ('compute (attn)', stdw['comp'], v2w['comp'], True),
    ('reverse a2a', stdw['rev'], v2w['rev'], True),
    ('', None, None, False),
    ('** TOTAL **', stdw['total'], v2w['total'], True),
]

for label, s_arr, v_arr, is_main in comparisons:
    if not label:
        print()
        continue
    if s_arr is not None:
        sm, smd, ss = np.mean(s_arr), np.median(s_arr), np.std(s_arr)
        delta = np.mean(v_arr) - sm
        dpct = delta / sm * 100
        print(f'  {label:>20} | {sm:8.1f} {smd:8.1f} {ss:8.1f} | ', end='')
    else:
        print(f'  {label:>20} | {"─":>8} {"─":>8} {"─":>8} | ', end='')
        delta = 0
        dpct = 0
    vm, vmd, vs = np.mean(v_arr), np.median(v_arr), np.std(v_arr)
    print(f'{vm:8.1f} {vmd:8.1f} {vs:8.1f} | {delta:+8.1f} | {dpct:+7.1f}%')

# --- Per-layer ---
print()
print('=' * 85)
print('  3. PER-LAYER BREAKDOWN (divide by 60 layers, warm only)')
print('=' * 85)
print(f'  {"Component":>20} | {"Standard":>10} | {"V2":>10} | {"Delta":>10} | {"Change":>8}')
print(f'  {"─"*20}─┼─{"─"*10}─┼─{"─"*10}─┼─{"─"*10}─┼─{"─"*8}')

for label, s_arr, v_arr, is_main in comparisons:
    if not label:
        print()
        continue
    if s_arr is not None:
        sm = np.mean(s_arr) / 60
        vm = np.mean(v_arr) / 60
        delta = vm - sm
        dpct = delta / sm * 100 if sm > 0 else 0
        print(f'  {label:>20} | {sm:8.2f}ms | {vm:8.2f}ms | {delta:+8.2f}ms | {dpct:+7.1f}%')

# --- Composition ---
print()
print('=' * 85)
print('  4. TIME COMPOSITION (% of total step time)')
print('=' * 85)

v2_total_mean = np.mean(v2w['total'])
std_total_mean = np.mean(stdw['total'])

print(f'  {"V2 (total=" + str(round(v2_total_mean)) + "ms)":>40}    {"STD (total=" + str(round(std_total_mean)) + "ms)":>40}')
print(f'  {"─"*40}    {"─"*40}')
v2_parts = [('a2a1 (probe)', v2w['a2a1']), ('a2a2 (balanced)', v2w['a2a2']),
            ('k-means', v2w['kms']), ('compute (attn)', v2w['comp']), ('reverse a2a', v2w['rev'])]
std_parts = [('a2a_fwd (single)', stdw['a2a_fwd']), ('k-means', stdw['kms']),
             ('compute (attn)', stdw['comp']), ('reverse a2a', stdw['rev'])]

for i in range(max(len(v2_parts), len(std_parts))):
    v2_str = ''
    std_str = ''
    if i < len(v2_parts):
        name, arr = v2_parts[i]
        pct = np.mean(arr) / v2_total_mean * 100
        v2_str = f'{name:>20}: {np.mean(arr):6.1f}ms ({pct:5.1f}%)'
    if i < len(std_parts):
        name, arr = std_parts[i]
        pct = np.mean(arr) / std_total_mean * 100
        std_str = f'{name:>20}: {np.mean(arr):6.1f}ms ({pct:5.1f}%)'
    print(f'  {v2_str:>40}    {std_str:>40}')

# --- Rank Load Balance ---
print()
print('=' * 85)
print('  5. RANK LOAD BALANCE (warm only)')
print('=' * 85)

v2_r0_warm = v2_r0['total'] < 5000
v2_r1_warm = v2_r1['total'] < 5000
std_r0_warm = std_r0['total'] < 5000
std_r1_warm = std_r1['total'] < 5000

for label, r0_d, r1_d, r0_key, r1_key, r0_m, r1_m in [
    ('V2  compute', v2_r0, v2_r1, 'comp', 'comp', v2_r0_warm, v2_r1_warm),
    ('STD compute', std_r0, std_r1, 'comp', 'comp', std_r0_warm, std_r1_warm),
    ('V2  total', v2_r0, v2_r1, 'total', 'total', v2_r0_warm, v2_r1_warm),
    ('STD total', std_r0, std_r1, 'total', 'total', std_r0_warm, std_r1_warm),
    ('V2  a2a1', v2_r0, v2_r1, 'a2a1', 'a2a1', v2_r0_warm, v2_r1_warm),
    ('V2  a2a2', v2_r0, v2_r1, 'a2a2', 'a2a2', v2_r0_warm, v2_r1_warm),
]:
    r0v = np.mean(r0_d[r0_key][r0_m])
    r1v = np.mean(r1_d[r1_key][r1_m])
    ratio = max(r0v, r1v) / min(r0v, r1v)
    diff_pct = abs(r0v - r1v) / max(r0v, r1v) * 100
    print(f'  {label:>12}: rank0={r0v:7.1f} ms  rank1={r1v:7.1f} ms  '
          f'imbalance={ratio:.4f}x  (diff={diff_pct:.1f}%)')

# --- Overhead breakdown ---
print()
print('=' * 85)
print('  6. OVERHEAD BREAKDOWN: Why V2 is ~27% slower than STD')
print('=' * 85)
v2_total_warm_mean = np.mean(v2w['total'])
std_total_warm_mean = np.mean(stdw['total'])
overhead_total = v2_total_warm_mean - std_total_warm_mean
print(f'  STD total (warm):          {std_total_warm_mean:8.1f} ms  (baseline)')
print(f'  V2  total (warm):          {v2_total_warm_mean:8.1f} ms')
print(f'  Absolute overhead:         {overhead_total:+8.1f} ms  ({overhead_total/std_total_warm_mean*100:+.1f}%)')
print()
a2a_overhead = np.mean(v2_comm) - np.mean(stdw['a2a_fwd'])
rev_overhead = np.mean(v2w['rev']) - np.mean(stdw['rev'])
kms_diff = np.mean(v2w['kms']) - np.mean(stdw['kms'])
comp_diff = np.mean(v2w['comp']) - np.mean(stdw['comp'])
print(f'  Overhead source:')
print(f'    + Dual a2a (probe+balanced vs single): {a2a_overhead:+7.1f} ms  ({a2a_overhead/overhead_total*100:5.1f}% of overhead)')
print(f'    + Reverse a2a (uneven gather):          {rev_overhead:+7.1f} ms  ({rev_overhead/overhead_total*100:5.1f}% of overhead)')
print(f'    + K-means diff:                          {kms_diff:+7.1f} ms  ({kms_diff/overhead_total*100:5.1f}% of overhead)')
print(f'    + Compute diff:                          {comp_diff:+7.1f} ms  ({comp_diff/overhead_total*100:5.1f}% of overhead)')
print(f'    ─────────────────────────────────────────────')
print(f'    = Total overhead:                        {a2a_overhead+rev_overhead+kms_diff+comp_diff:+7.1f} ms')

print()
print('=' * 85)
print('  7. KEY FINDINGS')
print('=' * 85)
print(f'''
  A. V2 is consistently ~27% slower than Standard in steady state
     ({std_total_warm_mean:.0f}ms -> {v2_total_warm_mean:.0f}ms, +{overhead_total:.0f}ms per denoising step).

  B. ROOT CAUSE: The dual all-to-all communication pattern.
     - STD uses 1 all-to-all (fwd): ~{np.mean(stdw["a2a_fwd"]):.0f}ms
     - V2 uses 2 all-to-all (a2a1+a2a2): ~{np.mean(v2_comm):.0f}ms
     - Communication overhead alone: +{a2a_overhead:.0f}ms ({a2a_overhead/overhead_total*100:.0f}% of total overhead)

  C. a2a2 (balanced redistribute) is the single most expensive new operation:
     - ~{np.mean(v2w["a2a2"]):.0f}ms per step ({np.mean(v2w["a2a2"])/v2_total_mean*100:.0f}% of V2 step time)
     - This is the "smart" redistribution that moves heads between ranks
       for load-balanced compute. But the load was already balanced in STD.

  D. Compute time is NEARLY IDENTICAL between V2 and STD:
     - STD compute: {np.mean(stdw["comp"]):.0f}ms vs V2 compute: {np.mean(v2w["comp"]):.0f}ms
     - This means V2's load-balancing redistribution (a2a2) is NOT reducing
       compute time — the workload is already naturally balanced with uniform
       head distribution for this model/video.

  E. Reverse a2a is also slightly more expensive in V2:
     - STD rev: {np.mean(stdw["rev"]):.0f}ms vs V2 rev: {np.mean(v2w["rev"]):.0f}ms (+{rev_overhead:.0f}ms)
     - Likely because the balanced head distribution creates uneven gather patterns.

  F. K-Means time is identical (~{np.mean(stdw["kms"]):.0f}ms), confirming no regression there.

  G. V2's a2a2 overhead ({np.mean(v2w["a2a2"]):.0f}ms) is wasted if the workload is already
     balanced across ranks. The benefit of load-balancing only materializes when
     sparsity patterns vary significantly across attention heads.
''')
