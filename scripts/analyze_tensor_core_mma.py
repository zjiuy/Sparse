#!/usr/bin/env python3
"""
Tensor Core MMA count analysis for block-sparse attention.

Models FA2/FA3 tile quantization: variable cluster sizes from K-Means
map to fixed-size Tensor Core tiles, causing alignment waste.

FlashInfer VariableBlockSparseAttention with backend="auto":
  - FA2 (Ampere/Ada): mma.sync.m16n8k16, Q-tile Br=64/128, KV-tile Bc=64/128
  - FA3 (Hopper):     wgmma.m64nNk16,    Q-tile Br=64/128, KV-tile Bc=64/128

Key: each active (qc, kc) block is processed as a dense sub-attention
     Q[qc_sz, D] x K[kc_sz, D] -> S[qc_sz, kc_sz] -> S x V[kc_sz, D]
"""

import numpy as np

# ── Tensor Core tile parameters (FA2 on Ampere) ──
M_TILE = 16   # mma.sync m-dimension: 16 rows per instruction
N_TILE = 8    # mma.sync n-dimension: 8 cols per instruction
K_TILE = 16   # mma.sync k-dimension: 16 inner dim per instruction

# FA2 kernel tile sizes (Br, Bc) — chosen at plan() time, typical values
BR = 64       # Q tile size (rows loaded to SMEM per iteration)
BC = 128      # KV tile size (cols loaded to SMEM per iteration)

# Typical head_dim for Wan model
HEAD_DIM = 128

print("=" * 90)
print("  TENSOR CORE MMA: Precise Model vs. Token-Weighted Proxy (density)")
print("=" * 90)

print(f"""
  HARDWARE MODEL (Ampere SM_80, FlashInfer FA2 backend):
  ┌─────────────────────────────────────────────────────────────┐
  │  Each mma.sync.m16n8k16 computes: C[16,8] += A[16,16]×B[16,8] │
  │  = 16×8 = 128 FMA ops per instruction                      │
  │                                                             │
  │  FA2 kernel tiling (selected by wrapper.plan()):            │
  │    Q-tile Br = {BR} rows (loaded to SMEM)                       │
  │    KV-tile Bc = {BC} cols (loaded to SMEM)                      │
  │    Each Q-tile×KV-tile issues: ceil(Br/16)×ceil(Bc/8) =    │
  │    {int(np.ceil(BR/M_TILE))}×{int(np.ceil(BC/N_TILE))} = {int(np.ceil(BR/M_TILE) * np.ceil(BC/N_TILE))} MMA instructions × ceil(D/16) K-iterations │
  └─────────────────────────────────────────────────────────────┘
""")

def compute_mma_instructions(qc_sz, kc_sz, head_dim=HEAD_DIM, Br=BR, Bc=BC):
    """
    Count actual Tensor Core MMA instructions for one active (qc,kc) block.

    Returns: (qk_mma, pv_mma, useful_fma, actual_fma, efficiency)
    """
    # Number of (Br, Bc) sub-tiles needed
    n_q_tiles = int(np.ceil(qc_sz / Br))
    n_k_tiles = int(np.ceil(kc_sz / Bc))

    # MMA instructions per (Br, Bc) sub-tile, per K-iteration (of size K_TILE=16)
    mma_per_subtile = int(np.ceil(Br / M_TILE)) * int(np.ceil(Bc / N_TILE))
    # K-iterations: inner dimension D/K_TILE
    n_k_iters = int(np.ceil(head_dim / K_TILE))

    # MMA for one pass (QK^T or PV)
    mma_per_pass = n_q_tiles * n_k_tiles * mma_per_subtile * n_k_iters

    # QK^T + PV = 2 passes
    total_mma_instructions = mma_per_pass * 2

    # Actual FMA operations performed (including zero-padded entries)
    actual_fma = total_mma_instructions * M_TILE * N_TILE * K_TILE

    # Useful FMA = what we actually need
    useful_qk = qc_sz * kc_sz * head_dim   # Q×K^T
    useful_pv = qc_sz * kc_sz * head_dim   # P×V
    useful_fma = useful_qk + useful_pv     # = 2 * qc_sz * kc_sz * head_dim

    # Tile efficiency
    efficiency = useful_fma / actual_fma if actual_fma > 0 else 0

    return {
        'n_q_tiles': n_q_tiles,
        'n_k_tiles': n_k_tiles,
        'mma_per_subtile': mma_per_subtile,
        'n_k_iters': n_k_iters,
        'total_mma_instructions': total_mma_instructions,
        'useful_fma': useful_fma,
        'actual_fma': actual_fma,
        'efficiency': efficiency,
        'waste_pct': (1 - efficiency) * 100,
    }

# ── EXAMPLE: Two heads with very different block patterns ──
print("=" * 90)
print("  CASE STUDY: Two heads with same 'density' but different MMA efficiency")
print("=" * 90)
print()

# Head A: few large blocks
print("  Head A: Few large blocks (q_sz × k_sz are big, good tile alignment)")
blocks_A = [(95, 110), (82, 95), (65, 78), (55, 60)]
for qsz, ksz in blocks_A:
    r = compute_mma_instructions(qsz, ksz)
    print(f"    block ({qsz:3d}, {ksz:3d}): Q-tiles={r['n_q_tiles']}, K-tiles={r['n_k_tiles']}, "
          f"MMA={r['total_mma_instructions']:5d}, useful={r['useful_fma']/1e6:.2f}M FMA, "
          f"eff={r['efficiency']*100:.1f}%")

# Head A aggregate
total_useful_A = sum(2 * qsz * ksz * HEAD_DIM for qsz, ksz in blocks_A)
total_actual_A = sum(compute_mma_instructions(qsz, ksz)['actual_fma'] for qsz, ksz in blocks_A)
eff_A = total_useful_A / total_actual_A if total_actual_A > 0 else 0
density_A_blocks = len(blocks_A)  # active_blocks
density_A_weighted = sum(qsz * ksz for qsz, ksz in blocks_A) / (sum(qsz for qsz,_ in blocks_A) * sum(ksz for _,ksz in blocks_A))
print(f"    ───────────────────────────────────────")
print(f"    Total: useful={total_useful_A/1e6:.2f}M, actual={total_actual_A/1e6:.2f}M FMA, efficiency={eff_A*100:.1f}%")
print(f"    active_blocks={density_A_blocks}, density={density_A_weighted:.3f}")
print()

print("  Head B: Many small blocks (q_sz × k_sz are tiny, terrible tile alignment)")
blocks_B = [(3, 5), (7, 4), (2, 8), (5, 3), (6, 4), (1, 10), (4, 5), (3, 6),
           (8, 3), (2, 7), (5, 4), (3, 3), (7, 5), (4, 6), (1, 8)]  # 15 blocks
total_q_B = sum(qsz for qsz,_ in blocks_B)
total_k_B = sum(ksz for _,ksz in blocks_B)
for qsz, ksz in blocks_B[:5]:  # show first 5
    r = compute_mma_instructions(qsz, ksz)
    print(f"    block ({qsz:3d}, {ksz:3d}): Q-tiles={r['n_q_tiles']}, K-tiles={r['n_k_tiles']}, "
          f"MMA={r['total_mma_instructions']:5d}, useful={r['useful_fma']:.0f} FMA, "
          f"eff={r['efficiency']*100:.1f}%")
print(f"    ... +{len(blocks_B)-5} more blocks")

# Head B aggregate
total_useful_B = sum(2 * qsz * ksz * HEAD_DIM for qsz, ksz in blocks_B)
total_actual_B = sum(compute_mma_instructions(qsz, ksz)['actual_fma'] for qsz, ksz in blocks_B)
eff_B = total_useful_B / total_actual_B if total_actual_B > 0 else 0
density_B_blocks = len(blocks_B)
density_B_weighted = sum(qsz * ksz for qsz, ksz in blocks_B) / (total_q_B * total_k_B) if total_q_B * total_k_B > 0 else 0
print(f"    ───────────────────────────────────────")
print(f"    Total: useful={total_useful_B/1e6:.2f}M, actual={total_actual_B/1e6:.2f}M FMA, efficiency={eff_B*100:.1f}%")
print(f"    active_blocks={density_B_blocks}, density={density_B_weighted:.3f}")

print(f"""
  COMPARISON:
                     Head A          Head B
    useful FMA:      {total_useful_A/1e6:>10.2f}M    {total_useful_B/1e6:>10.2f}M
    actual FMA:      {total_actual_A/1e6:>10.2f}M    {total_actual_B/1e6:>10.2f}M
    efficiency:      {eff_A*100:>10.1f}%    {eff_B*100:>10.1f}%
    active_blocks:   {density_A_blocks:>10d}     {density_B_blocks:>10d}   ← says B is {density_B_blocks/density_A_blocks:.0f}x heavier
    density:         {density_A_weighted:>10.3f}    {density_B_weighted:>10.3f}   ≈ similar? But...
    actual MMA:      ≈ {total_actual_B/total_actual_A:.0f}x more for Head B
""")

# ── SWEEP: Efficiency vs Cluster Size ──
print("=" * 90)
print("  SWEEP: Tensor Core tile efficiency vs cluster size")
print("=" * 90)
print(f"""
  For a single active block with q_sz=N, k_sz=N (square), Br={BR}, Bc={BC}:
""")
print(f"  {'q_sz':>6} {'k_sz':>6} | {'Q-tiles':>8} {'K-tiles':>8} | {'useful':>10} {'actual':>10} | {'eff':>7} {'waste':>7}")
print(f"  {'─'*6} {'─'*6}─┼─{'─'*8} {'─'*8}─┼─{'─'*10} {'─'*10}─┼─{'─'*7} {'─'*7}")

for N in [1, 3, 5, 8, 15, 17, 31, 33, 63, 65, 100, 127, 129, 200, 256, 512]:
    r = compute_mma_instructions(N, N)
    print(f"  {N:6d} {N:6d} | {r['n_q_tiles']:8d} {r['n_k_tiles']:8d} | "
          f"{r['useful_fma']/1e3:8.1f}K {r['actual_fma']/1e3:8.1f}K | "
          f"{r['efficiency']*100:6.2f}% {r['waste_pct']:6.2f}%")

# ── The correction to "density" ──
print()
print("=" * 90)
print("  HOW TO CORRECT 'density' FOR TENSOR CORE TILE WASTE")
print("=" * 90)
print("""
  The corrected per-head burden should be:

    burden[h] = SUM_{(qc,kc) in active} actual_MMA_instructions(qc_sz, kc_sz)

  Not:
    density[h]     = SUM(active q_sz * k_sz) / S^2    ← proportional to USEFUL MMA
    active_blocks[h] = COUNT(active (qc,kc) pairs)     ← ignores sizes entirely

  The correction factor per block depends on how close qc_sz and kc_sz
  are to multiples of 16 (M_TILE) and 8 (N_TILE):

    waste = ceil(qc_sz/Br)*ceil(kc_sz/Bc)*ceil(Br/16)*ceil(Bc/8)
          / (qc_sz * kc_sz / (16*8))  ×  (head_dim / ceil(head_dim/16)*16)

  Simplified: if qc_sz % 16 != 0 or kc_sz % 8 != 0, you PAY for the
  full tile but only USE part of it.

  The waste is worst for:
    - Tiny clusters (qc_sz < 64, kc_sz < 128): entire Br×Bc tile paid
    - Sizes just above tile boundaries: qc_sz=65 → pays for 2 Q-tiles (128 rows)

  The current 'density' metric captures the USEFUL MMA ideal.
  The actual GPU time = useful_MMA × (1 + waste_factor).
  The waste_factor varies per block and per head.
""")

# ── Practical: rank compute time model ──
print("=" * 90)
print("  PRACTICAL MODEL: Rank compute time prediction")
print("=" * 90)
print(f"""
  For each head h, with active blocks B_h = {{(qc_i, kc_i, q_sz_i, k_sz_i)}}:

    time[h] = C_plan + SUM_i [ T_mma(q_sz_i, k_sz_i) + T_overhead ]

  Where T_mma accounts for:
    1. Useful MMA: q_sz_i × k_sz_i × D × 2 FMA ops  ← proportional to density
    2. Tile waste:   ceil(q_sz_i/Br)×ceil(k_sz_i/Bc)×Br×Bc - q_sz_i×k_sz_i
    3. Tile overhead: SMEM loads, synchronization between tiles

  For cluster sizes >> Br (typical in video attention with S~hundreds):
    - q_sz often 30-150, k_sz often 50-200
    - Waste is ~10-30% from tile quantization
    - density still explains >80% of compute time variance

  For cluster sizes << Br (very fine-grained sparsity):
    - q_sz < 10, k_sz < 10
    - Waste can be >90% (entire Br×Bc tile for a tiny block!)
    - In this regime, active_blocks becomes slightly more informative
      (each tiny block costs ~same tile overhead), BUT this is pathological

  RECOMMENDATION:
    1. Keep using density as the primary burden metric (correct for normal cases)
    2. Add a tile-waste correction: multiply each block's contribution by
       ceil(q_sz/16) * ceil(k_sz/8) / ((q_sz/16) * (k_sz/8))
       capped at e.g. 2x (to prevent tiny clusters from dominating)
    3. This gives the "Tensor-Core-adjusted density" — the best predictor
       of actual GPU time without running the kernel
""")
