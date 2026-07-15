#!/usr/bin/env python3
"""Analyze which metric better measures per-head MMA count in block-sparse attention."""
import re
import sys
import numpy as np

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

def parse_v2(path):
    data = {'ts': [], 'comp': [], 'total': [], 'a2a1': [], 'a2a2': [], 'rev': []}
    with open(path) as f:
        for line in f:
            m = re.search(r'ts=(\d+).*?a2a1=([\d.]+).*?kms=([\d.]+).*?a2a2=([\d.]+).*?comp=([\d.]+).*?rev=([\d.]+).*?total=([\d.]+)',
                          line)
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
            m = re.search(r'ts=(\d+).*?a2a_fwd=([\d.]+).*?kms=([\d.]+).*?comp=([\d.]+).*?rev=([\d.]+).*?total=([\d.]+)',
                          line)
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

print('=' * 90)
print('  BLOCK-SPARSE ATTENTION: MMA COUNT ANALYSIS')
print('  Which metric better measures per-head computation?')
print('=' * 90)

print("""
  COMPUTATION MODEL:
  ==================

  Block-sparse attention (FlashInfer VariableBlockSparseAttention):
    1. Q tokens partitioned into qc clusters via K-Means
    2. K tokens partitioned into kc clusters via K-Means
    3. dynamic_map [qc, kc]: boolean mask -- which Q-cluster attends to which K-cluster
    4. For each active (qc, kc) pair: compute Q[cluster_qc] x K[cluster_kc] attention

  MMA operations for one active block:
    MMA_block = q_cluster_size[qc] x k_cluster_size[kc] x head_dim

  Total MMA for head h:
    MMA[h] = head_dim * SUM_{(qc,kc) in active} q_size[qc] * k_size[kc]
           = head_dim * masked_block_size[h].sum()
           = head_dim * S^2 * density[h]

  KEY INSIGHT: clustered_block_size.sum() = S*S = CONSTANT across all heads
  (every head processes the same full sequence of S tokens)

  Therefore:  density[h] = MMA[h] / (head_dim * S^2)  =>  density ~ MMA[h]
""")

print('=' * 90)
print('  METRIC COMPARISON')
print('=' * 90)
print("""
  METRIC A: density (token-weighted density)
  -------------------------------------------
  Formula:  density = SUM(masked_block_size) / SUM(clustered_block_size)
                    = SUM(active q_sz * k_sz) / S^2

  Meaning:  Fraction of total Q*K token pairs that are actually computed.
            Directly proportional to MMA operations per head.
            A head with density=0.4 does 4x the MMA of a head with density=0.1.

  PROS:  - Weights each block by actual token count (q_size * k_size)
         - Naturally handles variable cluster sizes from K-Means
         - Directly proportional to compute time
         - Range [0, 1]: interpretable as "attention density"

  METRIC B: active_blocks (unweighted block count)
  ------------------------------------------------
  Formula:  active_blocks = SUM(dynamic_map)  -- just count active (qc,kc) pairs

  Meaning:  Number of selected Q-K cluster pairs, REGARDLESS of how many
            tokens are in each cluster.

  CONS:  - A 100x100-token block counts the SAME as a 1x1-token block
         - K-Means produces UNEQUAL cluster sizes (1..N tokens each)
         - Misleading: more blocks != more MMA
""")

print('=' * 90)
print('  CONCRETE COUNTEREXAMPLE')
print('=' * 90)
print("""
  Head A:  5 active blocks, cluster sizes [100,80,50,30,20] x [90,60,40]
           MMA = head_dim * (100*90 + 80*90 + 50*60 + 30*40 + 20*60)
               = head_dim * (9000+7200+3000+1200+1200) = head_dim * 21,600
           density  = 21,600 / S^2
           active_blocks = 5

  Head B:  15 active blocks, cluster sizes [5,5,5,5,5] x [3,3,3,3,3]
           MMA = head_dim * 15 * (5*3) = head_dim * 225
           density  = 225 / S^2
           active_blocks = 15

  active_blocks says: Head B (15) is 3x heavier than Head A (5)   -- WRONG
  density says:       Head A (21,600) is 96x heavier than Head B (225) -- CORRECT

  Actual compute time follows density, NOT active_blocks.
""")

# Show the V2 allocation logic analysis
print('=' * 90)
print('  V2 ALLOCATION LOGIC ANALYSIS')
print('=' * 90)
print("""
  In sparse_ulysses_v2.py line 681-684:
    burden_sp = (1.0 - global_density).tolist()   # "sparsity" allocation
    burden_blk = global_blocks.tolist()            # "block count" allocation
    alloc_sp, num_sp = solve_head_allocation(burden_sp, P)
    alloc_blk, num_blk = solve_head_allocation(burden_blk, P)

  In solve_head_allocation (sparse_hcp.py line 39):
    # Auto-detects [0,1] values as "sparsity" and converts to burden:
    if all(0.0 <= v <= 1.0 for v in burden_or_sparsity):
        burden = [1.0 - v for v in burden_or_sparsity]  # sparsity->burden

  Tracing the "sparsity" path:
    density=0.3 --> burden_sp=1-0.3=0.7 --> fn sees [0,1]=sparsity --> burden=1-0.7=0.3
    Net effect: burden = density  (CORRECT -- density IS proportional to MMA)

  Tracing the "block" path:
    active_blocks=12 --> block counts NOT in [0,1] --> burden = 12 directly
    This uses RAW BLOCK COUNT as burden -- NOT proportional to MMA!

  The evaluation at line 687-688:
    sp_loads = self._eval_loads(alloc_sp, num_sp, burden_blk)
    blk_loads = self._eval_loads(alloc_blk, num_blk, burden_blk)
    BOTH are evaluated against burden_blk (block count) as the "true" burden.

  CRITICAL ISSUE: The "sparsity" metric allocation is CORRECT (it balances MMA),
  but it's being EVALUATED against the WRONG ground truth (block count).
  The evaluation should use density to judge which allocation is better.
""")

# Correlation: compute time vs potential metrics
# We don't have per-head data in logs, but we can do a theoretical analysis
# Compute time should be proportional to density, not block count
print('=' * 90)
print('  THEORETICAL: Why density (not active_blocks) predicts compute time')
print('=' * 90)
print("""
  The FlashInfer block-sparse kernel's runtime is determined by:
    1. Number of Q*K token pairs to compute (= masked_block_size.sum())
    2. Memory access pattern (coalesced within blocks)
    3. CUDA block scheduling overhead (proportional to #blocks, but minor)

  Factor (1) dominates and is exactly what density measures.
  Factor (3) is what active_blocks tries to capture, but:
    - Each active (qc,kc) block launches the same FlashInfer kernel
    - Kernel cost is O(q_size * k_size * D), NOT O(1)
    - Block count overhead is negligible compared to MMA cost
    - Unless blocks are extremely tiny (< 32 tokens), MMA dominates

  Therefore: density is the PRIMARY predictor of compute time per head.
  active_blocks is, at best, a secondary factor for launch overhead.

  The compute time logged in the timing records measures:
    compute_ms = actual GPU time for dynamic_block_sparse_fwd_flashinfer
               + attention output inverse permutation
               ~ SUM over all local heads of MMA[h] / GPU_TFLOPS

  Since each rank processes multiple heads, the per-rank compute time is:
    rank_compute = C * SUM_{h in rank} density[h]  (where C = S^2 * D / GPU_TFLOPS)

  To minimize compute imbalance across ranks, V2 should:
    ALLOCATE HEADS TO MINIMIZE VARIANCE OF (SUM density) ACROSS RANKS
    This is what the "sparsity" allocation does (after the double 1- conversion).
""")

print('=' * 90)
print('  ANSWER: density is the correct metric for per-head MMA count')
print('=' * 90)
print("""
  Short answer:
    density = (token-weighted active fraction) directly measures the number
    of Q*K dot-product operations per head. It is the ONLY metric in the
    current codebase that is proportional to MMA count.

    active_blocks = (unweighted cluster-pair count) ignores the fact that
    K-Means produces variable-sized clusters, making it a poor proxy for
    actual compute. A block containing 10,000 token pairs costs the same
    in active_blocks as a block containing just 1 token pair.

  Practical implication for V2's load balancing:
    - The "sparsity" allocation path IS using density (MMA proxy) correctly
    - The "block" allocation path uses active_blocks which may misroute heads
    - The evaluation comparing both strategies uses block_count as ground truth,
      which is fundamentally wrong -- it should use density (or compute time)
""")
