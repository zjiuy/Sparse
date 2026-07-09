"""
Unit tests for Sparse Ulysses core functions.

Usage:
    python svg/models/wan/test_sparse_ulysses.py
"""

import torch
from sparse_ulysses import (
    solve_optimal_head_allocation,
    compute_per_head_burden,
    all_gather_head_stats,
)


def test_solve_optimal_head_allocation():
    """Test head allocation solver with various configurations."""
    print("=" * 60)
    print("Testing solve_optimal_head_allocation...")

    # Test 1: Uniform burden → should distribute evenly
    # Use values > 1 to bypass sparsity auto-detection (values in [0,1] are
    # treated as sparsity and converted to burden = 1 - sparsity).
    burden = [5.0] * 12
    idx, num = solve_optimal_head_allocation(burden, 4)
    assert sum(num) == 12, f"Total heads mismatch: {sum(num)}"
    assert all(n == 3 for n in num), f"Uniform burden should give uniform allocation, got {num}"
    print("  ✓ Uniform burden → even distribution")

    # Test 2: One heavy head, rest light
    burden = [10.0] + [1.0] * 11  # head 0 is heavy
    idx, num = solve_optimal_head_allocation(burden, 4)
    # Heavy head 0 should be on a rank with fewer heads
    # Find where head 0 ended up
    start = 0
    for r, n in enumerate(num):
        heads = idx[start:start + n]
        if 0 in heads:
            # This rank has the heavy head, should have fewer total heads
            assert n <= 3, f"Heavy head rank should have ≤3 heads, got {n}"
            print(f"  ✓ Heavy head 0 assigned to rank {r} with {n} heads: {heads}")
        start += n
    print(f"  Allocation: {num}")

    # Test 3: 2 GPUs, exact partition via DP
    burden = [3.0, 2.0, 2.0, 1.0]  # sum=8, ideal=4 each
    idx, num = solve_optimal_head_allocation(burden, 2)
    assert sum(num) == 4
    # Check loads
    g0_load = sum(burden[h] for h in idx[:num[0]])
    g1_load = sum(burden[h] for h in idx[num[0]:])
    imb = max(g0_load, g1_load) / (min(g0_load, g1_load) + 1e-8)
    print(f"  ✓ 2-GPU DP: loads={[g0_load, g1_load]}, imbalance={imb:.3f}x")
    assert imb < 2.0, f"Imbalance too high: {imb:.2f}x"

    # Test 4: Sparsity input (values in [0, 1])
    sparsity = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]  # head 5 is densest
    idx, num = solve_optimal_head_allocation(sparsity, 2)
    # Head 5 (densest) and head 0 (sparsest) should be on different GPUs
    g0_heads = idx[:num[0]]
    g1_heads = idx[num[0]:]
    print(f"  ✓ Sparsity input: GPU0={g0_heads}, GPU1={g1_heads}")
    assert (5 in g0_heads and 0 in g1_heads) or (5 in g1_heads and 0 in g0_heads), \
        "Densest and sparsest heads should be split across GPUs"

    # Test 5: More GPUs than heads
    idx, num = solve_optimal_head_allocation([1.0, 2.0], 4)
    assert num == [1, 1, 0, 0], f"Extra GPUs should get 0 heads, got {num}"
    print(f"  ✓ More GPUs than heads: {num}")

    print("  ✅ All allocation tests passed!\n")


def test_compute_per_head_burden():
    """Test burden computation from dynamic_map and cluster sizes."""
    print("=" * 60)
    print("Testing compute_per_head_burden...")

    B, H, qc, kc = 1, 4, 5, 10
    device = torch.device("cpu")

    # Create test data: head 0 selects 100% blocks, head 1 selects 50%, etc.
    dynamic_map = torch.zeros(B, H, qc, kc, dtype=torch.bool)
    for h in range(H):
        keep_ratio = 1.0 - h * 0.25  # 1.0, 0.75, 0.5, 0.25
        for q in range(qc):
            keep_k = int(kc * keep_ratio)
            dynamic_map[0, h, q, :keep_k] = True

    # Uniform cluster sizes
    q_cluster_sizes = torch.ones(B, H, qc, dtype=torch.int32) * 100  # 100 tokens per Q cluster
    k_cluster_sizes = torch.ones(B, H, kc, dtype=torch.int32) * 50   # 50 tokens per K cluster

    density, active_blocks = compute_per_head_burden(dynamic_map, q_cluster_sizes, k_cluster_sizes)

    print(f"  Density:       {density.tolist()}")
    print(f"  Active blocks: {active_blocks.tolist()}")

    # Head 0: 100% blocks → density ≈ 1.0
    assert abs(density[0].item() - 1.0) < 0.01, f"Head 0 density should be ~1.0, got {density[0]}"
    # Head 3: 25% blocks → density ≈ 0.2 (int(10*0.25)=2, 2/10=0.2)
    assert abs(density[3].item() - 0.20) < 0.01, f"Head 3 density should be ~0.20, got {density[3]}"
    # Head 0 should have max active blocks
    assert active_blocks[0] > active_blocks[3], "Head 0 should have more active blocks than head 3"

    print("  ✅ Burden computation tests passed!\n")


def test_allocation_comparison():
    """Test that sparsity-based and block-based allocations differ appropriately."""
    print("=" * 60)
    print("Testing allocation metric comparison...")

    # Simulate per-head stats from 12 heads
    # Some heads are dense (more blocks), some are sparse
    sparsity = [0.95, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50, 0.40, 0.35, 0.30, 0.25, 0.20]
    blocks =   [10,   20,   30,   45,   80,   120,  200,  300,  350,  450,  500,  600]

    world_size = 4

    alloc_sp, num_sp = solve_optimal_head_allocation(sparsity, world_size)
    alloc_blk, num_blk = solve_optimal_head_allocation(blocks, world_size)

    # Evaluate both allocations using block count as the "true" burden
    def eval_load(idx_list, num_list, burden):
        loads = []
        start = 0
        for n in num_list:
            heads = idx_list[start:start + n]
            loads.append(sum(burden[h] for h in heads))
            start += n
        return loads

    sp_loads = eval_load(alloc_sp, num_sp, blocks)
    blk_loads = eval_load(alloc_blk, num_blk, blocks)

    sp_imb = max(sp_loads) / (min(sp_loads) + 1e-8)
    blk_imb = max(blk_loads) / (min(blk_loads) + 1e-8)

    print(f"  Sparsity-based allocation:  loads={[f'{x:.0f}' for x in sp_loads]} imbalance={sp_imb:.3f}x")
    print(f"  Block-count-based allocation: loads={[f'{x:.0f}' for x in blk_loads]} imbalance={blk_imb:.3f}x")

    # Block-based should have better balance when evaluated by blocks
    assert blk_imb <= sp_imb + 0.01, \
        f"Block-based allocation should balance block counts better: {blk_imb:.3f} vs {sp_imb:.3f}"

    print("  ✅ Block-based allocation achieves better load balance (by block count)!\n")


if __name__ == "__main__":
    test_solve_optimal_head_allocation()
    test_compute_per_head_burden()
    test_allocation_comparison()
    print("=" * 60)
    print("All tests passed! ✅")
