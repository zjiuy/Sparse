"""
Standalone tests for Sparse Ulysses V2 communication primitives.

Single-process (CPU) tests validate the a2a round-trip and head-move routing
without needing a GPU or torchrun. Multi-GPU correctness is validated by the
existing SVG SAP path when --sparse_ulysses_v2 is enabled.

Usage:
    python svg/models/wan/test_sparse_ulysses_v2.py
"""

import torch

# Import the pure helpers (no dist init needed for world_size=1 paths).
from sparse_ulysses_v2 import (
    _uniform_a2a_seq_to_head,
    _uniform_a2a_head_to_seq,
    _uniform_a2a_seq_to_head_fused,
    _balanced_head_redistribute,
    _balanced_head_redistribute_multi,
    _balanced_a2a_head_to_seq,
    _redistribute_head_meta,
    compute_per_head_burden,
    all_gather_head_stats,
    all_gather_head_stats_fused,
)
from svg.parallel.sparse_hcp import solve_optimal_head_allocation as solve_head_allocation


def test_uniform_a2a_roundtrip_single():
    """world_size=1: uniform a2a is identity round-trip."""
    B, H, S, D = 1, 8, 64, 16
    x = torch.randn(B, H, S, D)
    fwd = _uniform_a2a_seq_to_head(x, cp_group=None)   # [B, H, S, D] (P=1)
    assert fwd.shape == (B, H, S, D)
    rev = _uniform_a2a_head_to_seq(fwd, cp_group=None)
    assert torch.allclose(x, rev), "uniform a2a round-trip failed"
    print("  ✓ uniform a2a round-trip (P=1)")


def test_balanced_redistribute_single():
    """world_size=1: balanced redistribute reorders heads per idx_list; reverse restores."""
    B, H, S, D = 1, 6, 32, 8
    x = torch.arange(B * H * S * D, dtype=torch.float).reshape(B, H, S, D)

    # Fake allocation: reorder heads [2,0,4 | 1,3,5] (P=1 → all local, just reorder)
    idx_list = [2, 0, 4, 1, 3, 5]
    num_list = [H]  # P=1
    src_num_list = [H]

    b = _balanced_head_redistribute(x, None, idx_list, num_list, src_num_list)
    # Expect heads reordered by idx_list
    expected = x[:, idx_list, :, :]
    assert torch.allclose(b, expected), "balanced redistribute (P=1) mismatch"

    # Reverse: head→seq (P=1) should restore original head order
    rev = _balanced_a2a_head_to_seq(b, None, idx_list, num_list, H)
    assert torch.allclose(rev, x), "balanced reverse (P=1) did not restore"
    print("  ✓ balanced redistribute + reverse (P=1)")


def test_redistribute_meta_single():
    """Per-head metadata redistribute matches QKV routing (P=1)."""
    B, H = 1, 6
    labels = torch.arange(B * H * 10).reshape(B, H, 10).float()
    idx_list = [2, 0, 4, 1, 3, 5]
    num_list = [H]
    src_num_list = [H]
    out = _redistribute_head_meta(labels, None, idx_list, num_list, src_num_list)
    expected = labels[:, idx_list, :]
    assert torch.allclose(out, expected), "meta redistribute mismatch"
    print("  ✓ metadata redistribute (P=1)")


def test_burden_and_alloc():
    """Burden computation + three-metric allocation sanity (incl. tile_adjusted)."""
    B, H, qc, kc = 1, 4, 5, 10
    dynamic_map = torch.zeros(B, H, qc, kc, dtype=torch.bool)
    for h in range(H):
        keep = int(kc * (1.0 - h * 0.25))
        dynamic_map[0, h, :, :keep] = True
    qsz = torch.ones(B, H, qc) * 100
    ksz = torch.ones(B, H, kc) * 50

    # Basic: density + blocks (backward-compatible, no tile)
    density, blocks = compute_per_head_burden(dynamic_map, qsz, ksz)
    assert density[0] > density[3], "head 0 should be denser than head 3"
    assert blocks[0] > blocks[3], "head 0 should have more blocks than head 3"

    # With tile_burden
    density2, blocks2, tile_burden = compute_per_head_burden(
        dynamic_map, qsz, ksz, return_tile_burden=True, Br=64, Bc=128,
    )
    assert torch.allclose(density, density2), "density should match with/without tile"
    assert torch.allclose(blocks, blocks2), "blocks should match with/without tile"

    # Manual verification of tile_burden:
    # qsz=100 => ceil(100/64)=2 Q-tiles, ksz=50 => ceil(50/128)=1 K-tile
    # Per active block: 2*1=2 tile cost
    # Head 0: 10 active blocks => 20 tiles
    # Head 1: 7 active blocks (keep=7, but 0-indexed... actually keep=10*0.75=7.5->7) => 14 tiles
    # Wait: h=0 keep=10, h=1 keep=7, h=2 keep=5, h=3 keep=2
    # Head 0: 10 blocks * 2 = 20, Head 1: 7*2=14, Head 2: 5*2=10, Head 3: 2*2=4
    expected_tile = torch.tensor([20.0, 14.0, 10.0, 4.0])
    assert torch.allclose(tile_burden, expected_tile), \
        f"tile_burden mismatch: {tile_burden.tolist()} vs {expected_tile.tolist()}"
    assert tile_burden[0] > tile_burden[3], "head 0 should have higher tile burden"

    # allocation over 2 ranks by all three metrics
    idx_sp, num_sp = solve_head_allocation((1.0 - density).tolist(), 2)
    idx_blk, num_blk = solve_head_allocation(blocks.tolist(), 2)
    idx_tile, num_tile = solve_head_allocation(tile_burden.tolist(), 2)
    assert sum(num_sp) == H and sum(num_blk) == H and sum(num_tile) == H

    print(f"  OK burden+alloc: density={[f'{d:.2f}' for d in density.tolist()]} "
          f"blocks={[f'{b:.0f}' for b in blocks.tolist()]} "
          f"tile={[f'{t:.1f}' for t in tile_burden.tolist()]}")
    print(f"    num_sp={num_sp} num_blk={num_blk} num_tile={num_tile}")


def test_all_gather_single():
    """all_gather_head_stats P=1 scatters into full [H]."""
    H = 4
    local = torch.tensor([1.0, 2.0])
    ids = torch.tensor([2, 0])
    out = all_gather_head_stats(local, ids, H, cp_group=None)
    assert out[0] == 2.0 and out[2] == 1.0 and out[1] == 0.0
    print("  ✓ all_gather_head_stats (P=1)")


def test_all_gather_fused_single():
    """all_gather_head_stats_fused P=1 returns both density and blocks."""
    H = 4
    density = torch.tensor([1.0, 2.0])
    blocks = torch.tensor([10.0, 20.0])
    ids = torch.tensor([2, 0])
    out_d, out_b = all_gather_head_stats_fused(density, blocks, ids, H, cp_group=None)
    assert out_d[0] == 2.0 and out_d[2] == 1.0
    assert out_b[0] == 20.0 and out_b[2] == 10.0
    assert out_d[1] == 0.0 and out_b[1] == 0.0
    print("  ✓ all_gather_head_stats_fused (P=1)")


def test_uniform_a2a_fused_single():
    """Fused uniform A2A must equal separate calls (P=1)."""
    B, H, S, D = 1, 8, 64, 16
    q = torch.randn(B, H, S, D)
    k = torch.randn(B, H, S, D)
    v = torch.randn(B, H, S, D)

    # Separate calls
    q_sep = _uniform_a2a_seq_to_head(q, cp_group=None)
    k_sep = _uniform_a2a_seq_to_head(k, cp_group=None)
    v_sep = _uniform_a2a_seq_to_head(v, cp_group=None)

    # Fused call
    q_f, k_f, v_f = _uniform_a2a_seq_to_head_fused(q, k, v, cp_group=None)

    assert q_f.shape == q_sep.shape
    assert torch.allclose(q_f, q_sep), "fused q mismatch"
    assert torch.allclose(k_f, k_sep), "fused k mismatch"
    assert torch.allclose(v_f, v_sep), "fused v mismatch"
    print("  ✓ uniform a2a fused = separate (P=1)")


def test_balanced_multi_single():
    """_balanced_head_redistribute_multi P=1: N tensors routed correctly."""
    B, H, S, D = 1, 6, 32, 8
    q = torch.randn(B, H, S, D)
    k = torch.randn(B, H, S, D)
    # Metadata with different dtypes
    labels = torch.randint(0, 5, (B, H, S), dtype=torch.long)
    dynmap = torch.rand(B, H, 3, 4) > 0.5  # bool

    idx_list = [2, 0, 4, 1, 3, 5]
    num_list = [H]
    src_num_list = [H]

    moved = _balanced_head_redistribute_multi(
        [q, k, labels, dynmap],
        cp_group=None, idx_list=idx_list,
        num_list=num_list, src_num_list=src_num_list,
    )
    q_b, k_b, labels_b, dynmap_b = moved

    # Compare with separate calls.
    q_exp = _balanced_head_redistribute(q, None, idx_list, num_list, src_num_list)
    assert torch.allclose(q_b, q_exp), "fused q mismatch"

    labels_exp = _redistribute_head_meta(labels, None, idx_list, num_list, src_num_list)
    assert torch.equal(labels_b, labels_exp), f"fused labels mismatch: {labels_b} vs {labels_exp}"

    dynmap_exp = _redistribute_head_meta(dynmap, None, idx_list, num_list, src_num_list)
    assert torch.equal(dynmap_b, dynmap_exp), "fused dynmap mismatch"

    print("  ✓ balanced redistribute multi = separate (P=1)")


if __name__ == "__main__":
    print("=" * 60)
    print("Sparse Ulysses V2 — standalone tests")
    test_uniform_a2a_roundtrip_single()
    test_balanced_redistribute_single()
    test_redistribute_meta_single()
    test_burden_and_alloc()
    test_all_gather_single()
    test_all_gather_fused_single()
    test_uniform_a2a_fused_single()
    test_balanced_multi_single()
    print("=" * 60)
    print("All V2 standalone tests passed! ✅")
