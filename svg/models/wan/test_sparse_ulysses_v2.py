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
    _balanced_head_redistribute,
    _balanced_a2a_head_to_seq,
    _redistribute_head_meta,
    compute_per_head_burden,
    all_gather_head_stats,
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
    """Burden computation + two-metric allocation sanity."""
    B, H, qc, kc = 1, 4, 5, 10
    dynamic_map = torch.zeros(B, H, qc, kc, dtype=torch.bool)
    for h in range(H):
        keep = int(kc * (1.0 - h * 0.25))
        dynamic_map[0, h, :, :keep] = True
    qsz = torch.ones(B, H, qc) * 100
    ksz = torch.ones(B, H, kc) * 50

    density, blocks = compute_per_head_burden(dynamic_map, qsz, ksz)
    assert density[0] > density[3], "head 0 should be denser than head 3"
    assert blocks[0] > blocks[3], "head 0 should have more blocks than head 3"

    # allocation over 2 ranks by both metrics
    idx_sp, num_sp = solve_head_allocation((1.0 - density).tolist(), 2)
    idx_blk, num_blk = solve_head_allocation(blocks.tolist(), 2)
    assert sum(num_sp) == H and sum(num_blk) == H
    print(f"  ✓ burden+alloc: density={[f'{d:.2f}' for d in density.tolist()]} "
          f"blocks={[f'{b:.0f}' for b in blocks.tolist()]} "
          f"num_sp={num_sp} num_blk={num_blk}")


def test_all_gather_single():
    """all_gather_head_stats P=1 scatters into full [H]."""
    H = 4
    local = torch.tensor([1.0, 2.0])
    ids = torch.tensor([2, 0])
    out = all_gather_head_stats(local, ids, H, cp_group=None)
    assert out[0] == 2.0 and out[2] == 1.0 and out[1] == 0.0
    print("  ✓ all_gather_head_stats (P=1)")


if __name__ == "__main__":
    print("=" * 60)
    print("Sparse Ulysses V2 — standalone tests")
    test_uniform_a2a_roundtrip_single()
    test_balanced_redistribute_single()
    test_redistribute_meta_single()
    test_burden_and_alloc()
    test_all_gather_single()
    print("=" * 60)
    print("All V2 standalone tests passed! ✅")
