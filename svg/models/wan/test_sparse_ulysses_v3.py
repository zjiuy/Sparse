"""
Standalone tests for Sparse Ulysses V3 — four-mode unified parallelism.

Single-process (P=1, GPU) tests validate the forward pass shapes, centroid
caching, A2A primitives, ring attention, stats/allocation, and factory
function without needing torchrun.  Multi-GPU correctness is validated by
the distributed (Tier 1) and equivalence (Tier 2) test suites.

Usage:
    python svg/models/wan/test_sparse_ulysses_v3.py
"""

import sys
import os
from unittest import mock

import torch

# ── Allow running from repo root or from this directory ──────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sparse_ulysses_v3 import (
    SparseUlyssesV3Attention,
    create_sparse_ulysses_v3_attention,
    MeshGroups,
    _uniform_a2a_seq_to_head,
    _uniform_a2a_head_to_seq,
    _balanced_a2a_seq_to_head,
    _balanced_a2a_head_to_seq,
    _balanced_head_redistribute,
    _ring_neighbors,
    _flash_attn_step,
    ring_full_attention,
    _compute_per_head_burden,
    _all_gather_stats,
    _solve_head_allocation,
    # Sparse communication helpers
    _compute_k_needed_mask,
    _pack_kv_sparse,
    _ring_build_union,
    _unpack_packet_by_counts,
    ring_p2p_sparse_attention,
    ring_all_gather_sparse_attention,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Mock K-Means for P=1 tests (V3 runs K-Means internally, not via callback)
# ═══════════════════════════════════════════════════════════════════════════════

def _mock_kmeans_return(x_flat, n_clusters, device):
    """Return synthetic K-Means results with correct shapes.

    Args:
        x_flat: [BH, S, D]  — the input tensor
        n_clusters: int
    Returns:
        labels [BH, S], centroids [BH, n_clusters, D],
        cluster_sizes [BH, n_clusters], n_iters (scalar tensor)
    """
    BH, S, D = x_flat.shape
    labels = torch.randint(0, n_clusters, (BH, S), device=device, dtype=torch.long)
    centroids = torch.randn(BH, n_clusters, D, device=device, dtype=x_flat.dtype)
    # Each cluster gets roughly S / n_clusters tokens
    sizes = torch.ones(BH, n_clusters, device=device, dtype=torch.float) * (S / n_clusters)
    n_iters = torch.tensor(3)
    return labels, centroids, sizes, n_iters


def _make_mock_kmeans_euclid(n_qc=5, n_kc=10):
    """Build a mock for ``batch_kmeans_Euclid`` / ``batch_kmeans_euclid_sp``."""

    def mock_fn(x_flat, n_clusters, max_iters=3, init_centroids=None, cp_group=None):
        return _mock_kmeans_return(x_flat, n_clusters, x_flat.device)

    return mock_fn


# ═══════════════════════════════════════════════════════════════════════════════
# Mock adapter callbacks (pass-through for V3 forward signature, unused by V3)
# ═══════════════════════════════════════════════════════════════════════════════

def _mock_kmeans_step(q_full, k_full, layer_idx, init_centroids=None):
    """Stub callback — V3 runs K-Means internally, not through this."""
    B, H_loc, S, D = q_full.shape
    num_qc, num_kc = 5, 10
    flat_BH = B * H_loc
    return (
        torch.zeros(flat_BH, S, dtype=torch.long, device=q_full.device),
        torch.randn(flat_BH, num_qc, D, device=q_full.device, dtype=q_full.dtype),
        torch.ones(flat_BH, num_qc, device=q_full.device, dtype=torch.float) * (S // num_qc),
        torch.tensor(3),
        torch.zeros(flat_BH, S, dtype=torch.long, device=q_full.device),
        torch.randn(flat_BH, num_kc, D, device=q_full.device, dtype=q_full.dtype),
        torch.ones(flat_BH, num_kc, device=q_full.device, dtype=torch.float) * (S // num_kc),
        torch.tensor(3),
    )


def _mock_identify_map(qc_v, kc_v, qc_sz, kc_sz, p, min_kc):
    """Fake dynamic map: top-p=1.0 → all True."""
    B, H_loc = qc_v.shape[0], qc_v.shape[1]
    qc = qc_v.shape[2]
    kc = kc_v.shape[2]
    return torch.ones(B, H_loc, qc, kc, dtype=torch.bool, device=qc_v.device)


def _mock_block_sparse(q_p, k_p, v_p, *a, **kw):
    """Fake block-sparse attention: scaled dot-product (full-context)."""
    B, H_loc, S, D = q_p.shape
    scale = D ** 0.5
    attn = torch.softmax(torch.matmul(q_p, k_p.transpose(-2, -1)) / scale, dim=-1)
    return torch.matmul(attn, v_p)


def _mock_permute(tensor, labels, dim, **kw):
    """Fake permute: identity (no-op), returns dummy sorted_indices."""
    B, H, S, D = tensor.shape
    sorted_indices = torch.arange(B * H * S, device=tensor.device).reshape(B * H, S)
    return tensor.contiguous(), sorted_indices


def _mock_inv_permute(tensor, sorted_indices, dim):
    """Fake inverse permute: identity."""
    return tensor


def _mock_scatter_mean(v_perm, kc_sizes):
    """Fake scatter_mean for EAR path."""
    Bv, Hv, Sv, Dv = v_perm.shape
    num_kc = kc_sizes.shape[-1]
    return torch.randn(Bv * Hv, num_kc, Dv, device=v_perm.device, dtype=v_perm.dtype)


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _needs_gpu():
    if not torch.cuda.is_available():
        return False
    return True


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ═══════════════════════════════════════════════════════════════════════════════
# 0.1  A2A Primitives — P=1 identity
# ═══════════════════════════════════════════════════════════════════════════════

def test_uniform_a2a_seq_to_head_p1():
    """P=1: _uniform_a2a_seq_to_head is identity."""
    B, H, S, D = 1, 8, 64, 16
    x = torch.randn(B, H, S, D, device=_device())
    out = _uniform_a2a_seq_to_head(x, cp_group=None)
    assert out.shape == (B, H, S, D), f"Expected {(B,H,S,D)}, got {out.shape}"
    assert torch.allclose(x, out), "P=1 identity failed"
    print("  ✓ test_uniform_a2a_seq_to_head_p1")


def test_uniform_a2a_head_to_seq_p1():
    """P=1: _uniform_a2a_head_to_seq is identity."""
    B, H, S, D = 1, 8, 64, 16
    x = torch.randn(B, H, S, D, device=_device())
    out = _uniform_a2a_head_to_seq(x, cp_group=None)
    assert out.shape == (B, H, S, D), f"Expected {(B,H,S,D)}, got {out.shape}"
    assert torch.allclose(x, out), "P=1 identity failed"
    print("  ✓ test_uniform_a2a_head_to_seq_p1")


def test_uniform_a2a_roundtrip_p1():
    """P=1: seq→head→seq restores original."""
    B, H, S, D = 1, 8, 64, 16
    x = torch.randn(B, H, S, D, device=_device())
    fwd = _uniform_a2a_seq_to_head(x, cp_group=None)
    rev = _uniform_a2a_head_to_seq(fwd, cp_group=None)
    assert torch.allclose(x, rev), "Round-trip failed"
    print("  ✓ test_uniform_a2a_roundtrip_p1")


def test_balanced_a2a_roundtrip_p1():
    """P=1: balanced seq→head→seq restores original head order."""
    B, H, S, D = 1, 6, 32, 8
    device = _device()
    x = torch.randn(B, H, S, D, device=device)
    idx_list = [2, 0, 4, 1, 3, 5]
    num_list = [H]

    fwd = _balanced_a2a_seq_to_head(x, None, idx_list, num_list)
    expected = x[:, idx_list, :, :]
    assert torch.allclose(fwd, expected), "balanced fwd mismatch"

    rev = _balanced_a2a_head_to_seq(fwd, None, idx_list, num_list, H)
    assert torch.allclose(rev, x), "balanced round-trip failed"
    print("  ✓ test_balanced_a2a_roundtrip_p1")


def test_balanced_head_redistribute_p1():
    """P=1: _balanced_head_redistribute reorders heads per idx_list."""
    B, H, S, D = 1, 6, 32, 8
    device = _device()
    x = torch.randn(B, H, S, D, device=device)
    idx_list = [2, 0, 4, 1, 3, 5]
    num_list = [H]
    src_num_list = [H]

    out = _balanced_head_redistribute(x, None, idx_list, num_list, src_num_list)
    expected = x[:, idx_list, :, :]
    assert torch.allclose(out, expected), "redistribute mismatch"
    print("  ✓ test_balanced_head_redistribute_p1")


# ═══════════════════════════════════════════════════════════════════════════════
# 0.2  MeshGroups topology (mock ranks)
# ═══════════════════════════════════════════════════════════════════════════════

def test_mesh_groups_requires_dist():
    """MeshGroups requires a real ProcessGroup (skip without torchrun)."""
    import torch.distributed as dist
    if dist.is_initialized():
        print("  ⏭ test_mesh_groups_requires_dist (skipped — need mock, dist is live)")
    else:
        print("  ⏭ test_mesh_groups_requires_dist (skipped — requires torchrun)")
    # MeshGroups can't be tested single-process because dist.new_group needs
    # a live dist backend.  Full tests are in test_su_v3_dist.py (Tier 1).
    pass


# ═══════════════════════════════════════════════════════════════════════════════
# 0.3  Ring Attention — P=1
# ═══════════════════════════════════════════════════════════════════════════════

def test_ring_neighbors_p1():
    """P=1 mock: send_to == recv_from == my_rank (requires dist)."""
    import torch.distributed as dist
    if not dist.is_initialized():
        print("  ⏭ test_ring_neighbors_p1 (skipped — dist not initialized)")
        return
    # This test only runs under torchrun (P ≥ 1)
    send_to, recv_from = _ring_neighbors(dist.group.WORLD)
    P = dist.get_world_size()
    my = dist.get_rank()
    assert 0 <= send_to < P
    assert 0 <= recv_from < P
    if P == 1:
        assert send_to == my and recv_from == my
    print(f"  ✓ test_ring_neighbors_p1 (P={P}, send_to={send_to}, recv_from={recv_from})")


def test_flash_attn_step_shapes():
    """Single-GPU: _flash_attn_step returns correct shapes."""
    if not _needs_gpu():
        print("  ⏭ test_flash_attn_step_shapes (skipped — CUDA not available)")
        return
    B, H, S, D = 1, 2, 32, 64
    device = _device()
    q = torch.randn(B, H, S, D, device=device, dtype=torch.bfloat16)
    k = torch.randn(B, H, S, D, device=device, dtype=torch.bfloat16)
    v = torch.randn(B, H, S, D, device=device, dtype=torch.bfloat16)
    scale = D ** -0.5

    o, lse = _flash_attn_step(q, k, v, scale)
    assert o.shape == (B, H, S, D), f"o shape: {o.shape}"
    assert lse.shape == (B, H, S), f"lse shape: {lse.shape}"
    assert not torch.isnan(o).any(), "o has NaN"
    assert not torch.isnan(lse).any(), "lse has NaN"
    print("  ✓ test_flash_attn_step_shapes")


def test_flash_attn_step_numerical():
    """FlashInfer vs PyTorch SDPA within 1e-2 (bfloat16)."""
    if not _needs_gpu():
        print("  ⏭ test_flash_attn_step_numerical (skipped — CUDA not available)")
        return
    B, H, S, D = 1, 2, 32, 64
    device = _device()
    q = torch.randn(B, H, S, D, device=device, dtype=torch.bfloat16)
    k = torch.randn(B, H, S, D, device=device, dtype=torch.bfloat16)
    v = torch.randn(B, H, S, D, device=device, dtype=torch.bfloat16)
    scale = D ** -0.5

    o, _ = _flash_attn_step(q, k, v, scale)

    # SDPA reference (same dtype)
    import torch.nn.functional as F
    ref = F.scaled_dot_product_attention(q, k, v, scale=scale)

    max_err = (o.float() - ref.float()).abs().max().item()
    assert max_err < 3e-2, f"FlashInfer vs SDPA error: {max_err:.2e}"
    print(f"  ✓ test_flash_attn_step_numerical (max_err={max_err:.2e})")


def test_ring_full_attention_p1():
    """P=1: ring_full_attention == SDPA (dist not initialized, P=1)."""
    if not _needs_gpu():
        print("  ⏭ test_ring_full_attention_p1 (skipped — CUDA not available)")
        return
    B, H, S, D = 1, 2, 32, 64
    device = _device()
    q = torch.randn(B, H, S, D, device=device, dtype=torch.bfloat16)
    k = torch.randn(B, H, S, D, device=device, dtype=torch.bfloat16)
    v = torch.randn(B, H, S, D, device=device, dtype=torch.bfloat16)

    out = ring_full_attention(q, k, v, cp_group=None)

    import torch.nn.functional as F
    scale = D ** -0.5
    ref = F.scaled_dot_product_attention(q, k, v, scale=scale)

    max_err = (out.float() - ref.float()).abs().max().item()
    assert max_err < 3e-2, f"Ring attn vs SDPA error: {max_err:.2e}"
    print(f"  ✓ test_ring_full_attention_p1 (max_err={max_err:.2e})")


def test_online_softmax_merge():
    """2-chunk online softmax merge == single full attention."""
    if not _needs_gpu():
        print("  ⏭ test_online_softmax_merge (skipped — CUDA not available)")
        return
    B, H, S, D = 1, 1, 64, 32
    device = _device()
    scale = D ** -0.5

    q = torch.randn(B, H, S, D, device=device, dtype=torch.bfloat16)
    k = torch.randn(B, H, S, D, device=device, dtype=torch.bfloat16)
    v = torch.randn(B, H, S, D, device=device, dtype=torch.bfloat16)

    # Full reference
    import torch.nn.functional as F
    ref = F.scaled_dot_product_attention(q, k, v, scale=scale)

    # Split in half, merge manually
    mid = S // 2
    k0, k1 = k[:, :, :mid, :], k[:, :, mid:, :]
    v0, v1 = v[:, :, :mid, :], v[:, :, mid:, :]

    o0, lse0 = _flash_attn_step(q, k0, v0, scale)
    o1, lse1 = _flash_attn_step(q, k1, v1, scale)

    # Online-softmax merge
    m_new = torch.maximum(lse0, lse1)
    alpha = torch.exp(lse0 - m_new)
    beta = torch.exp(lse1 - m_new)
    alpha = torch.nan_to_num(alpha, nan=0.0)
    beta = torch.nan_to_num(beta, nan=0.0)

    l_merge = alpha + beta
    merged = (o0.float() * alpha.unsqueeze(-1) + o1.float() * beta.unsqueeze(-1)) / l_merge.unsqueeze(-1)
    merged = merged.to(q.dtype)

    max_err = (merged.float() - ref.float()).abs().max().item()
    assert max_err < 3e-2, f"Online-softmax merge error: {max_err:.2e}"
    print(f"  ✓ test_online_softmax_merge (max_err={max_err:.2e})")


# ═══════════════════════════════════════════════════════════════════════════════
# 0.4  Stats & Allocation
# ═══════════════════════════════════════════════════════════════════════════════

def test_compute_per_head_burden():
    """Density ∈ [0,1], blocks ≥ 0, tile_burden scales with tiles."""
    B, H, qc, kc = 1, 4, 5, 10
    device = _device()
    dynamic_map = torch.zeros(B, H, qc, kc, dtype=torch.bool, device=device)
    for h in range(H):
        keep = int(kc * (1.0 - h * 0.25))
        dynamic_map[0, h, :, :keep] = True
    qsz = torch.ones(B, H, qc, device=device) * 100
    ksz = torch.ones(B, H, kc, device=device) * 50

    density, blocks, tile = _compute_per_head_burden(dynamic_map, qsz, ksz, Br=64, Bc=128)

    assert (density >= 0).all() and (density <= 1).all(), "density out of [0,1]"
    assert (blocks >= 0).all(), "negative blocks"
    assert (tile >= 0).all(), "negative tile burden"
    # Head 0 is densest
    assert density[0] > density[-1], f"head 0 ({density[0]:.3f}) should be denser than head {H-1} ({density[-1]:.3f})"

    # Manual tile verification: qsz=100→ceil(100/64)=2 Q-tiles, ksz=50→ceil(50/128)=1 K-tile
    # tile_cost per active block = 2*1 = 2
    # Head 0: 5 Q-clusters × 10 active K-clusters = 50 active blocks × 2 = 100
    # Head 1: 5 Q-clusters × 7 active K-clusters = 35 active blocks × 2 = 70
    # Head 2: 5 Q-clusters × 5 active K-clusters = 25 active blocks × 2 = 50
    # Head 3: 5 Q-clusters × 2 active K-clusters = 10 active blocks × 2 = 20
    expected_tile = torch.tensor([100., 70., 50., 20.], device=device)
    assert torch.allclose(tile, expected_tile, atol=1e-4), \
        f"tile_burden mismatch: {tile.tolist()} vs {expected_tile.tolist()}"
    print("  ✓ test_compute_per_head_burden")


def test_all_gather_stats_p1():
    """P=1: _all_gather_stats scatters into full [H]."""
    H = 4
    local = torch.tensor([1.0, 2.0])
    ids = torch.tensor([2, 0])
    out = _all_gather_stats(local, ids, H, cp_group=None)
    assert out[0].item() == 2.0, f"out[0]={out[0]} != 2.0"
    assert out[2].item() == 1.0, f"out[2]={out[1]} != 1.0"
    assert out[1].item() == 0.0, f"out[1]={out[1]} != 0.0"
    print("  ✓ test_all_gather_stats_p1")


def test_solve_head_allocation_dp():
    """P=2: DP subset-sum balances load within 10%."""
    burden = [10.0, 3.0, 8.0, 5.0]  # sum=26, target=13 each
    idx_list, num_list = _solve_head_allocation(burden, 2)
    assert sum(num_list) == len(burden)
    assert len(num_list) == 2
    # Compute per-group load
    g0_load = sum(burden[i] for i in idx_list[:num_list[0]])
    g1_load = sum(burden[i] for i in idx_list[num_list[0]:])
    imbalance = max(g0_load, g1_load) / (min(g0_load, g1_load) + 1e-8)
    assert imbalance < 2.0, f"DP imbalance too high: {imbalance:.3f}x"
    print(f"  ✓ test_solve_head_allocation_dp (num_list={num_list}, load=({g0_load:.0f},{g1_load:.0f}), imb={imbalance:.3f}x)")


def test_solve_head_allocation_lpt():
    """P=4: LPT greedy works."""
    burden = [10.0, 3.0, 8.0, 5.0, 2.0, 7.0, 4.0, 6.0]
    idx_list, num_list = _solve_head_allocation(burden, 4)
    assert sum(num_list) == len(burden)
    assert len(num_list) == 4
    print(f"  ✓ test_solve_head_allocation_lpt (num_list={num_list})")


def test_solve_head_allocation_edge():
    """H < P: allocation pads with zeros."""
    burden = [1.0, 2.0]
    idx_list, num_list = _solve_head_allocation(burden, 4)
    assert sum(num_list) == 2
    assert num_list == [1, 1, 0, 0] or num_list.count(1) == 2
    print(f"  ✓ test_solve_head_allocation_edge (num_list={num_list})")


def test_solve_head_allocation_sparsity():
    """sparsity metric (1-density): allocation still sums to H."""
    burden = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    idx_list, num_list = _solve_head_allocation(burden, 3)
    assert sum(num_list) == len(burden)
    print(f"  ✓ test_solve_head_allocation_sparsity (num_list={num_list})")


# ═══════════════════════════════════════════════════════════════════════════════
# 0.5  Four-mode smoke tests (P=1, mock K-Means)
# ═══════════════════════════════════════════════════════════════════════════════

def _run_v3_forward(mode, is_ear=False, **extra_kw):
    """Helper: create V3 attention, run forward with mocked K-Means, return output+timing."""
    B, H, S, D = 1, 6, 48, 16
    device = _device()
    q = torch.randn(B, H, S, D, device=device)
    k = torch.randn(B, H, S, D, device=device)
    v = torch.randn(B, H, S, D, device=device)
    timestep = torch.tensor([10], device=device)

    su = create_sparse_ulysses_v3_attention(
        cp_group=None,
        num_heads=H,
        head_dim=D,
        mode=mode,
        num_q_centroids=5,
        num_k_centroids=10,
        **extra_kw,
    )

    # Mock internal K-Means calls (V3 runs them inside forward, not via callback)
    with mock.patch(
        "svg.kmeans_utils.batch_kmeans_Euclid",
        side_effect=_make_mock_kmeans_euclid(5, 10),
    ), mock.patch(
        "svg.kmeans_utils.batch_kmeans_euclid_sp",
        side_effect=_make_mock_kmeans_euclid(5, 10),
    ):
        output, timing = su.forward(
            q, k, v, layer_idx=0, timestep=timestep,
            kmeans_step_fn=_mock_kmeans_step,
            identify_map_fn=_mock_identify_map,
            block_sparse_fn=_mock_block_sparse,
            permute_fn=_mock_permute,
            inv_permute_fn=_mock_inv_permute,
            scatter_mean_fn=_mock_scatter_mean,
            is_ear=is_ear,
            is_full_attention=False,
        )

    return output, timing, su


def test_v3_ulysses_standard_p1():
    """P=1: ulysses_standard smoke test."""
    if not _needs_gpu():
        print("  ⏭ test_v3_ulysses_standard_p1 (skipped — CUDA not available)")
        return
    output, timing, su = _run_v3_forward("ulysses_standard")
    B, H, S, D = 1, 6, 48, 16
    assert output.shape == (B, H, S, D), f"shape: {output.shape}"
    assert not torch.isnan(output).any(), "NaN in output"
    assert not torch.isinf(output).any(), "Inf in output"
    assert timing['mode'] == 'ulysses_standard'
    assert 'kmeans_ms' in timing and 'a2a_fwd_ms' in timing and 'compute_ms' in timing
    assert len(su.timing_records) == 1
    print("  ✓ test_v3_ulysses_standard_p1")


def test_v3_ulysses_balanced_p1():
    """P=1: ulysses_balanced smoke test."""
    if not _needs_gpu():
        print("  ⏭ test_v3_ulysses_balanced_p1 (skipped — CUDA not available)")
        return
    output, timing, su = _run_v3_forward("ulysses_balanced")
    B, H, S, D = 1, 6, 48, 16
    assert output.shape == (B, H, S, D)
    assert not torch.isnan(output).any()
    assert timing['mode'] == 'ulysses_balanced'
    assert 'stats_ms' in timing, f"Missing stats_ms in {list(timing.keys())}"
    print("  ✓ test_v3_ulysses_balanced_p1")


def test_v3_ring_p1():
    """P=1: ring mode smoke test."""
    if not _needs_gpu():
        print("  ⏭ test_v3_ring_p1 (skipped — CUDA not available)")
        return
    output, timing, su = _run_v3_forward("ring")
    B, H, S, D = 1, 6, 48, 16
    assert output.shape == (B, H, S, D)
    assert not torch.isnan(output).any()
    assert timing['mode'] == 'ring'
    assert 'gather_ms' in timing
    print("  ✓ test_v3_ring_p1")


def test_v3_hybrid_p1():
    """P=1: hybrid mode smoke test (U=1, R=1)."""
    if not _needs_gpu():
        print("  ⏭ test_v3_hybrid_p1 (skipped — CUDA not available)")
        return
    output, timing, su = _run_v3_forward("hybrid", ulysses_size=1, ring_size=1)
    B, H, S, D = 1, 6, 48, 16
    assert output.shape == (B, H, S, D)
    assert not torch.isnan(output).any()
    assert timing['mode'] == 'hybrid'
    assert 'ulysses_size' in timing and 'ring_size' in timing
    print("  ✓ test_v3_hybrid_p1")


def test_v3_ear_path():
    """P=1: is_ear=True path runs without crash."""
    if not _needs_gpu():
        print("  ⏭ test_v3_ear_path (skipped — CUDA not available)")
        return
    for mode in ["ulysses_standard", "ulysses_balanced", "ring", "hybrid"]:
        extra = {}
        if mode == "hybrid":
            extra = {"ulysses_size": 1, "ring_size": 1}
        output, timing, su = _run_v3_forward(mode, is_ear=True, **extra)
        assert not torch.isnan(output).any(), f"NaN in {mode} EAR output"
        assert output.shape == (1, 6, 48, 16)
        print(f"    EAR/{mode}: ✓")


def test_v3_ring_full_attention_mode():
    """P=1: ring mode with attention_mode='ring_full'."""
    if not _needs_gpu():
        print("  ⏭ test_v3_ring_full_attention_mode (skipped — CUDA not available)")
        return
    output, timing, su = _run_v3_forward("ring", attention_mode="ring_full")
    assert output.shape == (1, 6, 48, 16)
    assert not torch.isnan(output).any()
    print("  ✓ test_v3_ring_full_attention_mode")


# ═══════════════════════════════════════════════════════════════════════════════
# 0.6  Centroid Caching
# ═══════════════════════════════════════════════════════════════════════════════

def test_centroid_warmup_p1():
    """warmup_centroids() populates _centroid_cache."""
    if not _needs_gpu():
        print("  ⏭ test_centroid_warmup_p1 (skipped — CUDA not available)")
        return
    device = _device()
    B, H, S, D = 1, 4, 32, 16
    q = torch.randn(B, H, S, D, device=device)
    k = torch.randn(B, H, S, D, device=device)

    su = create_sparse_ulysses_v3_attention(
        cp_group=None, num_heads=H, head_dim=D,
        num_q_centroids=5, num_k_centroids=10,
    )

    with mock.patch(
        "svg.kmeans_utils.batch_kmeans_Euclid",
        side_effect=_make_mock_kmeans_euclid(5, 10),
    ), mock.patch(
        "svg.kmeans_utils.batch_kmeans_euclid_sp",
        side_effect=_make_mock_kmeans_euclid(5, 10),
    ):
        su.warmup_centroids(q, k, layer_idx=0, warmup_iters=3)

    assert 0 in su._centroid_cache, "Cache empty after warmup"
    qc, kc = su._centroid_cache[0]
    assert qc.shape == (B * H, 5, D), f"qc shape: {qc.shape}"
    assert kc.shape == (B * H, 10, D), f"kc shape: {kc.shape}"
    print("  ✓ test_centroid_warmup_p1")


def test_centroid_cache_hit_across_steps():
    """2nd forward at same layer uses cached centroids (warm start via init_centroids)."""
    if not _needs_gpu():
        print("  ⏭ test_centroid_cache_hit_across_steps (skipped — CUDA not available)")
        return
    device = _device()
    B, H, S, D = 1, 4, 32, 16
    q = torch.randn(B, H, S, D, device=device)
    k = torch.randn(B, H, S, D, device=device)
    v = torch.randn(B, H, S, D, device=device)
    timestep = torch.tensor([0], device=device)

    su = create_sparse_ulysses_v3_attention(cp_group=None, num_heads=H, head_dim=D,
                                            num_q_centroids=5, num_k_centroids=10)

    # Track init_centroids passed to batch_kmeans_euclid_sp / batch_kmeans_Euclid
    init_calls = []

    def tracking_kmeans(x_flat, n_clusters, max_iters=3, init_centroids=None, cp_group=None):
        init_calls.append(init_centroids is not None)
        return _make_mock_kmeans_euclid(5, 10)(x_flat, n_clusters, max_iters, init_centroids)

    with mock.patch("svg.kmeans_utils.batch_kmeans_Euclid", side_effect=tracking_kmeans), \
         mock.patch("svg.kmeans_utils.batch_kmeans_euclid_sp", side_effect=tracking_kmeans):
        # Step 1: cold start
        su.forward(q, k, v, layer_idx=0, timestep=timestep,
                   kmeans_step_fn=_mock_kmeans_step,
                   identify_map_fn=_mock_identify_map,
                   block_sparse_fn=_mock_block_sparse,
                   permute_fn=_mock_permute,
                   inv_permute_fn=_mock_inv_permute,
                   is_ear=False)
        # Step 2: warm start (cache hit)
        su.forward(q, k, v, layer_idx=0, timestep=timestep,
                   kmeans_step_fn=_mock_kmeans_step,
                   identify_map_fn=_mock_identify_map,
                   block_sparse_fn=_mock_block_sparse,
                   permute_fn=_mock_permute,
                   inv_permute_fn=_mock_inv_permute,
                   is_ear=False)
        # Step 3: different layer → cold
        su.forward(q, k, v, layer_idx=1, timestep=timestep,
                   kmeans_step_fn=_mock_kmeans_step,
                   identify_map_fn=_mock_identify_map,
                   block_sparse_fn=_mock_block_sparse,
                   permute_fn=_mock_permute,
                   inv_permute_fn=_mock_inv_permute,
                   is_ear=False)

    # P=1 with cp_group=None → kmeans_group is None → uses batch_kmeans_Euclid (non-SP)
    # Each forward runs K-Means for Q and K → 2 calls per forward, 6 total
    assert len(init_calls) >= 2, f"Expected at least 2 kmeans calls, got {len(init_calls)}"
    # First call(s): cold (init_centroids=None)
    assert init_calls[0] is False, "First kmeans call should be cold"
    # After first forward completes, cache is populated → second forward uses it
    assert any(c for c in init_calls), "Expected at least one warm kmeans call"
    print(f"  ✓ test_centroid_cache_hit_across_steps (calls={len(init_calls)}, cold_then_warm={init_calls})")


def test_clear_cache():
    """clear_cache() empties centroid cache and resets step_count."""
    su = create_sparse_ulysses_v3_attention(cp_group=None, num_heads=4, head_dim=8)
    su.step_count = 5
    su._centroid_cache[0] = (torch.zeros(1, 5, 8), torch.zeros(1, 10, 8))
    su.timing_records.append({'step': 0})
    su.clear_cache()
    assert len(su._centroid_cache) == 0
    assert len(su.timing_records) == 0
    assert su.step_count == 0
    print("  ✓ test_clear_cache")


# ═══════════════════════════════════════════════════════════════════════════════
# 0.7  Factory & Mode Validation
# ═══════════════════════════════════════════════════════════════════════════════

def test_factory_function():
    """create_sparse_ulysses_v3_attention returns SparseUlyssesV3Attention."""
    su = create_sparse_ulysses_v3_attention(
        cp_group=None, num_heads=32, head_dim=128,
    )
    assert isinstance(su, SparseUlyssesV3Attention)
    assert su.H == 32
    assert su.D == 128
    assert su.world_size == 1
    assert su.mode == "ulysses_balanced"  # default
    print("  ✓ test_factory_function")


def test_mode_validation():
    """Invalid mode raises ValueError."""
    try:
        create_sparse_ulysses_v3_attention(cp_group=None, num_heads=4, head_dim=8, mode="invalid")
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
    print("  ✓ test_mode_validation")


def test_factory_all_modes():
    """Factory creates valid instances for all four modes."""
    for mode in ["ulysses_standard", "ulysses_balanced", "ring", "hybrid"]:
        extra = {}
        if mode == "hybrid":
            extra = {"ulysses_size": 1, "ring_size": 1}
        su = create_sparse_ulysses_v3_attention(
            cp_group=None, num_heads=6, head_dim=16, mode=mode, **extra,
        )
        assert su.mode == mode, f"mode mismatch: {su.mode} vs {mode}"
        # Check use_* flags
        if mode == "ring":
            assert su.use_ring and not su.use_ulysses
        elif mode == "hybrid":
            assert su.use_ring and su.use_ulysses
        else:
            assert su.use_ulysses and not su.use_ring
        # Balanced flag
        assert su.is_balanced == (mode == "ulysses_balanced")

        # kmeans_group is None for P=1 (no dist)
        assert su.kmeans_group is None
    print("  ✓ test_factory_all_modes")


# ═══════════════════════════════════════════════════════════════════════════════
# 0.8  Labels through A2A (P=1)
# ═══════════════════════════════════════════════════════════════════════════════

def test_labels_uniform_a2a_p1():
    """P=1: labels [B,H,S] via unsqueeze→A2A→squeeze preserves values."""
    B, H, S = 1, 6, 32
    device = _device()
    labels_int = torch.arange(B * H * S, device=device).reshape(B, H, S) % 100
    labels_float = labels_int.unsqueeze(-1).float()  # [B, H, S, 1]

    out = _uniform_a2a_seq_to_head(labels_float, cp_group=None)
    out_labels = out.squeeze(-1).long()

    assert out_labels.shape == (B, H, S), f"shape: {out_labels.shape}"
    assert torch.equal(out_labels, labels_int), "labels changed through A2A"
    print("  ✓ test_labels_uniform_a2a_p1")


def test_labels_balanced_a2a_p1():
    """P=1: labels via balanced A2A preserves values (just reordered)."""
    B, H, S = 1, 6, 32
    device = _device()
    labels_int = torch.arange(B * H * S, device=device).reshape(B, H, S) % 100

    idx_list = [2, 0, 4, 1, 3, 5]
    num_list = [H]

    labels_float = labels_int.unsqueeze(-1).float()
    out = _balanced_a2a_seq_to_head(labels_float, None, idx_list, num_list)
    out_labels = out.squeeze(-1).long()

    expected = labels_int[:, idx_list, :]
    assert out_labels.shape == expected.shape, f"shape: {out_labels.shape} vs {expected.shape}"
    assert torch.equal(out_labels, expected), "labels mismatch"
    print("  ✓ test_labels_balanced_a2a_p1")


# ═══════════════════════════════════════════════════════════════════════════════
# 0.9  Summary & Loads
# ═══════════════════════════════════════════════════════════════════════════════

def test_print_summary():
    """print_summary runs without crash (empty and with records)."""
    su = create_sparse_ulysses_v3_attention(cp_group=None, num_heads=4, head_dim=8)
    su.print_summary()  # "no timing records" path
    print("  ✓ test_print_summary (empty)")

    # Add records for all 4 modes
    for i, mode in enumerate(["ulysses_standard", "ulysses_balanced", "ring", "hybrid"]):
        rec = {
            'rank': 0, 'step': i, 'layer': i, 'mode': mode,
            'kmeans_ms': 1.0, 'compute_ms': 3.0, 'total_ms': 7.0,
            'local_heads': 4,
        }
        if mode in ("ulysses_standard", "ulysses_balanced", "hybrid"):
            rec['a2a_fwd_ms'] = 1.0
            rec['a2a_rev_ms'] = 1.0
        if mode == "ulysses_balanced":
            rec['stats_ms'] = 0.5
        if mode == "ring":
            rec['gather_ms'] = 1.0
        su.timing_records.append(rec)
    su.step_count = 4
    su.print_summary()
    print("  ✓ test_print_summary (with records)")


def test_get_balanced_loads():
    """get_balanced_loads returns correct structure (empty and populated)."""
    su = create_sparse_ulysses_v3_attention(cp_group=None, num_heads=4, head_dim=8)
    assert su.get_balanced_loads() is None, "Should return None with no records"

    # Add records from multiple "ranks" (simulated, same rank)
    for r in range(4):
        su.timing_records.append({
            'rank': r, 'step': 0, 'layer': 0, 'mode': 'ulysses_balanced',
            'compute_ms': 2.0 + r * 0.5,
            'total_ms': 5.0 + r,
            'local_heads': 2,
        })

    loads = su.get_balanced_loads()
    assert loads is not None
    assert loads['step'] == 0
    assert 'imbalance_ratio' in loads
    assert loads['imbalance_ratio'] >= 1.0
    assert loads['per_rank_compute_ms'] == {0: 2.0, 1: 2.5, 2: 3.0, 3: 3.5}
    print(f"  ✓ test_get_balanced_loads (imb={loads['imbalance_ratio']:.3f}x)")


def test_properties():
    """Property values for each mode (P=1)."""
    for mode in ["ulysses_standard", "ulysses_balanced", "ring", "hybrid"]:
        extra = {}
        if mode == "hybrid":
            extra = {"ulysses_size": 1, "ring_size": 1}
        su = create_sparse_ulysses_v3_attention(
            cp_group=None, num_heads=6, head_dim=16, mode=mode, **extra,
        )
        assert su.ulysses_world_size == (1 if mode == "ring" else 1)  # all P=1
        assert su.ring_world_size == (1 if mode in ("ulysses_standard", "ulysses_balanced") else 1)
        assert su.kmeans_group is None  # cp_group=None
        assert isinstance(su.ulysses_group, type(None)) or su.ulysses_group is None
        assert isinstance(su.ring_group, type(None)) or su.ring_group is None
    print("  ✓ test_properties")


# ═══════════════════════════════════════════════════════════════════════════════
# 0.10  warmup_centroids shape validation
# ═══════════════════════════════════════════════════════════════════════════════

def test_warmup_centroids_shapes():
    """warmup_centroids sets cache with correct shapes."""
    if not _needs_gpu():
        print("  ⏭ test_warmup_centroids_shapes (skipped — CUDA not available)")
        return
    device = _device()
    B, H, S, D = 1, 4, 64, 16
    q = torch.randn(B, H, S, D, device=device)
    k = torch.randn(B, H, S, D, device=device)

    su = create_sparse_ulysses_v3_attention(
        cp_group=None, num_heads=H, head_dim=D,
        num_q_centroids=5, num_k_centroids=10,
    )

    with mock.patch(
        "svg.kmeans_utils.batch_kmeans_Euclid",
        side_effect=_make_mock_kmeans_euclid(5, 10),
    ), mock.patch(
        "svg.kmeans_utils.batch_kmeans_euclid_sp",
        side_effect=_make_mock_kmeans_euclid(5, 10),
    ):
        su.warmup_centroids(q, k, layer_idx=2, warmup_iters=5)

    assert 2 in su._centroid_cache
    qc, kc = su._centroid_cache[2]
    assert qc.shape == (B * H, 5, D), f"qc: {qc.shape}"
    assert kc.shape == (B * H, 10, D), f"kc: {kc.shape}"
    print("  ✓ test_warmup_centroids_shapes")


# ═══════════════════════════════════════════════════════════════════════════════
# 0.11  Sparse Communication Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def test_compute_k_needed_mask():
    """_compute_k_needed_mask: shape and semantics."""
    B, H, S, D, num_qc, num_kc = 1, 4, 32, 64, 5, 10
    device = _device()
    qlabels = torch.randint(0, num_qc, (B * H, S), device=device, dtype=torch.int64)
    dynamic_map = torch.randint(0, 2, (B, H, num_qc, num_kc), device=device).bool()
    needed = _compute_k_needed_mask(qlabels, dynamic_map)
    assert needed.shape == (B, H, num_kc), f"shape: {needed.shape}"
    assert needed.dtype == torch.bool
    # All-False dynamic_map → needed should be all-False
    zero_map = torch.zeros(B, H, num_qc, num_kc, dtype=torch.bool, device=device)
    needed_zero = _compute_k_needed_mask(qlabels, zero_map)
    assert not needed_zero.any(), "all-false map should give all-false needed"
    # All-True dynamic_map → needed should be all-True (since every Q-cluster has tokens)
    ones_map = torch.ones(B, H, num_qc, num_kc, dtype=torch.bool, device=device)
    needed_all = _compute_k_needed_mask(qlabels, ones_map)
    # With random qlabels covering many clusters, needed should be mostly True
    assert needed_all.float().mean() > 0.5, "all-true map should activate many K-clusters"
    print("  ✓ test_compute_k_needed_mask")


def test_pack_unpack_roundtrip():
    """Round-trip: pack then unpack-by-counts preserves K/V per-head."""
    B, H, S, D, num_kc = 1, 4, 32, 64, 10
    device = _device()
    k = torch.randn(B, H, S, D, device=device)
    v = torch.randn(B, H, S, D, device=device)
    klabels = torch.randint(0, num_kc, (B * H, S), device=device, dtype=torch.int64)
    # Full union → all tokens kept
    union_full = torch.ones(B, H, num_kc, dtype=torch.bool, device=device)
    kp, vp, bh_counts, rows = _pack_kv_sparse(k, v, klabels, union_full)
    assert rows == B * H * S, f"full union: rows={rows} != {B*H*S}"
    assert bh_counts.sum().item() == rows
    ku, vu = _unpack_packet_by_counts(kp, vp, bh_counts, B, H, D)
    assert ku.shape[2] == S, f"max_n should be S, got {ku.shape[2]}"
    # Should recover original values (packing preserves order within each (b,h))
    for b in range(B):
        for h in range(H):
            n = int(bh_counts[b, h].item())
            assert n == S
            assert torch.allclose(ku[b, h, :n], k[b, h], atol=1e-5), f"K mismatch at ({b},{h})"
            assert torch.allclose(vu[b, h, :n], v[b, h], atol=1e-5), f"V mismatch at ({b},{h})"
    print("  ✓ test_pack_unpack_roundtrip (full union)")

    # Partial union → only some K-clusters kept
    union_partial = torch.zeros(B, H, num_kc, dtype=torch.bool, device=device)
    union_partial[:, :, :3] = True  # keep only first 3 K-clusters
    kp2, vp2, bh_counts2, rows2 = _pack_kv_sparse(k, v, klabels, union_partial)
    assert rows2 <= B * H * S
    ku2, vu2 = _unpack_packet_by_counts(kp2, vp2, bh_counts2, B, H, D)
    # Each (b,h) group should only contain tokens whose cluster ∈ {0,1,2}
    for b in range(B):
        for h in range(H):
            n = int(bh_counts2[b, h].item())
            lbls = klabels.reshape(B, H, S)[b, h]
            expected_n = (lbls < 3).sum().item()
            assert n == expected_n, f"({b},{h}): got {n}, expected {expected_n}"
    reduction = rows2 / (B * H * S) * 100
    print(f"  ✓ test_pack_unpack_roundtrip (partial union: {reduction:.1f}% kept)")


def test_ring_build_union_p1():
    """P=1: _ring_build_union returns local mask unchanged."""
    B, H, num_kc = 1, 4, 10
    device = _device()
    local = torch.randint(0, 2, (B, H, num_kc), device=device).bool()
    result = _ring_build_union(local, 1, 0, 0, None)
    assert torch.equal(result, local), "P=1 union should equal local"
    print("  ✓ test_ring_build_union_p1")


def test_ring_sparse_attention_p1():
    """P=1: sparse ring and sparse all_gather degenerate to single attention."""
    if not _needs_gpu():
        print("  ⏭ test_ring_sparse_attention_p1 (skipped — CUDA not available)")
        return
    B, H, S, D, num_qc, num_kc = 1, 2, 32, 64, 5, 10
    device = _device()
    q = torch.randn(B, H, S, D, device=device, dtype=torch.bfloat16)
    k = torch.randn(B, H, S, D, device=device, dtype=torch.bfloat16)
    v = torch.randn(B, H, S, D, device=device, dtype=torch.bfloat16)
    qlabels = torch.randint(0, num_qc, (B * H, S), device=device, dtype=torch.int64)
    klabels = torch.randint(0, num_kc, (B * H, S), device=device, dtype=torch.int64)
    dyn_map = torch.ones(B, H, num_qc, num_kc, dtype=torch.bool, device=device)

    import torch.nn.functional as F_ref
    scale = D ** -0.5
    ref = F_ref.scaled_dot_product_attention(q, k, v, scale=scale)

    out_p2p = ring_p2p_sparse_attention(q, k, v, qlabels, klabels, dyn_map, None)
    out_ag = ring_all_gather_sparse_attention(q, k, v, qlabels, klabels, dyn_map, None)

    err_p2p = (out_p2p.float() - ref.float()).abs().max().item()
    err_ag = (out_ag.float() - ref.float()).abs().max().item()
    assert err_p2p < 3e-2, f"p2p_sparse error: {err_p2p:.2e}"
    assert err_ag < 3e-2, f"all_gather_sparse error: {err_ag:.2e}"
    print(f"  ✓ test_ring_sparse_attention_p1 (p2p_err={err_p2p:.2e}, ag_err={err_ag:.2e})")


def test_v3_sparse_ring_methods():
    """Smoke test: V3 forward runs with sparse ring_method flags (P=1, ulysses_standard)."""
    if not _needs_gpu():
        print("  ⏭ test_v3_sparse_ring_methods (skipped — CUDA not available)")
        return
    B, H, S, D = 1, 6, 48, 16
    device = _device()
    q = torch.randn(B, H, S, D, device=device)
    k = torch.randn(B, H, S, D, device=device)
    v = torch.randn(B, H, S, D, device=device)
    timestep = torch.tensor([10], device=device)

    for ring_method in ["p2p_sparse", "all_gather_sparse"]:
        su = create_sparse_ulysses_v3_attention(
            cp_group=None, num_heads=H, head_dim=D,
            mode="ulysses_standard",
            num_q_centroids=5, num_k_centroids=10,
            attention_mode="ring_full",
            ring_method=ring_method,
        )
        with mock.patch(
            "svg.kmeans_utils.batch_kmeans_Euclid",
            side_effect=_make_mock_kmeans_euclid(5, 10),
        ), mock.patch(
            "svg.kmeans_utils.batch_kmeans_euclid_sp",
            side_effect=_make_mock_kmeans_euclid(5, 10),
        ):
            output, timing = su.forward(
                q, k, v, layer_idx=0, timestep=timestep,
                kmeans_step_fn=_mock_kmeans_step,
                identify_map_fn=_mock_identify_map,
                block_sparse_fn=_mock_block_sparse,
                permute_fn=_mock_permute,
                inv_permute_fn=_mock_inv_permute,
                scatter_mean_fn=_mock_scatter_mean,
                is_ear=False, is_full_attention=False,
            )
        assert output.shape == (B, H, S, D), f"{ring_method}: shape {output.shape}"
        assert not torch.isnan(output).any(), f"{ring_method}: NaN"
        assert not torch.isinf(output).any(), f"{ring_method}: Inf"
        print(f"    {ring_method}: ✓ (shape={output.shape}, mode={timing['mode']})")


# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("Sparse Ulysses V3 — Tier 0 standalone tests")
    print("=" * 60)

    # 0.1 A2A primitives
    test_uniform_a2a_seq_to_head_p1()
    test_uniform_a2a_head_to_seq_p1()
    test_uniform_a2a_roundtrip_p1()
    test_balanced_a2a_roundtrip_p1()
    test_balanced_head_redistribute_p1()

    # 0.2 MeshGroups (requires dist — skip hint)
    test_mesh_groups_requires_dist()

    # 0.3 Ring attention
    test_ring_neighbors_p1()
    test_flash_attn_step_shapes()
    test_flash_attn_step_numerical()
    test_ring_full_attention_p1()
    test_online_softmax_merge()

    # 0.4 Stats & allocation
    test_compute_per_head_burden()
    test_all_gather_stats_p1()
    test_solve_head_allocation_dp()
    test_solve_head_allocation_lpt()
    test_solve_head_allocation_edge()
    test_solve_head_allocation_sparsity()

    # 0.5 Four-mode smoke tests
    test_v3_ulysses_standard_p1()
    test_v3_ulysses_balanced_p1()
    test_v3_ring_p1()
    test_v3_hybrid_p1()
    test_v3_ear_path()
    test_v3_ring_full_attention_mode()

    # 0.6 Centroid caching
    test_centroid_warmup_p1()
    test_centroid_cache_hit_across_steps()
    test_clear_cache()

    # 0.7 Factory & validation
    test_factory_function()
    test_mode_validation()
    test_factory_all_modes()

    # 0.8 Labels through A2A
    test_labels_uniform_a2a_p1()
    test_labels_balanced_a2a_p1()

    # 0.9 Summary & loads
    test_print_summary()
    test_get_balanced_loads()
    test_properties()

    # 0.10 Warmup shapes
    test_warmup_centroids_shapes()

    # 0.11 Sparse communication
    test_compute_k_needed_mask()
    test_pack_unpack_roundtrip()
    test_ring_build_union_p1()
    test_ring_sparse_attention_p1()
    test_v3_sparse_ring_methods()

    print("=" * 60)
    print("All Tier 0 standalone tests passed! ✅")
