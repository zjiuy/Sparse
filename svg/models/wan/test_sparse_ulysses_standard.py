"""
Standalone tests for Sparse Ulysses Standard (non-balanced baseline).

Single-process (CPU / single-GPU) tests validate the forward pass and
the P=1 identity behavior without needing torchrun.  Multi-GPU correctness
is validated by running the full SVG pipeline with --sparse_ulysses_standard.

Usage:
    python svg/models/wan/test_sparse_ulysses_standard.py
"""

import torch

from sparse_ulysses_standard import (
    StandardUlyssesAttention,
    create_standard_ulysses_attention,
)
from sparse_ulysses_v2 import (
    _uniform_a2a_seq_to_head,
    _uniform_a2a_head_to_seq,
)


# ── Fake / mock adapters for testing ──────────────────────────────────────────

def _mock_kmeans_step(q_full, k_full, layer_idx, init_centroids=None):
    """Fake K-Means: returns valid-shape labels, centroids, sizes."""
    B, H_loc, S, D = q_full.shape
    num_qc = 5
    num_kc = 10
    flat_BH = B * H_loc

    qlabels = torch.randint(0, num_qc, (flat_BH, S), device=q_full.device, dtype=torch.long)
    klabels = torch.randint(0, num_kc, (flat_BH, S), device=q_full.device, dtype=torch.long)
    qcentroids = torch.randn(flat_BH, num_qc, D, device=q_full.device, dtype=q_full.dtype)
    kcentroids = torch.randn(flat_BH, num_kc, D, device=q_full.device, dtype=q_full.dtype)
    qc_sizes = torch.ones(flat_BH, num_qc, device=q_full.device, dtype=torch.float) * (S // num_qc)
    kc_sizes = torch.ones(flat_BH, num_kc, device=q_full.device, dtype=torch.float) * (S // num_kc)
    qiter = torch.tensor(3)
    kiter = torch.tensor(3)

    return qlabels, qcentroids, qc_sizes, qiter, klabels, kcentroids, kc_sizes, kiter


def _mock_identify_map(qc_v, kc_v, qc_sz, kc_sz, p, min_kc):
    """Fake dynamic map: all True."""
    B, H_loc = qc_v.shape[0], qc_v.shape[1]
    qc = qc_v.shape[2]   # num_q_centroids
    kc = kc_v.shape[2]   # num_k_centroids (NOT qc_v.shape[3] which is D)
    return torch.ones(B, H_loc, qc, kc, dtype=torch.bool, device=qc_v.device)


def _mock_block_sparse(q_p, k_p, v_p, *a, **kw):
    """Fake block-sparse attention: scaled dot-product (works for SAP)."""
    B, H_loc, S, D = q_p.shape
    scale = D ** 0.5
    attn = torch.softmax(torch.matmul(q_p, k_p.transpose(-2, -1)) / scale, dim=-1)
    return torch.matmul(attn, v_p)


def _mock_permute(tensor, labels, dim, **kw):
    """Fake permute: identity (no-op)."""
    B, H, S, D = tensor.shape
    sorted_indices = torch.zeros(B * H, S, dtype=torch.long, device=tensor.device)
    return tensor.contiguous(), sorted_indices


def _mock_inv_permute(tensor, sorted_indices, dim):
    """Fake inverse permute: identity (no-op)."""
    return tensor


# ── Tests ─────────────────────────────────────────────────────────────────────


def test_p1_identity_shapes():
    """P=1: Standard Ulysses forward preserves input/output shapes."""
    B, H, S, D = 1, 6, 32, 16
    q = torch.randn(B, H, S, D)
    k = torch.randn(B, H, S, D)
    v = torch.randn(B, H, S, D)
    timestep = torch.tensor([0])

    su = StandardUlyssesAttention(
        cp_group=None,
        num_heads=H,
        head_dim=D,
        num_q_centroids=5,
        num_k_centroids=10,
    )

    output, timing = su.forward(
        q, k, v, layer_idx=0, timestep=timestep,
        kmeans_step_fn=_mock_kmeans_step,
        identify_map_fn=_mock_identify_map,
        block_sparse_fn=_mock_block_sparse,
        permute_fn=_mock_permute,
        inv_permute_fn=_mock_inv_permute,
        is_ear=False,
    )

    assert output.shape == (B, H, S, D), f"Expected {(B,H,S,D)}, got {output.shape}"
    assert timing['mode'] == 'standard_ulysses'
    assert 'a2a_fwd_ms' in timing and 'kmeans_ms' in timing
    assert 'compute_ms' in timing and 'a2a_rev_ms' in timing
    assert 'total_ms' in timing
    print("  ✓ test_p1_identity_shapes")


def test_standard_forward_sap():
    """P=1: Standard Ulysses SAP path produces valid output."""
    B, H, S, D = 1, 8, 64, 16
    q = torch.randn(B, H, S, D)
    k = torch.randn(B, H, S, D)
    v = torch.randn(B, H, S, D)
    timestep = torch.tensor([10])

    su = StandardUlyssesAttention(
        cp_group=None,
        num_heads=H,
        head_dim=D,
        num_q_centroids=5,
        num_k_centroids=10,
    )

    output, timing = su.forward(
        q, k, v, layer_idx=0, timestep=timestep,
        kmeans_step_fn=_mock_kmeans_step,
        identify_map_fn=_mock_identify_map,
        block_sparse_fn=_mock_block_sparse,
        permute_fn=_mock_permute,
        inv_permute_fn=_mock_inv_permute,
        is_ear=False,
    )

    assert output.shape == (B, H, S, D)
    assert not torch.isnan(output).any(), "Output contains NaN"
    assert not torch.isinf(output).any(), "Output contains Inf"
    assert len(su.timing_records) == 1
    print("  ✓ test_standard_forward_sap")


def test_standard_forward_ear():
    """P=1: Standard Ulysses EAR path produces valid output (GPU only — Triton kernels)."""
    if not torch.cuda.is_available():
        print("  ⏭ test_standard_forward_ear (skipped — CUDA not available)")
        return

    device = torch.device("cuda")
    B, H, S, D = 1, 4, 64, 64    # D>=16 required by Triton tl.dot
    q = torch.randn(B, H, S, D, device=device)
    k = torch.randn(B, H, S, D, device=device)
    v = torch.randn(B, H, S, D, device=device)
    timestep = torch.tensor([10], device=device)

    su = StandardUlyssesAttention(
        cp_group=None,
        num_heads=H,
        head_dim=D,
        num_q_centroids=5,
        num_k_centroids=10,
    )

    # Fake scatter_mean for EAR
    def _mock_scatter_mean(v_perm, kc_sizes):
        Bv, Hv, Sv, Dv = v_perm.shape
        num_kc = kc_sizes.shape[-1]
        return torch.randn(Bv * Hv, num_kc, Dv, device=v_perm.device, dtype=v_perm.dtype)

    output, timing = su.forward(
        q, k, v, layer_idx=0, timestep=timestep,
        kmeans_step_fn=_mock_kmeans_step,
        identify_map_fn=_mock_identify_map,
        block_sparse_fn=_mock_block_sparse,
        permute_fn=_mock_permute,
        inv_permute_fn=_mock_inv_permute,
        scatter_mean_fn=_mock_scatter_mean,
        is_ear=True,
    )

    assert output.shape == (B, H, S, D)
    assert not torch.isnan(output).any(), "Output contains NaN"
    print("  ✓ test_standard_forward_ear")


def test_centroid_warm_start():
    """Standard Ulysses uses warm-start: 2nd call at same layer gets cached centroids."""
    B, H, S, D = 1, 4, 32, 16
    q = torch.randn(B, H, S, D)
    k = torch.randn(B, H, S, D)
    v = torch.randn(B, H, S, D)
    timestep = torch.tensor([0])

    su = StandardUlyssesAttention(
        cp_group=None, num_heads=H, head_dim=D,
        num_q_centroids=5, num_k_centroids=10,
    )

    # First call at layer 0 → cold start (init_centroids=None from cache miss)
    tracked_inits = []
    def tracking_kmeans(q_full, k_full, layer_idx, init_centroids=None):
        tracked_inits.append((layer_idx, init_centroids is not None))
        return _mock_kmeans_step(q_full, k_full, layer_idx, init_centroids)

    su.forward(q, k, v, layer_idx=0, timestep=timestep,
               kmeans_step_fn=tracking_kmeans, identify_map_fn=_mock_identify_map,
               block_sparse_fn=_mock_block_sparse, permute_fn=_mock_permute,
               inv_permute_fn=_mock_inv_permute, is_ear=False)

    # Second call at layer 0 → warm start (cache hit)
    su.forward(q, k, v, layer_idx=0, timestep=timestep,
               kmeans_step_fn=tracking_kmeans, identify_map_fn=_mock_identify_map,
               block_sparse_fn=_mock_block_sparse, permute_fn=_mock_permute,
               inv_permute_fn=_mock_inv_permute, is_ear=False)

    # Different layer → cold start again
    su.forward(q, k, v, layer_idx=1, timestep=timestep,
               kmeans_step_fn=tracking_kmeans, identify_map_fn=_mock_identify_map,
               block_sparse_fn=_mock_block_sparse, permute_fn=_mock_permute,
               inv_permute_fn=_mock_inv_permute, is_ear=False)

    assert len(tracked_inits) == 3
    assert tracked_inits[0] == (0, False), f"1st call L=0 should be cold: {tracked_inits[0]}"
    assert tracked_inits[1] == (0, True),  f"2nd call L=0 should be warm: {tracked_inits[1]}"
    assert tracked_inits[2] == (1, False), f"1st call L=1 should be cold: {tracked_inits[2]}"
    print("  ✓ test_centroid_warm_start")


def test_timing_records_populated():
    """After forward, timing_records has one entry with expected keys."""
    B, H, S, D = 1, 4, 32, 8
    q = torch.randn(B, H, S, D)
    k = torch.randn(B, H, S, D)
    v = torch.randn(B, H, S, D)
    timestep = torch.tensor([0])

    su = StandardUlyssesAttention(
        cp_group=None, num_heads=H, head_dim=D,
        num_q_centroids=5, num_k_centroids=10,
    )

    _, _ = su.forward(
        q, k, v, layer_idx=0, timestep=timestep,
        kmeans_step_fn=_mock_kmeans_step,
        identify_map_fn=_mock_identify_map,
        block_sparse_fn=_mock_block_sparse,
        permute_fn=_mock_permute,
        inv_permute_fn=_mock_inv_permute,
        is_ear=False,
    )

    recs = su.timing_records
    assert len(recs) == 1, f"Expected 1 record, got {len(recs)}"
    r = recs[0]
    expected_keys = {'rank', 'step', 'layer', 'mode', 'a2a_fwd_ms',
                     'kmeans_ms', 'compute_ms', 'a2a_rev_ms', 'total_ms', 'local_heads'}
    assert expected_keys.issubset(set(r.keys())), \
        f"Missing keys: {expected_keys - set(r.keys())}"
    assert r['mode'] == 'standard_ulysses'
    assert r['step'] == 0
    assert r['layer'] == 0
    assert r['local_heads'] == H
    print("  ✓ test_timing_records_populated")


def test_uniform_a2a_roundtrip():
    """P=1: _uniform_a2a_seq_to_head → _uniform_a2a_head_to_seq is identity."""
    B, H, S, D = 1, 8, 64, 16
    x = torch.randn(B, H, S, D)
    fwd = _uniform_a2a_seq_to_head(x, cp_group=None)
    assert fwd.shape == (B, H, S, D), f"P=1 fwd shape: {fwd.shape} != {(B, H, S, D)}"
    rev = _uniform_a2a_head_to_seq(fwd, cp_group=None)
    assert torch.allclose(x, rev), "P=1 round-trip failed"
    print("  ✓ test_uniform_a2a_roundtrip")


def test_factory_function():
    """create_standard_ulysses_attention returns a StandardUlyssesAttention."""
    su = create_standard_ulysses_attention(
        cp_group=None,
        num_heads=32,
        head_dim=128,
    )
    assert isinstance(su, StandardUlyssesAttention)
    assert su.H == 32
    assert su.D == 128
    assert su.world_size == 1
    print("  ✓ test_factory_function")


def test_print_summary():
    """print_summary runs without error (even with no records)."""
    su = StandardUlyssesAttention(
        cp_group=None, num_heads=4, head_dim=8,
        num_q_centroids=2, num_k_centroids=4,
    )
    su.print_summary()  # Should print "no timing records" without crashing
    print("  ✓ test_print_summary (no records)")

    # Add a fake record and print again
    su.timing_records.append({
        'rank': 0, 'step': 0, 'layer': 0, 'mode': 'standard_ulysses',
        'a2a_fwd_ms': 1.0, 'kmeans_ms': 2.0, 'compute_ms': 3.0,
        'a2a_rev_ms': 1.0, 'total_ms': 7.0, 'local_heads': 4,
    })
    su.print_summary()  # Should print full summary
    print("  ✓ test_print_summary (with records)")


# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("Sparse Ulysses Standard — standalone tests")
    test_p1_identity_shapes()
    test_standard_forward_sap()
    test_standard_forward_ear()
    test_centroid_warm_start()
    test_timing_records_populated()
    test_uniform_a2a_roundtrip()
    test_factory_function()
    test_print_summary()
    print("=" * 60)
    print("All Standard Ulysses standalone tests passed! ✅")
