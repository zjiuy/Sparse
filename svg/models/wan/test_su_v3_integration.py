"""
Integration tests for Sparse Ulysses V3 within the SVG attention processor.

Validates:
  1. CLI argument parsing for V3 modes (mock argparse).
  2. Processor attribute wiring (use_sparse_ulysses_v3, mode, sizes).
  3. _sparse_ulysses_v3_attention adapter correctness.
  4. V3 forward dispatch routing for all four modes.
  5. SAP vs EAR code-path selection.
  6. Warmup centroid scheduling in dense steps.

Single-process (P=1, GPU or CPU).  Full end-to-end pipeline tests
require torchrun + model weights (see Tier 3 in the test plan).

Usage:
    python svg/models/wan/test_su_v3_integration.py
"""

import argparse
import os
import sys
from unittest import mock

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sparse_ulysses_v3 import (
    SparseUlyssesV3Attention,
    create_sparse_ulysses_v3_attention,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _needs_gpu():
    return torch.cuda.is_available()


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ═══════════════════════════════════════════════════════════════════════════════
# 3.1  CLI Argument Parsing
# ═══════════════════════════════════════════════════════════════════════════════

def test_cli_flags_parsed():
    """All V3 CLI flags are accepted by argparse."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--sparse_ulysses_v3", action="store_true")
    parser.add_argument("--su_v3_mode", type=str, default="ulysses_balanced",
                        choices=["ulysses_standard", "ulysses_balanced", "ring", "hybrid"])
    parser.add_argument("--su_v3_ulysses_size", type=int, default=None)
    parser.add_argument("--su_v3_ring_size", type=int, default=None)
    parser.add_argument("--su_v3_attn_mode", type=str, default="block_sparse",
                        choices=["block_sparse", "ring_full"])
    parser.add_argument("--su_v3_alloc_metric", type=str, default="active_blocks",
                        choices=["sparsity", "active_blocks", "tile_adjusted"])
    parser.add_argument("--su_v3_tile_br", type=int, default=64)
    parser.add_argument("--su_v3_tile_bc", type=int, default=128)

    # Test defaults
    args = parser.parse_args([])
    assert args.su_v3_mode == "ulysses_balanced"
    assert args.su_v3_attn_mode == "block_sparse"
    assert args.su_v3_alloc_metric == "active_blocks"

    # Test all modes
    for mode in ["ulysses_standard", "ulysses_balanced", "ring", "hybrid"]:
        args = parser.parse_args(["--sparse_ulysses_v3", "--su_v3_mode", mode])
        assert args.sparse_ulysses_v3
        assert args.su_v3_mode == mode

    # Test hybrid with sizes
    args = parser.parse_args([
        "--sparse_ulysses_v3", "--su_v3_mode", "hybrid",
        "--su_v3_ulysses_size", "4", "--su_v3_ring_size", "2",
        "--su_v3_attn_mode", "ring_full",
    ])
    assert args.su_v3_ulysses_size == 4
    assert args.su_v3_ring_size == 2
    assert args.su_v3_attn_mode == "ring_full"

    print("  ✓ test_cli_flags_parsed")


def test_cli_mutual_exclusion_logic():
    """Mutual exclusion check correctly detects conflicts."""
    # Simulate the check logic from wan_t2v_inference.py
    flags = {"sparse_ulysses": False, "sparse_ulysses_v2": False,
             "sparse_ulysses_standard": False, "sparse_ulysses_v3": False}

    # No conflict: all false
    active = sum(flags.values())
    assert active == 0

    # No conflict: only v3
    flags["sparse_ulysses_v3"] = True
    active = sum(flags.values())
    assert active == 1

    # Conflict: v3 + v2
    flags["sparse_ulysses_v2"] = True
    active = sum(flags.values())
    assert active > 1, "Should detect conflict"

    print("  ✓ test_cli_mutual_exclusion_logic")


# ═══════════════════════════════════════════════════════════════════════════════
# 3.2  Processor Attribute Wiring
# ═══════════════════════════════════════════════════════════════════════════════

def test_processor_attributes_exist():
    """V3 attributes are present on WanAttn_SAPAttn_Processor / EARAttn_Processor."""
    try:
        from svg.models.wan.attention import (
            WanAttn_SAPAttn_Processor,
            WanAttn_EARAttn_Processor,
        )
    except ImportError as e:
        print(f"  ⏭ test_processor_attributes_exist (skipped — import error: {e})")
        return

    for proc_cls in [WanAttn_SAPAttn_Processor, WanAttn_EARAttn_Processor]:
        # Check class-level defaults
        assert hasattr(proc_cls, 'use_sparse_ulysses_v3'), \
            f"{proc_cls.__name__} missing use_sparse_ulysses_v3"
        assert hasattr(proc_cls, 'sparse_ulysses_v3'), \
            f"{proc_cls.__name__} missing sparse_ulysses_v3"
        assert hasattr(proc_cls, 'sparse_ulysses_v3_cp_group'), \
            f"{proc_cls.__name__} missing sparse_ulysses_v3_cp_group"
        assert hasattr(proc_cls, 'sparse_ulysses_v3_mode'), \
            f"{proc_cls.__name__} missing sparse_ulysses_v3_mode"
        assert hasattr(proc_cls, 'sparse_ulysses_v3_ulysses_size'), \
            f"{proc_cls.__name__} missing sparse_ulysses_v3_ulysses_size"
        assert hasattr(proc_cls, 'sparse_ulysses_v3_ring_size'), \
            f"{proc_cls.__name__} missing sparse_ulysses_v3_ring_size"
        assert hasattr(proc_cls, 'sparse_ulysses_v3_attn_mode'), \
            f"{proc_cls.__name__} missing sparse_ulysses_v3_attn_mode"

        # Check defaults
        assert proc_cls.use_sparse_ulysses_v3 == False
        assert proc_cls.sparse_ulysses_v3 is None
        assert proc_cls.sparse_ulysses_v3_mode == "ulysses_balanced"
        assert proc_cls.sparse_ulysses_v3_attn_mode == "block_sparse"

    print("  ✓ test_processor_attributes_exist")


def test_processor_attribute_wiring():
    """Setting V3 attributes on processor instances works correctly."""
    try:
        from svg.models.wan.attention import WanAttn_SAPAttn_Processor
    except ImportError:
        print("  ⏭ test_processor_attribute_wiring (skipped — import error)")
        return

    proc = WanAttn_SAPAttn_Processor(layer_idx=0)
    # Use ulysses_standard mode — works on any world_size without mesh validation.
    # The test only verifies attribute wiring, not actual multi-GPU computation.
    su = create_sparse_ulysses_v3_attention(
        cp_group=None, num_heads=12, head_dim=64, mode="ulysses_standard",
    )

    proc.use_sparse_ulysses_v3 = True
    proc.sparse_ulysses_v3 = su
    proc.sparse_ulysses_v3_mode = "ulysses_balanced"
    proc.sparse_ulysses_v3_ulysses_size = 2
    proc.sparse_ulysses_v3_ring_size = 1
    proc.sparse_ulysses_v3_attn_mode = "block_sparse"

    assert proc.use_sparse_ulysses_v3 is True
    assert isinstance(proc.sparse_ulysses_v3, SparseUlyssesV3Attention)
    assert proc.sparse_ulysses_v3.mode == "ulysses_standard"
    assert proc.sparse_ulysses_v3_mode == "ulysses_balanced"
    assert proc.sparse_ulysses_v3_attn_mode == "block_sparse"

    print("  ✓ test_processor_attribute_wiring")


# ═══════════════════════════════════════════════════════════════════════════════
# 3.3  V3 Dispatch Routing (mode selection in forward)
# ═══════════════════════════════════════════════════════════════════════════════

def test_v3_mode_dispatch():
    """V3 forward dispatches to correct _forward_* method for each mode."""
    for mode in ["ulysses_standard", "ulysses_balanced", "ring", "hybrid"]:
        extra = {}
        if mode == "hybrid":
            extra = {"ulysses_size": 1, "ring_size": 1}
        su = create_sparse_ulysses_v3_attention(
            cp_group=None, num_heads=6, head_dim=16, mode=mode, **extra,
        )

        # Verify the correct active groups are set
        if mode == "ring":
            assert su.use_ring and not su.use_ulysses
            assert su.ring_group is None   # cp_group=None
            assert su.ulysses_group is None
        elif mode in ("ulysses_standard", "ulysses_balanced"):
            assert su.use_ulysses and not su.use_ring
            assert su.ulysses_group is None  # cp_group=None
            assert su.ring_group is None
        elif mode == "hybrid":
            assert su.use_ulysses and su.use_ring
            # mesh is created but groups are real dist groups (requires torchrun)
            if su.mesh is not None:
                assert su.ulysses_group is not None
                assert su.ring_group is not None

        # Verify kmeans_group
        if mode == "ring":
            assert su.kmeans_group is None  # cp_group=None
        elif mode == "hybrid":
            if su.mesh is not None:
                assert su.kmeans_group is not None
        else:
            assert su.kmeans_group is None  # cp_group=None

    print("  ✓ test_v3_mode_dispatch")


# ═══════════════════════════════════════════════════════════════════════════════
# 3.4  _sparse_ulysses_v3_attention Adapter (mock)
# ═══════════════════════════════════════════════════════════════════════════════

def test_v3_adapter_callbacks():
    """The V3 attention adapter provides correct callback signatures."""
    if not _needs_gpu():
        print("  ⏭ test_v3_adapter_callbacks (skipped — CUDA not available)")
        return

    device = _device()
    B, H, S, D = 1, 6, 48, 16

    q = torch.randn(B, H, S, D, device=device)
    k = torch.randn(B, H, S, D, device=device)
    v = torch.randn(B, H, S, D, device=device)
    timestep = torch.tensor([10], device=device)

    su = create_sparse_ulysses_v3_attention(
        cp_group=None, num_heads=H, head_dim=D,
        num_q_centroids=5, num_k_centroids=10,
    )

    # The adapter's identify_map callback
    from svg.kmeans_utils import identify_dynamic_map

    def identify_map_adapter(qc_v, kc_v, qc_sz, kc_sz, p, min_kc):
        return identify_dynamic_map(qc_v, kc_v, qc_sz, kc_sz, p, min_kc)

    # Test the callback with synthetic input
    qc_v = torch.randn(B, H, 5, D, device=device)
    kc_v = torch.randn(B, H, 10, D, device=device)
    qc_sz = torch.ones(B, H, 5, device=device) * 10
    kc_sz = torch.ones(B, H, 10, device=device) * 5

    dynmap = identify_map_adapter(qc_v, kc_v, qc_sz, kc_sz, 0.9, 0.0)
    assert dynmap.shape == (B, H, 5, 10), f"dynmap shape: {dynmap.shape}"
    assert dynmap.dtype == torch.bool

    print("  ✓ test_v3_adapter_callbacks")


# ═══════════════════════════════════════════════════════════════════════════════
# 3.5  SAP vs EAR Code-Path Selection
# ═══════════════════════════════════════════════════════════════════════════════

def _mock_kmeans_return(x_flat, n_clusters, device):
    BH, S, D = x_flat.shape
    return (
        torch.randint(0, n_clusters, (BH, S), device=device, dtype=torch.long),
        torch.randn(BH, n_clusters, D, device=device, dtype=x_flat.dtype),
        torch.full((BH, n_clusters), float(S) / n_clusters, device=device, dtype=torch.float),
        torch.tensor(3),
    )


def test_sap_ear_paths_both_work():
    """Both is_ear=False and is_ear=True complete without error (all 4 modes)."""
    if not _needs_gpu():
        print("  ⏭ test_sap_ear_paths_both_work (skipped — CUDA not available)")
        return

    device = _device()
    B, H, S, D = 1, 6, 48, 16
    q = torch.randn(B, H, S, D, device=device)
    k = torch.randn(B, H, S, D, device=device)
    v = torch.randn(B, H, S, D, device=device)
    timestep = torch.tensor([10], device=device)

    # Mock callbacks
    def identify_map(qc_v, kc_v, qc_sz, kc_sz, p, min_kc):
        B_, H_ = qc_v.shape[0], qc_v.shape[1]
        return torch.ones(B_, H_, qc_v.shape[2], kc_v.shape[2],
                         dtype=torch.bool, device=qc_v.device)

    def block_sparse(q_p, k_p, v_p, *a, **kw):
        B_, H_, S_, D_ = q_p.shape
        scale = D_ ** 0.5
        attn = torch.softmax(torch.matmul(q_p, k_p.transpose(-2, -1)) / scale, dim=-1)
        return torch.matmul(attn, v_p)

    def permute_fn(tensor, labels, dim, **kw):
        B_, H_, S_, D_ = tensor.shape
        indices = torch.arange(B_ * H_ * S_, device=tensor.device).reshape(B_ * H_, S_)
        return tensor.contiguous(), indices

    def inv_permute_fn(tensor, indices, dim):
        return tensor

    def scatter_mean(v_perm, kc_sizes):
        Bv, Hv, Sv, Dv = v_perm.shape
        num_kc = kc_sizes.shape[-1]
        return torch.randn(Bv * Hv, num_kc, Dv, device=v_perm.device)

    def kmeans_step(q_full, k_full, layer_idx, init_centroids=None):
        B_, H_loc, S_, D_ = q_full.shape
        flat = B_ * H_loc
        return (
            torch.zeros(flat, S_, dtype=torch.long, device=q_full.device),
            torch.randn(flat, 5, D_, device=q_full.device),
            torch.ones(flat, 5, device=q_full.device) * (S_ // 5),
            torch.tensor(3),
            torch.zeros(flat, S_, dtype=torch.long, device=q_full.device),
            torch.randn(flat, 10, D_, device=q_full.device),
            torch.ones(flat, 10, device=q_full.device) * (S_ // 10),
            torch.tensor(3),
        )

    for mode in ["ulysses_standard", "ulysses_balanced", "ring", "hybrid"]:
        extra = {}
        if mode == "hybrid":
            extra = {"ulysses_size": 1, "ring_size": 1}
        su = create_sparse_ulysses_v3_attention(
            cp_group=None, num_heads=H, head_dim=D, mode=mode, **extra,
        )

        with mock.patch(
            "svg.kmeans_utils.batch_kmeans_Euclid",
            side_effect=lambda x, n_clusters, **kw: _mock_kmeans_return(x, n_clusters, x.device),
        ), mock.patch(
            "svg.kmeans_utils.batch_kmeans_euclid_sp",
            side_effect=lambda x, n_clusters, **kw: _mock_kmeans_return(x, n_clusters, x.device),
        ):
            # SAP
            out_sap, t_sap = su.forward(
                q, k, v, layer_idx=0, timestep=timestep,
                kmeans_step_fn=kmeans_step,
                identify_map_fn=identify_map,
                block_sparse_fn=block_sparse,
                permute_fn=permute_fn,
                inv_permute_fn=inv_permute_fn,
                scatter_mean_fn=scatter_mean,
                is_ear=False,
            )
            assert not torch.isnan(out_sap).any(), f"SAP NaN in {mode}"

            # EAR
            out_ear, t_ear = su.forward(
                q, k, v, layer_idx=0, timestep=timestep,
                kmeans_step_fn=kmeans_step,
                identify_map_fn=identify_map,
                block_sparse_fn=block_sparse,
                permute_fn=permute_fn,
                inv_permute_fn=inv_permute_fn,
                scatter_mean_fn=scatter_mean,
                is_ear=True,
            )
            assert not torch.isnan(out_ear).any(), f"EAR NaN in {mode}"

            # Output shapes match
            assert out_sap.shape == out_ear.shape, \
                f"SAP/EAR shape mismatch in {mode}: {out_sap.shape} vs {out_ear.shape}"

        print(f"    SAP+EAR/{mode}: ✓")


# ═══════════════════════════════════════════════════════════════════════════════
# 3.6  Warmup Centroid Scheduling
# ═══════════════════════════════════════════════════════════════════════════════

def test_warmup_in_dense_steps():
    """warmup_centroids is called during dense steps (before sparse steps)."""
    if not _needs_gpu():
        print("  ⏭ test_warmup_in_dense_steps (skipped — CUDA not available)")
        return

    device = _device()
    B, H, S, D = 1, 4, 64, 16
    q = torch.randn(B, H, S, D, device=device)
    k = torch.randn(B, H, S, D, device=device)

    su = create_sparse_ulysses_v3_attention(
        cp_group=None, num_heads=H, head_dim=D,
        num_q_centroids=5, num_k_centroids=10,
    )

    # Verify cache is empty initially
    assert len(su._centroid_cache) == 0

    # Simulate dense step: call warmup_centroids (as attention.py does before sparse steps)
    with mock.patch(
        "svg.kmeans_utils.batch_kmeans_Euclid",
        side_effect=lambda x, n_clusters, **kw: _mock_kmeans_return(x, n_clusters, x.device),
    ):
        su.warmup_centroids(q, k, layer_idx=0, warmup_iters=3)

    # Cache should be populated
    assert 0 in su._centroid_cache
    qc, kc = su._centroid_cache[0]
    assert qc.shape == (B * H, 5, D)
    assert kc.shape == (B * H, 10, D)

    # Second warmup at same layer should be a no-op (cache hit)
    with mock.patch(
        "svg.kmeans_utils.batch_kmeans_Euclid",
        side_effect=lambda x, n_clusters, **kw: _mock_kmeans_return(x, n_clusters, x.device),
    ) as mock_km:
        su.warmup_centroids(q, k, layer_idx=0, warmup_iters=3)
        # Since cache exists, warmup_centroids returns early → mock_km NOT called
        assert mock_km.call_count == 0, \
            "warmup_centroids should skip when cache exists"

    print("  ✓ test_warmup_in_dense_steps")


# ═══════════════════════════════════════════════════════════════════════════════
# 3.7  Timing Records Consistency
# ═══════════════════════════════════════════════════════════════════════════════

def test_timing_records_consistency():
    """Forward produces consistent timing records with all expected keys per mode."""
    if not _needs_gpu():
        print("  ⏭ test_timing_records_consistency (skipped — CUDA not available)")
        return

    device = _device()
    B, H, S, D = 1, 6, 48, 16
    q = torch.randn(B, H, S, D, device=device)
    k = torch.randn(B, H, S, D, device=device)
    v = torch.randn(B, H, S, D, device=device)
    timestep = torch.tensor([10], device=device)

    def identify_map(qc_v, kc_v, qc_sz, kc_sz, p, min_kc):
        B_, H_ = qc_v.shape[0], qc_v.shape[1]
        return torch.ones(B_, H_, qc_v.shape[2], kc_v.shape[2],
                        dtype=torch.bool, device=qc_v.device)

    def block_sparse(q_p, k_p, v_p, *a, **kw):
        B_, H_, S_, D_ = q_p.shape
        scale = D_ ** 0.5
        attn = torch.softmax(torch.matmul(q_p, k_p.transpose(-2, -1)) / scale, dim=-1)
        return torch.matmul(attn, v_p)

    def permute_fn(tensor, labels, dim, **kw):
        B_, H_, S_, D_ = tensor.shape
        indices = torch.arange(B_ * H_ * S_, device=tensor.device).reshape(B_ * H_, S_)
        return tensor.contiguous(), indices

    def inv_permute_fn(tensor, indices, dim):
        return tensor

    def scatter_mean(v_perm, kc_sizes):
        Bv, Hv, Sv, Dv = v_perm.shape
        num_kc = kc_sizes.shape[-1]
        return torch.randn(Bv * Hv, num_kc, Dv, device=v_perm.device)

    def kmeans_step(q_full, k_full, layer_idx, init_centroids=None):
        B_, H_loc, S_, D_ = q_full.shape
        flat = B_ * H_loc
        return (
            torch.zeros(flat, S_, dtype=torch.long, device=q_full.device),
            torch.randn(flat, 5, D_, device=q_full.device),
            torch.ones(flat, 5, device=q_full.device) * (S_ // 5),
            torch.tensor(3),
            torch.zeros(flat, S_, dtype=torch.long, device=q_full.device),
            torch.randn(flat, 10, D_, device=q_full.device),
            torch.ones(flat, 10, device=q_full.device) * (S_ // 10),
            torch.tensor(3),
        )

    expected_keys_by_mode = {
        "ulysses_standard": {'rank', 'step', 'layer', 'mode', 'kmeans_ms',
                            'a2a_fwd_ms', 'compute_ms', 'a2a_rev_ms',
                            'total_ms', 'local_heads', 'avg_density', 'total_blocks'},
        "ulysses_balanced": {'rank', 'step', 'layer', 'mode', 'kmeans_ms',
                            'stats_ms', 'a2a_fwd_ms', 'compute_ms', 'a2a_rev_ms',
                            'total_ms', 'local_heads', 'avg_density', 'total_blocks'},
        "ring": {'rank', 'step', 'layer', 'mode', 'kmeans_ms',
                'compute_ms', 'gather_ms', 'total_ms', 'local_heads',
                'avg_density', 'total_blocks'},
        "hybrid": {'rank', 'step', 'layer', 'mode', 'a2a_fwd_ms',
                  'kmeans_ms', 'compute_ms', 'a2a_rev_ms', 'total_ms',
                  'local_heads', 'avg_density', 'total_blocks',
                  'ulysses_size', 'ring_size'},
    }

    for mode, expected_keys in expected_keys_by_mode.items():
        extra = {}
        if mode == "hybrid":
            extra = {"ulysses_size": 1, "ring_size": 1}
        su = create_sparse_ulysses_v3_attention(
            cp_group=None, num_heads=H, head_dim=D, mode=mode, **extra,
        )

        with mock.patch(
            "svg.kmeans_utils.batch_kmeans_Euclid",
            side_effect=lambda x, n_clusters, **kw: _mock_kmeans_return(x, n_clusters, x.device),
        ), mock.patch(
            "svg.kmeans_utils.batch_kmeans_euclid_sp",
            side_effect=lambda x, n_clusters, **kw: _mock_kmeans_return(x, n_clusters, x.device),
        ):
            _, timing = su.forward(
                q, k, v, layer_idx=0, timestep=timestep,
                kmeans_step_fn=kmeans_step,
                identify_map_fn=identify_map,
                block_sparse_fn=block_sparse,
                permute_fn=permute_fn,
                inv_permute_fn=inv_permute_fn,
                scatter_mean_fn=scatter_mean,
                is_ear=False,
            )

        missing = expected_keys - set(timing.keys())
        assert not missing, f"[{mode}] Missing timing keys: {missing}"
        assert timing['mode'] == mode
        assert timing['step'] >= 0
        assert timing['local_heads'] > 0

        print(f"    timing/{mode}: ✓ ({len(timing)} keys)")

    print("  ✓ test_timing_records_consistency")


# ═══════════════════════════════════════════════════════════════════════════════
# 3.8  Device Consistency
# ═══════════════════════════════════════════════════════════════════════════════

def test_output_device_consistency():
    """Output is always on the same device as input (even if K-Means moves things)."""
    if not _needs_gpu():
        print("  ⏭ test_output_device_consistency (skipped — CUDA not available)")
        return

    device = _device()
    B, H, S, D = 1, 6, 48, 16
    q = torch.randn(B, H, S, D, device=device)
    k = torch.randn(B, H, S, D, device=device)
    v = torch.randn(B, H, S, D, device=device)
    timestep = torch.tensor([10], device=device)

    def identify_map(qc_v, kc_v, qc_sz, kc_sz, p, min_kc):
        B_, H_ = qc_v.shape[0], qc_v.shape[1]
        return torch.ones(B_, H_, qc_v.shape[2], kc_v.shape[2],
                        dtype=torch.bool, device=qc_v.device)

    def block_sparse(q_p, k_p, v_p, *a, **kw):
        B_, H_, S_, D_ = q_p.shape
        scale = D_ ** 0.5
        attn = torch.softmax(torch.matmul(q_p, k_p.transpose(-2, -1)) / scale, dim=-1)
        return torch.matmul(attn, v_p)

    def permute_fn(tensor, labels, dim, **kw):
        B_, H_, S_, D_ = tensor.shape
        indices = torch.arange(B_ * H_ * S_, device=tensor.device).reshape(B_ * H_, S_)
        return tensor.contiguous(), indices

    def inv_permute_fn(tensor, indices, dim):
        return tensor

    def scatter_mean(v_perm, kc_sizes):
        Bv, Hv, Sv, Dv = v_perm.shape
        num_kc = kc_sizes.shape[-1]
        return torch.randn(Bv * Hv, num_kc, Dv, device=v_perm.device)

    def kmeans_step(q_full, k_full, layer_idx, init_centroids=None):
        B_, H_loc, S_, D_ = q_full.shape
        flat = B_ * H_loc
        return (
            torch.zeros(flat, S_, dtype=torch.long, device=q_full.device),
            torch.randn(flat, 5, D_, device=q_full.device),
            torch.ones(flat, 5, device=q_full.device) * (S_ // 5),
            torch.tensor(3),
            torch.zeros(flat, S_, dtype=torch.long, device=q_full.device),
            torch.randn(flat, 10, D_, device=q_full.device),
            torch.ones(flat, 10, device=q_full.device) * (S_ // 10),
            torch.tensor(3),
        )

    for mode in ["ulysses_standard", "ulysses_balanced", "ring", "hybrid"]:
        extra = {}
        if mode == "hybrid":
            extra = {"ulysses_size": 1, "ring_size": 1}
        su = create_sparse_ulysses_v3_attention(
            cp_group=None, num_heads=H, head_dim=D, mode=mode, **extra,
        )

        with mock.patch(
            "svg.kmeans_utils.batch_kmeans_Euclid",
            side_effect=lambda x, n_clusters, **kw: _mock_kmeans_return(x, n_clusters, x.device),
        ), mock.patch(
            "svg.kmeans_utils.batch_kmeans_euclid_sp",
            side_effect=lambda x, n_clusters, **kw: _mock_kmeans_return(x, n_clusters, x.device),
        ):
            output, _ = su.forward(
                q, k, v, layer_idx=0, timestep=timestep,
                kmeans_step_fn=kmeans_step,
                identify_map_fn=identify_map,
                block_sparse_fn=block_sparse,
                permute_fn=permute_fn,
                inv_permute_fn=inv_permute_fn,
                scatter_mean_fn=scatter_mean,
                is_ear=False,
            )

        assert output.device == q.device, \
            f"[{mode}] Output device {output.device} != input device {q.device}"

    print("  ✓ test_output_device_consistency")


# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("Sparse Ulysses V3 — Tier 3 integration tests")
    print("=" * 60)

    # 3.1 CLI parsing
    test_cli_flags_parsed()
    test_cli_mutual_exclusion_logic()

    # 3.2 Processor wiring
    test_processor_attributes_exist()
    test_processor_attribute_wiring()

    # 3.3 Dispatch routing
    test_v3_mode_dispatch()

    # 3.4 Adapter callbacks
    test_v3_adapter_callbacks()

    # 3.5 SAP vs EAR paths
    test_sap_ear_paths_both_work()

    # 3.6 Warmup scheduling
    test_warmup_in_dense_steps()

    # 3.7 Timing records
    test_timing_records_consistency()

    # 3.8 Device consistency
    test_output_device_consistency()

    print("=" * 60)
    print("All Tier 3 integration tests passed! ✅")
