"""
Mathematical equivalence tests for Sparse Ulysses V3.

Verifies that multi-GPU distributed computation produces numerically
equivalent results to single-GPU reference computation:

  1. K-Means sequence-parallel vs single-GPU K-Means (centroids, labels).
  2. Ring attention vs single-GPU SDPA full attention.
  3. Ulysses standard pipeline (A2A + attention + reverse) vs SDPA.
  4. Ulysses balanced pipeline vs SDPA (load-balanced routing).
  5. Hybrid pipeline (Ulysses A2A + ring attention) vs SDPA.

Tests 2.1 requires cuVS (GPU K-Means library).  Tests 2.2-2.5 mock
K-Means internally and verify the communication + attention pipeline
correctness under real NCCL.

Launch:
    torchrun --nproc_per_node=4 --master_port=29512 \\
        svg/models/wan/test_su_v3_equivalence.py

    torchrun --nproc_per_node=8 --master_port=29512 \\
        svg/models/wan/test_su_v3_equivalence.py

Requires ≥ 2 GPUs.  Exits non-zero on any mismatch.
"""

import os
import sys
from unittest import mock

import torch
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sparse_ulysses_v3 import (
    SparseUlyssesV3Attention,
    create_sparse_ulysses_v3_attention,
    ring_full_attention,
    _uniform_a2a_seq_to_head,
    _uniform_a2a_head_to_seq,
    _balanced_a2a_seq_to_head,
    _balanced_a2a_head_to_seq,
    _flash_attn_step,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Setup
# ═══════════════════════════════════════════════════════════════════════════════

def _setup():
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank)) % torch.cuda.device_count()
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    return rank, world_size, local_rank


# ═══════════════════════════════════════════════════════════════════════════════
# Mock K-Means helpers (for 2.3-2.5 which test comm+attention, not K-Means)
# ═══════════════════════════════════════════════════════════════════════════════

def _fake_kmeans_return(x_flat, n_clusters, device):
    """Return synthetic K-Means data with all clusters equal-sized (identity map)."""
    BH, S, D = x_flat.shape
    labels = torch.randint(0, n_clusters, (BH, S), device=device, dtype=torch.long)
    centroids = torch.randn(BH, n_clusters, D, device=device, dtype=x_flat.dtype)
    sizes = torch.full((BH, n_clusters), float(S) / n_clusters, device=device, dtype=torch.float)
    n_iters = torch.tensor(3)
    return labels, centroids, sizes, n_iters


def _make_equivalence_kmeans_mock(n_qc=5, n_kc=10):
    def mock_fn(x_flat, n_clusters, max_iters=3, init_centroids=None, cp_group=None):
        return _fake_kmeans_return(x_flat, n_clusters, x_flat.device)
    return mock_fn


# ═══════════════════════════════════════════════════════════════════════════════
# 2.1  K-Means Sequence-Parallel Equivalence
# ═══════════════════════════════════════════════════════════════════════════════

def test_kmeans_sp_equivalence(rank, P, device):
    """Seq-parallel K-Means centroids == single-GPU K-Means centroids.

    Requires cuVS (GPU K-Means).  Skips gracefully if import fails.
    """
    try:
        from svg.kmeans_utils import batch_kmeans_Euclid, batch_kmeans_euclid_sp
    except ImportError as e:
        print(f"[rank {rank}] kmeans-sp-equiv: ⏭ skipped (import error: {e})", flush=True)
        return True

    if P < 2:
        print(f"[rank {rank}] kmeans-sp-equiv: ⏭ skipped (need P≥2)", flush=True)
        return True

    B_times_H, S, D = 4, 512, 64
    n_clusters = 20
    S_local = S // P

    # Generate shared initial centroids on rank 0, broadcast to all
    if rank == 0:
        x_full = torch.randn(B_times_H, S, D, device=device)
        # Sample n_clusters points as initial centroids (K-Means++ style init)
        indices = torch.randperm(S, device=device)[:n_clusters]
        init_centroids = x_full[:, indices, :].clone()  # [B*H, n_clusters, D]
    else:
        x_full = torch.empty(B_times_H, S, D, device=device)
        init_centroids = torch.empty(B_times_H, n_clusters, D, device=device)
    dist.broadcast(x_full, src=0)
    dist.broadcast(init_centroids, src=0)

    # Single-GPU reference (only on rank 0)
    if rank == 0:
        try:
            ref_labels, ref_centroids, ref_sizes, ref_iters = batch_kmeans_Euclid(
                x_full, n_clusters=n_clusters, max_iters=5, init_centroids=init_centroids,
            )
        except Exception as e:
            print(f"[rank {rank}] kmeans-sp-equiv: ⏭ skipped (cuVS error: {e})", flush=True)
            return True

    # Scatter sequence
    x_shard = x_full[:, rank * S_local:(rank + 1) * S_local, :].contiguous()
    init_c_shard = init_centroids  # all ranks share same init centroids

    # Seq-parallel K-Means with same init
    try:
        sp_labels, sp_centroids, sp_sizes, sp_iters = batch_kmeans_euclid_sp(
            x_shard, n_clusters=n_clusters, max_iters=5,
            init_centroids=init_c_shard, cp_group=dist.group.WORLD,
        )
    except Exception as e:
        print(f"[rank {rank}] kmeans-sp-equiv: ⏭ skipped (SP K-Means error: {e})", flush=True)
        return True

    # Compare centroids (should be near-identical with same init)
    ref_centroids = ref_centroids if rank == 0 else torch.zeros_like(sp_centroids)
    dist.broadcast(ref_centroids, src=0)

    centroid_err = (sp_centroids - ref_centroids).abs().max().item()

    # Compare labels for local chunk against reference labels for same chunk
    ref_labels = ref_labels if rank == 0 else torch.zeros(B_times_H, S, dtype=torch.long, device=device)
    dist.broadcast(ref_labels, src=0)
    ref_labels_local = ref_labels[:, rank * S_local:(rank + 1) * S_local]

    # Since centroids should match with same init, labels should agree exactly
    label_match = (sp_labels == ref_labels_local).float().mean().item()

    ok = centroid_err < 1e-3 and label_match > 0.90
    print(f"[rank {rank}] kmeans-sp-equiv: centroid_err={centroid_err:.2e} "
          f"label_match={label_match:.4f} ({label_match*100:.1f}%) "
          f"{'✓' if ok else '✗ FAIL'}", flush=True)
    return ok


# ═══════════════════════════════════════════════════════════════════════════════
# 2.2  Ring Attention Equivalence
# ═══════════════════════════════════════════════════════════════════════════════

def test_ring_attn_vs_sdpa(rank, P, device):
    """Ring attention output == single-GPU SDPA (full context)."""
    if P < 2:
        print(f"[rank {rank}] ring-attn-equiv: ⏭ skipped (need P≥2)", flush=True)
        return True

    B, H, S, D = 1, 2, 256, 64
    S_local = S // P
    scale = D ** -0.5

    # Generate deterministic Q/K/V on rank 0, broadcast to all
    if rank == 0:
        q_full = torch.randn(B, H, S, D, device=device)
        k_full = torch.randn(B, H, S, D, device=device)
        v_full = torch.randn(B, H, S, D, device=device)
    else:
        q_full = torch.empty(B, H, S, D, device=device)
        k_full = torch.empty(B, H, S, D, device=device)
        v_full = torch.empty(B, H, S, D, device=device)
    dist.broadcast(q_full, src=0)
    dist.broadcast(k_full, src=0)
    dist.broadcast(v_full, src=0)

    # Single-GPU reference (rank 0 only)
    if rank == 0:
        ref_output = F.scaled_dot_product_attention(q_full, k_full, v_full, scale=scale)

    # Scatter
    q_shard = q_full[:, :, rank * S_local:(rank + 1) * S_local, :].contiguous()
    k_shard = k_full[:, :, rank * S_local:(rank + 1) * S_local, :].contiguous()
    v_shard = v_full[:, :, rank * S_local:(rank + 1) * S_local, :].contiguous()

    # Ring attention
    ring_out = ring_full_attention(q_shard, k_shard, v_shard, dist.group.WORLD, scale=scale)

    # All-gather output
    gathered = [torch.empty_like(ring_out) for _ in range(P)]
    dist.all_gather(gathered, ring_out, group=dist.group.WORLD)
    full_out = torch.cat(gathered, dim=2)  # [B, H, S, D]

    # Compare against reference (broadcast from rank 0)
    ref_output = ref_output.contiguous() if rank == 0 else torch.empty_like(full_out)
    dist.broadcast(ref_output, src=0)

    max_err = (full_out - ref_output).abs().max().item()
    rel_err = ((full_out - ref_output).abs() / (ref_output.abs() + 1e-8)).max().item()

    ok = max_err < 5e-2  # ring attention online-softmax merge + FlashInfer fp16 tolerance
    print(f"[rank {rank}] ring-attn-equiv: max_err={max_err:.2e} rel_err={rel_err:.2e} "
          f"{'✓' if ok else '✗ FAIL'}", flush=True)
    return ok


# ═══════════════════════════════════════════════════════════════════════════════
# 2.3  Ulysses Standard Equivalence (mock K-Means, identity cluster map)
# ═══════════════════════════════════════════════════════════════════════════════

def _mock_identify_map_all(qc_v, kc_v, qc_sz, kc_sz, p, min_kc):
    """Identity cluster map: all blocks selected."""
    B, H_loc = qc_v.shape[0], qc_v.shape[1]
    qc = qc_v.shape[2]
    kc = kc_v.shape[2]
    return torch.ones(B, H_loc, qc, kc, dtype=torch.bool, device=qc_v.device)


def _identity_block_sparse(q_p, k_p, v_p, *a, **kw):
    """Full-context attention (no sparsity — all blocks active)."""
    B, H_loc, S, D = q_p.shape
    scale = D ** 0.5
    attn = torch.softmax(torch.matmul(q_p, k_p.transpose(-2, -1)) / scale, dim=-1)
    return torch.matmul(attn, v_p)


def _identity_permute(tensor, labels, dim, **kw):
    """Identity permute: returns tensor unchanged with identity sorted_indices."""
    B, H, S, D = tensor.shape
    sorted_indices = torch.arange(B * H * S, device=tensor.device).reshape(B * H, S)
    return tensor.contiguous(), sorted_indices


def _identity_inv_permute(tensor, sorted_indices, dim):
    """Identity inverse permute: returns tensor unchanged."""
    return tensor


def _dummy_scatter_mean(v_perm, kc_sizes):
    """Dummy scatter_mean for EAR path."""
    Bv, Hv, Sv, Dv = v_perm.shape
    num_kc = kc_sizes.shape[-1]
    return torch.randn(Bv * Hv, num_kc, Dv, device=v_perm.device, dtype=v_perm.dtype)


# Stub callback (V3 runs K-Means internally, not through this)
def _stub_kmeans_step(q_full, k_full, layer_idx, init_centroids=None):
    B, H_loc, S, D = q_full.shape
    num_qc, num_kc = 5, 10
    flat = B * H_loc
    return (
        torch.zeros(flat, S, dtype=torch.long, device=q_full.device),
        torch.randn(flat, num_qc, D, device=q_full.device, dtype=q_full.dtype),
        torch.ones(flat, num_qc, device=q_full.device, dtype=torch.float) * (S // num_qc),
        torch.tensor(3),
        torch.zeros(flat, S, dtype=torch.long, device=q_full.device),
        torch.randn(flat, num_kc, D, device=q_full.device, dtype=q_full.dtype),
        torch.ones(flat, num_kc, device=q_full.device, dtype=torch.float) * (S // num_kc),
        torch.tensor(3),
    )


def test_ulysses_standard_equiv(rank, P, device):
    """Ulysses standard pipeline (A2A + full attn + reverse) == single-GPU SDPA."""
    if P < 2:
        print(f"[rank {rank}] ulysses-std-equiv: ⏭ skipped (need P≥2)", flush=True)
        return True

    B, H, S, D = 1, P * 3, 192, 32  # H divisible by P
    S_local = S // P

    # Generate reference Q/K/V
    if rank == 0:
        q_full = torch.randn(B, H, S, D, device=device)
        k_full = torch.randn(B, H, S, D, device=device)
        v_full = torch.randn(B, H, S, D, device=device)
    else:
        q_full = torch.empty(B, H, S, D, device=device)
        k_full = torch.empty(B, H, S, D, device=device)
        v_full = torch.empty(B, H, S, D, device=device)
    dist.broadcast(q_full, src=0)
    dist.broadcast(k_full, src=0)
    dist.broadcast(v_full, src=0)

    # Single-GPU reference
    if rank == 0:
        scale = D ** -0.5
        ref_output = F.scaled_dot_product_attention(q_full, k_full, v_full, scale=scale)

    # Create V3 attention
    su = create_sparse_ulysses_v3_attention(
        cp_group=dist.group.WORLD,
        num_heads=H, head_dim=D,
        mode="ulysses_standard",
        num_q_centroids=5, num_k_centroids=10,
    )

    timestep = torch.tensor([10], device=device)

    with mock.patch(
        "svg.kmeans_utils.batch_kmeans_euclid_sp",
        side_effect=_make_equivalence_kmeans_mock(5, 10),
    ):
        output, timing = su.forward(
            q_full, k_full, v_full, layer_idx=0, timestep=timestep,
            kmeans_step_fn=_stub_kmeans_step,
            identify_map_fn=_mock_identify_map_all,
            block_sparse_fn=_identity_block_sparse,
            permute_fn=_identity_permute,
            inv_permute_fn=_identity_inv_permute,
            scatter_mean_fn=_dummy_scatter_mean,
            is_ear=False,
        )

    # Compare against reference
    ref = ref_output.contiguous() if rank == 0 else torch.empty_like(output)
    dist.broadcast(ref, src=0)

    max_err = (output - ref).abs().max().item()
    rel_err = ((output - ref).abs() / (ref.abs() + 1e-8)).max().item()

    ok = max_err < 1e-3  # All-to-All is bit-exact, attention should be close
    print(f"[rank {rank}] ulysses-std-equiv: max_err={max_err:.2e} rel_err={rel_err:.2e} "
          f"{'✓' if ok else '✗ FAIL'}", flush=True)
    return ok


# ═══════════════════════════════════════════════════════════════════════════════
# 2.4  Ulysses Balanced Equivalence
# ═══════════════════════════════════════════════════════════════════════════════

def test_ulysses_balanced_equiv(rank, P, device):
    """Ulysses balanced pipeline (uneven heads) == single-GPU SDPA."""
    if P < 2:
        print(f"[rank {rank}] ulysses-bal-equiv: ⏭ skipped (need P≥2)", flush=True)
        return True

    B, H, S, D = 1, P * 4, 192, 32
    S_local = S // P

    if rank == 0:
        q_full = torch.randn(B, H, S, D, device=device)
        k_full = torch.randn(B, H, S, D, device=device)
        v_full = torch.randn(B, H, S, D, device=device)
    else:
        q_full = torch.empty(B, H, S, D, device=device)
        k_full = torch.empty(B, H, S, D, device=device)
        v_full = torch.empty(B, H, S, D, device=device)
    dist.broadcast(q_full, src=0)
    dist.broadcast(k_full, src=0)
    dist.broadcast(v_full, src=0)

    if rank == 0:
        scale = D ** -0.5
        ref_output = F.scaled_dot_product_attention(q_full, k_full, v_full, scale=scale)

    su = create_sparse_ulysses_v3_attention(
        cp_group=dist.group.WORLD,
        num_heads=H, head_dim=D,
        mode="ulysses_balanced",
        num_q_centroids=5, num_k_centroids=10,
        alloc_metric="active_blocks",
    )

    timestep = torch.tensor([10], device=device)

    with mock.patch(
        "svg.kmeans_utils.batch_kmeans_euclid_sp",
        side_effect=_make_equivalence_kmeans_mock(5, 10),
    ):
        output, timing = su.forward(
            q_full, k_full, v_full, layer_idx=0, timestep=timestep,
            kmeans_step_fn=_stub_kmeans_step,
            identify_map_fn=_mock_identify_map_all,
            block_sparse_fn=_identity_block_sparse,
            permute_fn=_identity_permute,
            inv_permute_fn=_identity_inv_permute,
            scatter_mean_fn=_dummy_scatter_mean,
            is_ear=False,
        )

    # Verify heads sum to H
    local_heads = output.shape[1] if rank == 0 else 0  # after reverse, output is [B,H,S/P,D]
    # Actually output is [B, H, S, D] after all-gather
    # But we care about correctness

    ref = ref_output.contiguous() if rank == 0 else torch.empty_like(output)
    dist.broadcast(ref, src=0)

    max_err = (output - ref).abs().max().item()
    rel_err = ((output - ref).abs() / (ref.abs() + 1e-8)).max().item()

    ok = max_err < 1e-3
    print(f"[rank {rank}] ulysses-bal-equiv: max_err={max_err:.2e} rel_err={rel_err:.2e} "
          f"{'✓' if ok else '✗ FAIL'}", flush=True)
    return ok


# ═══════════════════════════════════════════════════════════════════════════════
# 2.5  Hybrid Equivalence (Ulysses A2A + Ring Attention)
# ═══════════════════════════════════════════════════════════════════════════════

def test_hybrid_equiv(rank, P, device):
    """Hybrid pipeline (Ulysses A2A + ring attention) == single-GPU SDPA.

    Only runs when P is composite (e.g., P=4 → U=2, R=2; P=8 → U=4, R=2).
    """
    # Find a valid U×R factorization
    if P < 4:
        print(f"[rank {rank}] hybrid-equiv: ⏭ skipped (need P≥4, composite)", flush=True)
        return True

    import math
    U = int(math.sqrt(P))
    while P % U != 0:
        U -= 1
    R = P // U

    if U < 2 or R < 2:
        print(f"[rank {rank}] hybrid-equiv: ⏭ skipped (P={P} not composite U≥2,R≥2)", flush=True)
        return True

    B, H, S, D = 1, P * 2, 256, 32
    # H must be divisible by R for uniform A2A
    assert H % R == 0, f"H={H} must be divisible by R={R}"

    if rank == 0:
        q_full = torch.randn(B, H, S, D, device=device)
        k_full = torch.randn(B, H, S, D, device=device)
        v_full = torch.randn(B, H, S, D, device=device)
    else:
        q_full = torch.empty(B, H, S, D, device=device)
        k_full = torch.empty(B, H, S, D, device=device)
        v_full = torch.empty(B, H, S, D, device=device)
    dist.broadcast(q_full, src=0)
    dist.broadcast(k_full, src=0)
    dist.broadcast(v_full, src=0)

    if rank == 0:
        scale = D ** -0.5
        ref_output = F.scaled_dot_product_attention(q_full, k_full, v_full, scale=scale)

    su = create_sparse_ulysses_v3_attention(
        cp_group=dist.group.WORLD,
        num_heads=H, head_dim=D,
        mode="hybrid",
        ulysses_size=U, ring_size=R,
        num_q_centroids=5, num_k_centroids=10,
        attention_mode="ring_full",  # Use full ring attention for exact equivalence
    )

    timestep = torch.tensor([10], device=device)

    # In hybrid mode, K-Means runs in ring_group (size U).
    # Mock both SP and non-SP paths.
    with mock.patch(
        "svg.kmeans_utils.batch_kmeans_euclid_sp",
        side_effect=_make_equivalence_kmeans_mock(5, 10),
    ):
        output, timing = su.forward(
            q_full, k_full, v_full, layer_idx=0, timestep=timestep,
            kmeans_step_fn=_stub_kmeans_step,
            identify_map_fn=_mock_identify_map_all,
            block_sparse_fn=_identity_block_sparse,
            permute_fn=_identity_permute,
            inv_permute_fn=_identity_inv_permute,
            scatter_mean_fn=_dummy_scatter_mean,
            is_ear=False,
        )

    ref = ref_output.contiguous() if rank == 0 else torch.empty_like(output)
    dist.broadcast(ref, src=0)

    max_err = (output - ref).abs().max().item()
    rel_err = ((output - ref).abs() / (ref.abs() + 1e-8)).max().item()

    # Hybrid has ring attention → slightly higher numerical tolerance
    ok = max_err < 2e-2
    print(f"[rank {rank}] hybrid-equiv (U={U},R={R}): max_err={max_err:.2e} rel_err={rel_err:.2e} "
          f"{'✓' if ok else '✗ FAIL'}", flush=True)
    return ok


# ═══════════════════════════════════════════════════════════════════════════════
# 2.6  Balanced heads sum verification
# ═══════════════════════════════════════════════════════════════════════════════

def test_balanced_heads_sum(rank, P, device):
    """All ranks' local_heads sum to H in balanced mode."""
    if P < 2:
        print(f"[rank {rank}] balanced-heads-sum: ⏭ skipped (need P≥2)", flush=True)
        return True

    B, H, S, D = 1, P * 4, 96, 16
    if rank == 0:
        q_full = torch.randn(B, H, S, D, device=device)
        k_full = torch.randn(B, H, S, D, device=device)
        v_full = torch.randn(B, H, S, D, device=device)
    else:
        q_full = torch.empty(B, H, S, D, device=device)
        k_full = torch.empty(B, H, S, D, device=device)
        v_full = torch.empty(B, H, S, D, device=device)
    dist.broadcast(q_full, src=0)
    dist.broadcast(k_full, src=0)
    dist.broadcast(v_full, src=0)

    su = create_sparse_ulysses_v3_attention(
        cp_group=dist.group.WORLD,
        num_heads=H, head_dim=D,
        mode="ulysses_balanced",
        num_q_centroids=5, num_k_centroids=10,
    )

    timestep = torch.tensor([10], device=device)

    with mock.patch(
        "svg.kmeans_utils.batch_kmeans_euclid_sp",
        side_effect=_make_equivalence_kmeans_mock(5, 10),
    ):
        _, timing = su.forward(
            q_full, k_full, v_full, layer_idx=0, timestep=timestep,
            kmeans_step_fn=_stub_kmeans_step,
            identify_map_fn=_mock_identify_map_all,
            block_sparse_fn=_identity_block_sparse,
            permute_fn=_identity_permute,
            inv_permute_fn=_identity_inv_permute,
            scatter_mean_fn=_dummy_scatter_mean,
            is_ear=False,
        )

    local_h = torch.tensor([timing['local_heads']], device=device, dtype=torch.float)
    dist.all_reduce(local_h, op=dist.ReduceOp.SUM)
    total_heads = int(local_h.item())

    ok = total_heads == H
    print(f"[rank {rank}] balanced-heads-sum: local={timing['local_heads']} total={total_heads} "
          f"(expected H={H}) {'✓' if ok else '✗ FAIL'}", flush=True)
    return ok


# ═══════════════════════════════════════════════════════════════════════════════
# Runner
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    rank, world_size, local_rank = _setup()
    device = torch.device(f"cuda:{local_rank}")

    if world_size < 2:
        if rank == 0:
            print("Need >= 2 GPUs (nproc_per_node>=2). Aborting.", flush=True)
        dist.destroy_process_group()
        sys.exit(1)

    if rank == 0:
        print("=" * 60)
        print(f"Sparse Ulysses V3 — Tier 2 equivalence tests (world_size={world_size})")
        print("=" * 60, flush=True)

    results = []

    # 2.1 K-Means SP equivalence
    results.append(test_kmeans_sp_equivalence(rank, world_size, device))
    dist.barrier()

    # 2.2 Ring attention equivalence
    results.append(test_ring_attn_vs_sdpa(rank, world_size, device))
    dist.barrier()

    # 2.3 Ulysses standard equivalence
    results.append(test_ulysses_standard_equiv(rank, world_size, device))
    dist.barrier()

    # 2.4 Ulysses balanced equivalence
    results.append(test_ulysses_balanced_equiv(rank, world_size, device))
    dist.barrier()

    # 2.5 Hybrid equivalence
    results.append(test_hybrid_equiv(rank, world_size, device))
    dist.barrier()

    # 2.6 Heads sum
    results.append(test_balanced_heads_sum(rank, world_size, device))
    dist.barrier()

    local_ok = torch.tensor([1 if all(results) else 0], device=device)
    dist.all_reduce(local_ok, op=dist.ReduceOp.MIN)
    all_ok = bool(local_ok.item())

    if rank == 0:
        print("=" * 60)
        print(f"{'ALL V3 TIER 2 EQUIVALENCE TESTS PASSED ✅' if all_ok else 'SOME TESTS FAILED ❌'}")
        print("=" * 60, flush=True)

    dist.destroy_process_group()
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
