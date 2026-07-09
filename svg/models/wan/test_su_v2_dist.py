"""
Distributed (multi-GPU) correctness tests for Sparse Ulysses V2 comm primitives.

Validates, under REAL NCCL all-to-all, that:
  1. uniform seq→head → head→seq round-trips exactly.
  2. balanced head redistribute (uneven idx_list/num_list) round-trips exactly
     via the inverse balanced head→seq.
  3. per-head metadata (INT labels) redistributes with the same routing as QKV
     (this is the dtype-sensitive path flagged for verification).

Launch:
    torchrun --nproc_per_node=2 --master_port=29511 \\
        svg/models/wan/test_su_v2_dist.py

Requires >= 2 GPUs. Exits non-zero on any mismatch.
"""

import os
import sys

import torch
import torch.distributed as dist

# Allow running from repo root or from this directory.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sparse_ulysses_v2 import (
    _uniform_a2a_seq_to_head,
    _uniform_a2a_head_to_seq,
    _uniform_a2a_seq_to_head_fused,
    _balanced_head_redistribute,
    _balanced_head_redistribute_multi,
    _balanced_a2a_head_to_seq,
    _redistribute_head_meta,
)


def _setup():
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank)) % torch.cuda.device_count()
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    return rank, world_size, local_rank


def _make_global_qkv(B, H, S, D, device):
    """Deterministic global tensor, identical on all ranks (broadcast from 0)."""
    x = torch.arange(B * H * S * D, dtype=torch.float32, device=device).reshape(B, H, S, D)
    dist.broadcast(x, src=0)
    return x


def test_uniform_roundtrip(rank, P, device):
    """seq→head→seq must restore this rank's sequence shard exactly."""
    B, H, S, D = 1, P * 3, 64, 16   # H divisible by P
    S_local = S // P
    x_global = _make_global_qkv(B, H, S, D, device)      # [B,H,S,D] full
    x_shard = x_global[:, :, rank * S_local:(rank + 1) * S_local, :].contiguous()  # [B,H,S/P,D]

    head_par = _uniform_a2a_seq_to_head(x_shard, dist.group.WORLD)   # [B,H/P,S,D]
    # Verify: this rank should hold heads [rank*H/P .. ), FULL sequence.
    hpr = H // P
    expected_head_par = x_global[:, rank * hpr:(rank + 1) * hpr, :, :]
    err_hp = (head_par - expected_head_par).abs().max().item()

    back = _uniform_a2a_head_to_seq(head_par, dist.group.WORLD)      # [B,H,S/P,D]
    err_rt = (back - x_shard).abs().max().item()

    ok = err_hp < 1e-4 and err_rt < 1e-4
    print(f"[rank {rank}] uniform: head_par_err={err_hp:.2e} roundtrip_err={err_rt:.2e} "
          f"{'✓' if ok else '✗ FAIL'}", flush=True)
    return ok


def test_balanced_roundtrip(rank, P, device):
    """Uneven idx_list/num_list: balanced redistribute then inverse must restore."""
    B, H, S, D = 1, P * 3, 64, 16
    S_local = S // P
    x_global = _make_global_qkv(B, H, S, D, device)
    x_shard = x_global[:, :, rank * S_local:(rank + 1) * S_local, :].contiguous()

    # Start from uniform head-parallel.
    head_uniform = _uniform_a2a_seq_to_head(x_shard, dist.group.WORLD)  # [B,H/P,S,D]

    # Build an UNEVEN allocation (all ranks agree — deterministic).
    # Reverse head order, then front-load rank 0 with one extra head.
    idx_list = list(reversed(range(H)))
    base = H // P
    num_list = [base] * P
    if P >= 2 and base >= 1:
        num_list[0] += 1
        num_list[-1] -= 1
    assert sum(num_list) == H
    src_num_list = [H // P] * P

    # Redistribute whole heads uniform → balanced.
    bal = _balanced_head_redistribute(head_uniform, dist.group.WORLD,
                                      idx_list, num_list, src_num_list)  # [B,H_local,S,D]

    # Verify each local head matches the global head it should hold.
    my_start = sum(num_list[:rank])
    my_heads = idx_list[my_start:my_start + num_list[rank]]
    expected = x_global[:, my_heads, :, :]
    err_bal = (bal - expected).abs().max().item() if bal.numel() else 0.0

    # Inverse balanced head→seq → back to [B,H,S/P,D] with original head order.
    back = _balanced_a2a_head_to_seq(bal, dist.group.WORLD, idx_list, num_list, H)
    err_rt = (back - x_shard).abs().max().item()

    ok = err_bal < 1e-4 and err_rt < 1e-4
    print(f"[rank {rank}] balanced: num_list={num_list} bal_err={err_bal:.2e} "
          f"roundtrip_err={err_rt:.2e} {'✓' if ok else '✗ FAIL'}", flush=True)
    return ok


def test_int_meta_redistribute(rank, P, device):
    """INT per-head metadata (labels) must redistribute with the SAME routing.

    This is the dtype-sensitive path: labels are int, moved via all_to_all_single.
    """
    B, H, S = 1, P * 3, 40
    # Encode global head id into the label tensor so we can verify routing.
    # meta_global[b, h, s] = h * 1000 + s
    meta_global = torch.zeros(B, H, S, dtype=torch.float32, device=device)
    for h in range(H):
        meta_global[0, h, :] = h * 1000 + torch.arange(S, device=device)
    dist.broadcast(meta_global, src=0)

    hpr = H // P
    meta_uniform = meta_global[:, rank * hpr:(rank + 1) * hpr, :].contiguous()  # [B,H/P,S]

    idx_list = list(reversed(range(H)))
    base = H // P
    num_list = [base] * P
    if P >= 2 and base >= 1:
        num_list[0] += 1
        num_list[-1] -= 1
    src_num_list = [H // P] * P

    meta_bal = _redistribute_head_meta(meta_uniform, dist.group.WORLD,
                                       idx_list, num_list, src_num_list)  # [B,H_local,S]

    my_start = sum(num_list[:rank])
    my_heads = idx_list[my_start:my_start + num_list[rank]]
    expected = meta_global[:, my_heads, :]
    err = (meta_bal - expected).abs().max().item() if meta_bal.numel() else 0.0

    ok = err < 1e-4
    print(f"[rank {rank}] int-meta: heads={my_heads} err={err:.2e} "
          f"{'✓' if ok else '✗ FAIL'}", flush=True)
    return ok


def test_uniform_a2a_fused(rank, P, device):
    """Fused uniform A2A (1 call) must equal separate calls (3 calls)."""
    B, H, S, D = 1, P * 3, 64, 16
    S_local = S // P
    x_global = _make_global_qkv(B, H, S, D, device)
    q_shard = x_global[:, :, rank * S_local:(rank + 1) * S_local, :].contiguous()
    k_shard = torch.randn_like(q_shard)
    v_shard = torch.randn_like(q_shard)

    # Separate
    q_s = _uniform_a2a_seq_to_head(q_shard, dist.group.WORLD)
    k_s = _uniform_a2a_seq_to_head(k_shard, dist.group.WORLD)
    v_s = _uniform_a2a_seq_to_head(v_shard, dist.group.WORLD)

    # Fused
    q_f, k_f, v_f = _uniform_a2a_seq_to_head_fused(
        q_shard, k_shard, v_shard, dist.group.WORLD
    )

    err_q = (q_f - q_s).abs().max().item()
    err_k = (k_f - k_s).abs().max().item()
    err_v = (v_f - v_s).abs().max().item()
    shape_ok = q_f.shape == q_s.shape and k_f.shape == k_s.shape and v_f.shape == v_s.shape

    ok = shape_ok and err_q < 1e-4 and err_k < 1e-4 and err_v < 1e-4
    print(f"[rank {rank}] uniform-fused: shapes_ok={shape_ok} "
          f"err_q={err_q:.2e} err_k={err_k:.2e} err_v={err_v:.2e} "
          f"{'✓' if ok else '✗ FAIL'}", flush=True)
    return ok


def test_balanced_multi_roundtrip(rank, P, device):
    """Fused multi-tensor redistribute must equal separate calls."""
    B, H, S, D = 1, P * 3, 64, 16
    S_local = S // P
    x_global = _make_global_qkv(B, H, S, D, device)
    x_shard = x_global[:, :, rank * S_local:(rank + 1) * S_local, :].contiguous()

    # Start from uniform head-parallel.
    q_u = _uniform_a2a_seq_to_head(x_shard, dist.group.WORLD)

    idx_list = list(reversed(range(H)))
    base = H // P
    num_list = [base] * P
    if P >= 2 and base >= 1:
        num_list[0] += 1
        num_list[-1] -= 1
    src_num_list = [H // P] * P

    # Create test metadata tensors with different dtypes.
    B_val = q_u.shape[0]
    H_u = q_u.shape[1]
    labels = torch.randint(1, 10, (B_val, H_u, S), device=device, dtype=torch.long)
    dynmap = torch.rand(B_val, H_u, 4, 6, device=device) > 0.5  # bool tensor

    # Separate
    q_sep = _balanced_head_redistribute(q_u, dist.group.WORLD, idx_list, num_list, src_num_list)
    l_sep = _redistribute_head_meta(labels, dist.group.WORLD, idx_list, num_list, src_num_list)
    d_sep = _redistribute_head_meta(dynmap, dist.group.WORLD, idx_list, num_list, src_num_list)

    # Fused
    moved = _balanced_head_redistribute_multi(
        [q_u, labels, dynmap],
        dist.group.WORLD, idx_list, num_list, src_num_list,
    )
    q_f, l_f, d_f = moved

    ok_q = torch.allclose(q_f, q_sep)
    ok_l = torch.equal(l_f, l_sep)
    ok_d = torch.equal(d_f, d_sep)
    ok = ok_q and ok_l and ok_d
    print(f"[rank {rank}] balanced-multi: q={ok_q} labels={ok_l} dynmap={ok_d} "
          f"{'✓' if ok else '✗ FAIL'}", flush=True)
    return ok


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
        print(f"Sparse Ulysses V2 — distributed tests (world_size={world_size})")
        print("=" * 60, flush=True)

    results = []
    results.append(test_uniform_roundtrip(rank, world_size, device))
    dist.barrier()
    results.append(test_balanced_roundtrip(rank, world_size, device))
    dist.barrier()
    results.append(test_int_meta_redistribute(rank, world_size, device))
    dist.barrier()
    results.append(test_uniform_a2a_fused(rank, world_size, device))
    dist.barrier()
    results.append(test_balanced_multi_roundtrip(rank, world_size, device))
    dist.barrier()

    # Reduce pass/fail across ranks.
    local_ok = torch.tensor([1 if all(results) else 0], device=device)
    dist.all_reduce(local_ok, op=dist.ReduceOp.MIN)
    all_ok = bool(local_ok.item())

    if rank == 0:
        print("=" * 60)
        print(f"{'ALL V2 DISTRIBUTED TESTS PASSED ✅' if all_ok else 'SOME TESTS FAILED ❌'}")
        print("=" * 60, flush=True)

    dist.destroy_process_group()
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
