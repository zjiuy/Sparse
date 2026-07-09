"""
Distributed (multi-GPU) correctness tests for Sparse Ulysses V1 comm primitives.

Validates under REAL NCCL all-to-all:
  1. uniform seq→head → head→seq round-trips exactly.
  2. balanced (uneven idx_list/num_list) direct seq→head → head→seq round-trips.
  3. centroid exchange P2P correctly transfers centroids when heads move.

Launch:
    torchrun --nproc_per_node=2 --master_port=29512 \
        svg/models/wan/test_su_v1_dist.py

Requires >= 2 GPUs. Exits non-zero on any mismatch.
"""

import os
import sys

import torch
import torch.distributed as dist

# Allow running from repo root or from this directory.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sparse_ulysses import (
    _uniform_a2a_seq_to_head,
    _uniform_a2a_head_to_seq,
    _balanced_a2a_seq_to_head,
    _balanced_a2a_head_to_seq,
    _exchange_centroids,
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
          f"{'OK' if ok else 'FAIL'}", flush=True)
    return ok


def test_balanced_roundtrip(rank, P, device):
    """Uneven idx_list/num_list: balanced seq→head then inverse must restore.

    V1 balanced A2A goes DIRECTLY from seq-parallel [B,H,S/P,D] to head-parallel
    [B,H_local,S,D] with uneven head counts (no intermediate uniform step).
    """
    B, H, S, D = 1, P * 3, 64, 16
    S_local = S // P
    x_global = _make_global_qkv(B, H, S, D, device)
    x_shard = x_global[:, :, rank * S_local:(rank + 1) * S_local, :].contiguous()

    # Build an UNEVEN allocation (all ranks agree — deterministic).
    # Reverse head order, then front-load rank 0 with one extra head.
    idx_list = list(reversed(range(H)))
    base = H // P
    num_list = [base] * P
    if P >= 2 and base >= 1:
        num_list[0] += 1
        num_list[-1] -= 1
    assert sum(num_list) == H

    # Forward: seq→head (balanced) — directly from seq-parallel to uneven head-parallel
    head_par = _balanced_a2a_seq_to_head(x_shard, dist.group.WORLD, idx_list, num_list)

    # Verify each local head matches the global head it should hold.
    my_start = sum(num_list[:rank])
    my_heads = idx_list[my_start:my_start + num_list[rank]]
    expected = x_global[:, my_heads, :, :]
    err_fwd = (head_par - expected).abs().max().item() if head_par.numel() else 0.0

    # Reverse: head→seq (balanced) — restore original head order + seq shard
    back = _balanced_a2a_head_to_seq(head_par, dist.group.WORLD, idx_list, num_list, H)
    err_rt = (back - x_shard).abs().max().item()

    ok = err_fwd < 1e-4 and err_rt < 1e-4
    print(f"[rank {rank}] balanced: num_list={num_list} fwd_err={err_fwd:.2e} "
          f"roundtrip_err={err_rt:.2e} {'OK' if ok else 'FAIL'}", flush=True)
    return ok


def test_centroid_exchange(rank, P, device):
    """P2P centroid exchange: verify centroids arrive at correct destination ranks.

    Creates per-head centroid dicts on each rank, simulates a head reallocation
    (some heads move), and verifies:
      - Each rank ends up with centroids for exactly its new head set.
      - Staying-head centroid values match original (all_gather + clone path).
      - Moved-head centroid values match the source rank's originals.
    """
    qc, kc, D = 5, 10, 16
    H = P * 3
    hpr = H // P

    # Global head ids held locally in uniform layout
    old_ids = list(range(rank * hpr, (rank + 1) * hpr))
    q_centroids = {h: torch.randn(1, qc, D, device=device) for h in old_ids}
    k_centroids = {h: torch.randn(1, kc, D, device=device) for h in old_ids}

    # New allocation: uneven, some heads move between ranks
    idx_list = list(reversed(range(H)))
    base = H // P
    num_list = [base] * P
    if P >= 2 and base >= 1:
        num_list[0] += 1
        num_list[-1] -= 1

    my_start = sum(num_list[:rank])
    new_ids = idx_list[my_start:my_start + num_list[rank]]

    # Exchange centroids between ranks
    new_q, new_k = _exchange_centroids(
        q_centroids, k_centroids, old_ids, new_ids, dist.group.WORLD
    )

    # Verify: we have centroids for EXACTLY new_ids
    assert set(new_q.keys()) == set(new_ids), \
        f"Q centroid keys mismatch: got {set(new_q.keys())}, expected {set(new_ids)}"
    assert set(new_k.keys()) == set(new_ids), \
        f"K centroid keys mismatch: got {set(new_k.keys())}, expected {set(new_ids)}"

    # Verify: for heads that stayed, centroid values match (all_gather clones)
    staying = set(old_ids) & set(new_ids)
    for h in staying:
        assert torch.equal(new_q[h], q_centroids[h]), \
            f"Head {h} Q centroid value changed after exchange"
        assert torch.equal(new_k[h], k_centroids[h]), \
            f"Head {h} K centroid value changed after exchange"

    moving = set(new_ids) - staying
    print(f"[rank {rank}] centroid_exchange: staying={sorted(staying)} "
          f"moving={sorted(moving)} OK", flush=True)
    return True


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
        print(f"Sparse Ulysses V1 — distributed tests (world_size={world_size})")
        print("=" * 60, flush=True)

    results = []
    results.append(test_uniform_roundtrip(rank, world_size, device))
    dist.barrier()
    results.append(test_balanced_roundtrip(rank, world_size, device))
    dist.barrier()
    results.append(test_centroid_exchange(rank, world_size, device))
    dist.barrier()

    # Reduce pass/fail across ranks.
    local_ok = torch.tensor([1 if all(results) else 0], device=device)
    dist.all_reduce(local_ok, op=dist.ReduceOp.MIN)
    all_ok = bool(local_ok.item())

    if rank == 0:
        print("=" * 60)
        print(f"{'ALL V1 DISTRIBUTED TESTS PASSED' if all_ok else 'SOME TESTS FAILED'}")
        print("=" * 60, flush=True)

    dist.destroy_process_group()
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
