"""
Distributed (multi-GPU) correctness tests for Sparse Ulysses V3 comm primitives.

Validates under REAL NCCL all-to-all that:
  1. Uniform seq→head → head→seq round-trips exactly.
  2. Balanced head redistribute (uneven idx_list/num_list) round-trips exactly
     via the inverse balanced head→seq.
  3. Labels (INT metadata) redistribute with the SAME routing as QKV.
  4. All-gather stats produce correct global [H] vectors.
  5. Ring P2P K/V exchange delivers correct data to correct neighbour.
  6. Ring full rotation lets every rank see every other rank's K/V.

Also validates the V3-exclusive primitives:
  - _balanced_a2a_seq_to_head / _balanced_a2a_head_to_seq (seq↔head with
    uneven head counts, used in K-Means-before-A2A design).
  - _balanced_head_redistribute (whole-head transfer, same seq length).

Launch:
    torchrun --nproc_per_node=2 --master_port=29511 \\
        svg/models/wan/test_su_v3_dist.py

    torchrun --nproc_per_node=4 --master_port=29511 \\
        svg/models/wan/test_su_v3_dist.py

    torchrun --nproc_per_node=8 --master_port=29511 \\
        svg/models/wan/test_su_v3_dist.py

Requires ≥ 2 GPUs. Exits non-zero on any mismatch.
"""

import os
import sys

import torch
import torch.distributed as dist

# Allow running from repo root or from this directory.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sparse_ulysses_v3 import (
    _uniform_a2a_seq_to_head,
    _uniform_a2a_head_to_seq,
    _balanced_a2a_seq_to_head,
    _balanced_a2a_head_to_seq,
    _balanced_head_redistribute,
    _ring_neighbors,
    _ring_p2p_exchange,
    _compute_per_head_burden,
    _all_gather_stats,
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


def _make_global_tensor(shape, device):
    """Deterministic global tensor, identical on all ranks (broadcast from 0)."""
    x = torch.arange(int(torch.prod(torch.tensor(shape))), dtype=torch.float32, device=device)
    x = x.reshape(shape)
    dist.broadcast(x, src=0)
    return x


# ═══════════════════════════════════════════════════════════════════════════════
# 1.1  Uniform A2A Correctness
# ═══════════════════════════════════════════════════════════════════════════════

def test_uniform_roundtrip(rank, P, device):
    """seq→head→seq must restore this rank's sequence shard exactly."""
    B, H, S, D = 1, P * 3, 64, 16  # H divisible by P
    S_local = S // P
    x_global = _make_global_tensor((B, H, S, D), device)
    x_shard = x_global[:, :, rank * S_local:(rank + 1) * S_local, :].contiguous()

    head_par = _uniform_a2a_seq_to_head(x_shard, dist.group.WORLD)  # [B, H/P, S, D]

    # Verify: this rank should hold heads [rank*H/P .. (rank+1)*H/P), FULL sequence
    hpr = H // P
    expected_head_par = x_global[:, rank * hpr:(rank + 1) * hpr, :, :]
    err_hp = (head_par - expected_head_par).abs().max().item()

    back = _uniform_a2a_head_to_seq(head_par, dist.group.WORLD)  # [B, H, S/P, D]
    err_rt = (back - x_shard).abs().max().item()

    ok = err_hp < 1e-4 and err_rt < 1e-4
    print(f"[rank {rank}] uniform: head_par_err={err_hp:.2e} roundtrip_err={err_rt:.2e} "
          f"{'✓' if ok else '✗ FAIL'}", flush=True)
    return ok


def test_uniform_labels_through_a2a(rank, P, device):
    """INT labels [B, H, S/P] redistributed through uniform A2A match expected head slice."""
    B, H, S = 1, P * 3, 48
    S_local = S // P

    # Create global labels: label[0, h, s] = h * 1000 + s
    labels_global = torch.zeros(B, H, S, dtype=torch.float32, device=device)
    for h in range(H):
        labels_global[0, h, :] = h * 1000 + torch.arange(S, device=device, dtype=torch.float32)
    dist.broadcast(labels_global, src=0)

    # Each rank holds ALL H heads, S/P tokens (sequence-parallel input)
    labels_local = labels_global[:, :, rank * S_local:(rank + 1) * S_local].contiguous()  # [B, H, S/P]

    # Route through A2A: unsqueeze(-1) → A2A seq→head → squeeze(-1)
    labels_in = labels_local.unsqueeze(-1)                  # [B, H, S/P, 1]
    labels_out = _uniform_a2a_seq_to_head(labels_in, dist.group.WORLD)  # [B, H/P, S, 1]
    labels_out = labels_out.squeeze(-1)                     # [B, H/P, S]

    # After A2A: this rank should have H/P heads BUT FULL sequence S
    # Because uniform A2A is seq→head: it gathers full sequence for each local chunk of heads
    hpr = H // P
    expected = labels_global[:, rank * hpr:(rank + 1) * hpr, :]  # [B, H/P, S]
    err = (labels_out - expected).abs().max().item()
    ok = err < 1e-4
    print(f"[rank {rank}] uniform-labels: err={err:.2e} {'✓' if ok else '✗ FAIL'}", flush=True)
    return ok


# ═══════════════════════════════════════════════════════════════════════════════
# 1.2  Balanced A2A Correctness (seq↔head)
# ═══════════════════════════════════════════════════════════════════════════════

def test_balanced_seq_to_head_roundtrip(rank, P, device):
    """Balanced A2A: seq→head then head→seq restores original sequence shard."""
    B, H, S, D = 1, P * 3, 64, 16
    S_local = S // P
    x_global = _make_global_tensor((B, H, S, D), device)
    x_shard = x_global[:, :, rank * S_local:(rank + 1) * S_local, :].contiguous()

    # Create an UNEVEN allocation
    idx_list = list(reversed(range(H)))
    base = H // P
    num_list = [base] * P
    if P >= 2 and base >= 1:
        num_list[0] += 1
        num_list[-1] -= 1
    assert sum(num_list) == H

    # Forward: seq→head (uneven heads)
    bal = _balanced_a2a_seq_to_head(x_shard, dist.group.WORLD, idx_list, num_list)
    H_local = num_list[rank]
    assert bal.shape[1] == H_local, \
        f"Expected H_local={H_local}, got {bal.shape[1]}"

    # Verify head content
    my_start = sum(num_list[:rank])
    my_heads = idx_list[my_start:my_start + H_local]
    expected = x_global[:, my_heads, :, :]
    err_bal = (bal - expected).abs().max().item() if bal.numel() else 0.0

    # Reverse: head→seq
    back = _balanced_a2a_head_to_seq(bal, dist.group.WORLD, idx_list, num_list, H)
    err_rt = (back - x_shard).abs().max().item()

    ok = err_bal < 1e-4 and err_rt < 1e-4
    print(f"[rank {rank}] balanced-a2a: H_local={H_local} bal_err={err_bal:.2e} "
          f"roundtrip_err={err_rt:.2e} {'✓' if ok else '✗ FAIL'}", flush=True)
    return ok


def test_balanced_labels_through_a2a(rank, P, device):
    """Labels through balanced A2A: must land on correct heads after redistribution."""
    B, H, S = 1, P * 3, 48
    S_local = S // P

    # Global labels with head encoding: label[0, h, s] = h * 1000 + s
    labels_global = torch.zeros(B, H, S, dtype=torch.float32, device=device)
    for h in range(H):
        labels_global[0, h, :] = h * 1000 + torch.arange(S, device=device, dtype=torch.float32)
    dist.broadcast(labels_global, src=0)

    # Local: all heads, S/P tokens
    labels_local = labels_global[:, :, rank * S_local:(rank + 1) * S_local].contiguous()  # [B, H, S/P]

    idx_list = list(reversed(range(H)))
    base = H // P
    num_list = [base] * P
    if P >= 2 and base >= 1:
        num_list[0] += 1
        num_list[-1] -= 1

    # Route labels through balanced A2A
    labels_out = _balanced_a2a_seq_to_head(
        labels_local.unsqueeze(-1), dist.group.WORLD, idx_list, num_list,
    ).squeeze(-1)  # [B, H_local, S]

    H_local = num_list[rank]
    my_start = sum(num_list[:rank])
    my_heads = idx_list[my_start:my_start + H_local]
    expected = labels_global[:, my_heads, :]
    err = (labels_out - expected).abs().max().item() if labels_out.numel() else 0.0

    ok = err < 1e-4
    print(f"[rank {rank}] balanced-labels: H_local={H_local} heads={my_heads} err={err:.2e} "
          f"{'✓' if ok else '✗ FAIL'}", flush=True)
    return ok


# ═══════════════════════════════════════════════════════════════════════════════
# 1.3  Balanced Head Redistribute (whole-head, same seq length)
# ═══════════════════════════════════════════════════════════════════════════════

def test_balanced_head_redistribute_roundtrip(rank, P, device):
    """Redistribute whole heads uniform→uneven, verify content, then restore."""
    B, H, S, D = 1, P * 3, 64, 16
    S_local = S // P
    x_global = _make_global_tensor((B, H, S, D), device)
    x_shard = x_global[:, :, rank * S_local:(rank + 1) * S_local, :].contiguous()

    # Start from uniform head-parallel
    head_uniform = _uniform_a2a_seq_to_head(x_shard, dist.group.WORLD)  # [B, H/P, S, D]

    # Build uneven allocation
    idx_list = list(reversed(range(H)))
    base = H // P
    num_list = [base] * P
    if P >= 2 and base >= 1:
        num_list[0] += 1
        num_list[-1] -= 1
    src_num_list = [H // P] * P

    # Redistribute
    bal = _balanced_head_redistribute(
        head_uniform, dist.group.WORLD, idx_list, num_list, src_num_list,
    )  # [B, H_local, S, D]

    # Verify each local head matches expected global head
    my_start = sum(num_list[:rank])
    my_heads = idx_list[my_start:my_start + num_list[rank]]
    expected = x_global[:, my_heads, :, :]
    err_bal = (bal - expected).abs().max().item() if bal.numel() else 0.0

    # Inverse: head→seq back to original
    back = _balanced_a2a_head_to_seq(bal, dist.group.WORLD, idx_list, num_list, H)
    err_rt = (back - x_shard).abs().max().item()

    ok = err_bal < 1e-4 and err_rt < 1e-4
    print(f"[rank {rank}] head-redist: H_local={num_list[rank]} bal_err={err_bal:.2e} "
          f"roundtrip_err={err_rt:.2e} {'✓' if ok else '✗ FAIL'}", flush=True)
    return ok


# ═══════════════════════════════════════════════════════════════════════════════
# 1.4  All-Gather Stats
# ═══════════════════════════════════════════════════════════════════════════════

def test_all_gather_stats_3way(rank, P, device):
    """Density, blocks, tile_burden all-gathered into full [H] correctly."""
    B, H, qc, kc = 1, P * 3, 5, 10
    hpr = H // P

    # Each rank creates synthetic per-head stats for its local heads
    local_density = torch.rand(hpr, device=device)
    local_blocks = torch.rand(hpr, device=device) * 100
    local_tile = torch.rand(hpr, device=device) * 200
    local_ids = torch.arange(rank * hpr, (rank + 1) * hpr, device=device)

    # Also need consistent global reference — fabricate from rank0
    global_ids = torch.arange(H, device=device)
    global_density_ref = torch.zeros(H, device=device)
    global_blocks_ref = torch.zeros(H, device=device)
    global_tile_ref = torch.zeros(H, device=device)

    # Each rank contributes its local stats to the global reference via all-gather
    # (Alternative: use the _all_gather_stats function under test)
    g_density = _all_gather_stats(local_density, local_ids, H, dist.group.WORLD)
    g_blocks = _all_gather_stats(local_blocks, local_ids, H, dist.group.WORLD)
    g_tile = _all_gather_stats(local_tile, local_ids, H, dist.group.WORLD)

    # Build expected by all-gathering raw data
    pad_ids = [torch.zeros(hpr, dtype=torch.long, device=device) for _ in range(P)]
    pad_density = [torch.zeros(hpr, device=device) for _ in range(P)]
    pad_blocks = [torch.zeros(hpr, device=device) for _ in range(P)]
    pad_tile = [torch.zeros(hpr, device=device) for _ in range(P)]

    dist.all_gather(pad_ids, local_ids.long())
    dist.all_gather(pad_density, local_density)
    dist.all_gather(pad_blocks, local_blocks)
    dist.all_gather(pad_tile, local_tile)

    all_ids = torch.cat(pad_ids)
    all_density = torch.cat(pad_density)
    all_blocks = torch.cat(pad_blocks)
    all_tile = torch.cat(pad_tile)

    exp_density = torch.zeros(H, device=device)
    exp_blocks = torch.zeros(H, device=device)
    exp_tile = torch.zeros(H, device=device)
    exp_density[all_ids] = all_density
    exp_blocks[all_ids] = all_blocks
    exp_tile[all_ids] = all_tile

    err_d = (g_density - exp_density).abs().max().item()
    err_b = (g_blocks - exp_blocks).abs().max().item()
    err_t = (g_tile - exp_tile).abs().max().item()

    ok = err_d < 1e-4 and err_b < 1e-4 and err_t < 1e-4
    print(f"[rank {rank}] stats-3way: err_d={err_d:.2e} err_b={err_b:.2e} err_t={err_t:.2e} "
          f"{'✓' if ok else '✗ FAIL'}", flush=True)
    return ok


# ═══════════════════════════════════════════════════════════════════════════════
# 1.5  Ring P2P Exchange
# ═══════════════════════════════════════════════════════════════════════════════

def test_ring_p2p_exchange(rank, P, device):
    """Each rank sends K/V to (rank+1) and receives from (rank-1), verify content."""
    if P < 2:
        print(f"[rank {rank}] ring-p2p: ⏭ skipped (need P≥2)", flush=True)
        return True

    B, H, S, D = 1, 2, 16, 32
    # Each rank creates K,V with values encoding its rank
    k = torch.full((B, H, S, D), float(rank), device=device)
    v = torch.full((B, H, S, D), float(rank + 100), device=device)

    send_to, recv_from = _ring_neighbors(dist.group.WORLD)
    recv_k, recv_v = _ring_p2p_exchange(
        k.contiguous(), v.contiguous(), send_to, recv_from, dist.group.WORLD,
    )

    # Expected: received from (rank-1) mod P
    expected_rank = (rank - 1) % P
    expected_k = float(expected_rank)
    expected_v = float(expected_rank + 100)

    err_k = (recv_k - expected_k).abs().max().item()
    err_v = (recv_v - expected_v).abs().max().item()

    ok = err_k < 1e-4 and err_v < 1e-4
    print(f"[rank {rank}] ring-p2p: send_to={send_to} recv_from={recv_from} "
          f"err_k={err_k:.2e} err_v={err_v:.2e} {'✓' if ok else '✗ FAIL'}", flush=True)
    return ok


def test_ring_full_rotation(rank, P, device):
    """Complete P-step ring rotation: every rank sees every other rank's data."""
    if P < 2:
        print(f"[rank {rank}] ring-rotation: ⏭ skipped (need P≥2)", flush=True)
        return True

    B, H, S, D = 1, 1, 8, 16
    # Each rank tags its initial K with its own rank ID
    k_start = torch.full((B, H, S, D), float(rank), device=device)
    v_start = torch.full((B, H, S, D), float(rank), device=device)

    send_to, recv_from = _ring_neighbors(dist.group.WORLD)
    cur_k = k_start.contiguous()
    cur_v = v_start.contiguous()

    seen_ranks = set()
    # Record the initial "seen" (own data, step 0)
    seen_ranks.add(int(cur_k[0, 0, 0, 0].item()))

    for step in range(P - 1):
        cur_k, cur_v = _ring_p2p_exchange(
            cur_k, cur_v, send_to, recv_from, dist.group.WORLD,
        )
        seen_ranks.add(int(cur_k[0, 0, 0, 0].item()))

    expected_ranks = set(range(P))
    ok = seen_ranks == expected_ranks
    print(f"[rank {rank}] ring-rotation: seen={sorted(seen_ranks)} "
          f"{'✓' if ok else '✗ FAIL'}", flush=True)
    return ok


# ═══════════════════════════════════════════════════════════════════════════════
# 1.6  Uniform A2A fused-style (QKV + labels together conceptually)
# ═══════════════════════════════════════════════════════════════════════════════

def test_uniform_qkv_labels_joint(rank, P, device):
    """QKV and labels go through same uniform A2A: verify consistency."""
    B, H, S, D = 1, P * 3, 48, 16
    S_local = S // P
    hpr = H // P

    x_global = _make_global_tensor((B, H, S, D), device)
    q_shard = x_global[:, :, rank * S_local:(rank + 1) * S_local, :].contiguous()

    # Create labels that encode (head_id, seq_pos)
    labels_global = torch.zeros(B, H, S, dtype=torch.float32, device=device)
    for h in range(H):
        labels_global[0, h, :] = h * 10000 + torch.arange(S, device=device, dtype=torch.float32)
    dist.broadcast(labels_global, src=0)
    labels_shard = labels_global[:, :, rank * S_local:(rank + 1) * S_local].contiguous()

    # A2A Q
    q_u = _uniform_a2a_seq_to_head(q_shard, dist.group.WORLD)  # [B, H/P, S, D]

    # A2A labels (same pattern)
    labels_u = _uniform_a2a_seq_to_head(
        labels_shard.unsqueeze(-1), dist.group.WORLD,
    ).squeeze(-1)  # [B, H/P, S]

    # Verify: Q and labels are consistent — same head range
    expected_q = x_global[:, rank * hpr:(rank + 1) * hpr, :, :]
    expected_l = labels_global[:, rank * hpr:(rank + 1) * hpr, :]

    err_q = (q_u - expected_q).abs().max().item()
    err_l = (labels_u - expected_l).abs().max().item()

    ok = err_q < 1e-4 and err_l < 1e-4
    print(f"[rank {rank}] joint-qkv-labels: err_q={err_q:.2e} err_l={err_l:.2e} "
          f"{'✓' if ok else '✗ FAIL'}", flush=True)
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
        print(f"Sparse Ulysses V3 — Tier 1 distributed tests (world_size={world_size})")
        print("=" * 60, flush=True)

    results = []

    # 1.1 Uniform A2A
    results.append(test_uniform_roundtrip(rank, world_size, device))
    dist.barrier()
    results.append(test_uniform_labels_through_a2a(rank, world_size, device))
    dist.barrier()

    # 1.2 Balanced A2A (seq↔head)
    results.append(test_balanced_seq_to_head_roundtrip(rank, world_size, device))
    dist.barrier()
    results.append(test_balanced_labels_through_a2a(rank, world_size, device))
    dist.barrier()

    # 1.3 Balanced head redistribute
    results.append(test_balanced_head_redistribute_roundtrip(rank, world_size, device))
    dist.barrier()

    # 1.4 All-gather stats
    results.append(test_all_gather_stats_3way(rank, world_size, device))
    dist.barrier()

    # 1.5 Ring P2P
    results.append(test_ring_p2p_exchange(rank, world_size, device))
    dist.barrier()
    results.append(test_ring_full_rotation(rank, world_size, device))
    dist.barrier()

    # 1.6 Joint QKV+labels
    results.append(test_uniform_qkv_labels_joint(rank, world_size, device))
    dist.barrier()

    # Reduce pass/fail across ranks
    local_ok = torch.tensor([1 if all(results) else 0], device=device)
    dist.all_reduce(local_ok, op=dist.ReduceOp.MIN)
    all_ok = bool(local_ok.item())

    if rank == 0:
        print("=" * 60)
        print(f"{'ALL V3 TIER 1 DISTRIBUTED TESTS PASSED ✅' if all_ok else 'SOME TESTS FAILED ❌'}")
        print("=" * 60, flush=True)

    dist.destroy_process_group()
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
