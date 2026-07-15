"""
Sparse Ulysses V2 — In-Step Two-Phase Head Rebalancing
=======================================================

This is a SELF-CONTAINED, ISOLATED reimplementation of sparse Ulysses that
follows the "probe-then-rebalance within a single step" semantics:

    ① Uniform All-to-All        → head-parallel (H/P heads, full sequence)
    ② Local K-Means             → per-head sparsity (density) & MMA (active blocks)
    ③ all_gather stats → solve  → compare sparsity vs block-count allocation
    ④ Balanced All-to-All       → redistribute WHOLE heads by ③'s allocation
                                  (moves big QKV + small per-head metadata;
                                   NO K-Means recomputation on the target rank)
    ⑤ Block-sparse attention    → timed (compute_ms) for load-balance evaluation
    ⑥ Inverse Balanced A2A      → restore original head order + seq-parallel layout

KEY DIFFERENCE vs the legacy `sparse_ulysses.py`:
  - Legacy: ONE head-parallel layout per step; the current step's stats are cached
    and used by FUTURE steps (cross-step amortization). One all-to-all per step.
  - V2:     TWO head-parallel layouts per step (uniform probe + balanced compute).
    The current step's stats drive the CURRENT step's allocation. Two all-to-all
    (seq→head) per step. More precise balance, ~2x QKV communication.

This module does NOT import anything from the legacy `sparse_ulysses.py`. The only
shared dependency is the pure, stateless allocation solver in
`svg/parallel/sparse_hcp.py`.

Tensor format: [B, H, S, D] throughout (SVG convention).
"""

import os
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

# Pure, stateless allocation solver (DP for 2 GPUs, LPT for >2). Reused — no copy.
from svg.parallel.sparse_hcp import solve_optimal_head_allocation as solve_head_allocation

# Env-var toggle for before/after comparison.
# Set SVG_V2_NO_FUSION=1 to run the old separate-NCCL-calls path.
_V2_FUSION = os.environ.get("SVG_V2_NO_FUSION") is None


# ═══════════════════════════════════════════════════════════════════════════════
# All-to-All Communication Primitives  (V2-private, [B, H, S, D])
# ═══════════════════════════════════════════════════════════════════════════════


def _uniform_a2a_seq_to_head(x: torch.Tensor, cp_group) -> torch.Tensor:
    """Uniform Ulysses: seq-parallel → head-parallel.

    Input:  [B, H,   S/P, D]
    Output: [B, H/P, S,   D]
    """
    B, H, S_local, D = x.shape
    P = dist.get_world_size(cp_group) if cp_group is not None else 1
    assert H % P == 0, f"H ({H}) must be divisible by world_size ({P})"
    heads_per_rank = H // P

    x_r = x.reshape(B, P, heads_per_rank, S_local, D)
    x_t = x_r.permute(1, 0, 2, 3, 4).contiguous()  # [P, B, H/P, S/P, D]

    send_size = B * heads_per_rank * S_local * D
    if P > 1:
        # Flatten to 1-D and split by element counts (consistent with balanced a2a).
        input_flat = x_t.reshape(-1)
        output_flat = torch.empty_like(input_flat)
        dist.all_to_all_single(
            output_flat, input_flat,
            output_split_sizes=[send_size] * P,
            input_split_sizes=[send_size] * P,
            group=cp_group,
        )
        output = output_flat.reshape(P, B, heads_per_rank, S_local, D)
    else:
        output = x_t

    output = output.permute(1, 2, 0, 3, 4).contiguous()  # [B, H/P, P, S/P, D]
    output = output.reshape(B, heads_per_rank, P * S_local, D)
    return output


def _uniform_a2a_head_to_seq(x: torch.Tensor, cp_group) -> torch.Tensor:
    """Uniform Ulysses reverse: head-parallel → seq-parallel.

    Input:  [B, H/P, S,   D]
    Output: [B, H,   S/P, D]
    """
    B, heads_per_rank, S, D = x.shape
    P = dist.get_world_size(cp_group) if cp_group is not None else 1
    S_local = S // P
    H = heads_per_rank * P

    x_r = x.reshape(B, heads_per_rank, P, S_local, D)
    x_t = x_r.permute(2, 0, 1, 3, 4).contiguous()  # [P, B, H/P, S/P, D]

    send_size = B * heads_per_rank * S_local * D
    if P > 1:
        input_flat = x_t.reshape(-1)
        output_flat = torch.empty_like(input_flat)
        dist.all_to_all_single(
            output_flat, input_flat,
            output_split_sizes=[send_size] * P,
            input_split_sizes=[send_size] * P,
            group=cp_group,
        )
        output = output_flat.reshape(P, B, heads_per_rank, S_local, D)
    else:
        output = x_t

    output = output.permute(1, 0, 2, 3, 4).contiguous()  # [B, P, H/P, S/P, D]
    output = output.reshape(B, H, S_local, D)
    return output


def _uniform_a2a_seq_to_head_fused(
    q_shard: torch.Tensor,
    k_shard: torch.Tensor,
    v_shard: torch.Tensor,
    cp_group,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused uniform Ulysses: 1 all-to-all for Q+K+V (was 3).

    Input:  q_shard, k_shard, v_shard  each [B, H, S/P, D]
    Output: q_u, k_u, v_u               each [B, H/P, S, D]

    Uses per-head interleaving (q0,k0,v0,q1,k1,v1,...) so that the A2A's
    positional head grouping splits heads evenly across q/k/v sources,
    producing results identical to three separate calls.
    """
    B, H, S_local, D = q_shard.shape
    # Interleave at per-head granularity: stack → [B, H, 3, S/P, D], then
    # reshape to [B, 3*H, S/P, D] giving q0,k0,v0,q1,k1,v1,q2,k2,v2,...
    qkv = torch.stack([q_shard, k_shard, v_shard], dim=2)
    qkv = qkv.reshape(B, H * 3, S_local, D)
    # One all-to-all instead of three
    qkv_u = _uniform_a2a_seq_to_head(qkv, cp_group)  # [B, 3*H/P, S, D]
    # Un-interleave: [B, H/P, 3, S, D] then split along dim=2
    qkv_u = qkv_u.reshape(B, qkv_u.shape[1] // 3, 3, qkv_u.shape[2], D)
    q_u, k_u, v_u = qkv_u[:, :, 0], qkv_u[:, :, 1], qkv_u[:, :, 2]
    return q_u.contiguous(), k_u.contiguous(), v_u.contiguous()


def _balanced_head_redistribute(
    x: torch.Tensor,
    cp_group,
    idx_list: List[int],
    num_list: List[int],
    src_num_list: List[int],
) -> torch.Tensor:
    """Redistribute WHOLE heads between ranks, uniform → balanced layout.

    Both source and destination hold the FULL sequence; only the head partition
    changes. This is a per-head all-to-all with uneven splits.

    Input:  x         [B, H_src_local, S, D]   (this rank's uniform heads)
    Output:           [B, H_dst_local, S, D]   (this rank's balanced heads)

    Args:
        idx_list:     global head order (length H), heads listed in dest-rank order.
        num_list:     dest head count per rank (length P).
        src_num_list: src  head count per rank (length P) — uniform = [H/P]*P.

    ─── OPTIMIZATION HOOK ────────────────────────────────────────────────────
    First version does a FULL all-to-all (every rank sends all its heads to their
    destination ranks). Since the uniform layout already places most heads on the
    correct rank, a future optimization can send ONLY the heads that actually move
    (P2P diff-only). The signature is stable; swap the body to optimize.
    ──────────────────────────────────────────────────────────────────────────
    """
    B, H_src_local, S, D = x.shape
    P = dist.get_world_size(cp_group) if cp_group is not None else 1
    rank = dist.get_rank(cp_group) if cp_group is not None else 0

    if P == 1:
        # Single rank: just reorder heads according to idx_list.
        return x[:, idx_list, :, :].contiguous()

    # Global head id held locally in uniform layout (contiguous block).
    src_start = sum(src_num_list[:rank])
    local_global_ids = list(range(src_start, src_start + H_src_local))

    # For each destination rank r, which of MY local heads go there?
    # Build dest-rank → list of (my_local_index) using idx_list/num_list.
    # dest_rank_heads[r] = set of global head ids assigned to rank r.
    dest_rank_of_head: Dict[int, int] = {}
    cursor = 0
    for r in range(P):
        for h in idx_list[cursor:cursor + num_list[r]]:
            dest_rank_of_head[h] = r
        cursor += num_list[r]

    # Order my local heads by destination rank (so send buffer is contiguous per rank).
    send_order_local_idx = [[] for _ in range(P)]
    for li, gid in enumerate(local_global_ids):
        send_order_local_idx[dest_rank_of_head[gid]].append(li)

    perm_local = [li for r in range(P) for li in send_order_local_idx[r]]
    x_send = x[:, perm_local, :, :].contiguous()  # [B, H_src_local, S, D] grouped by dest

    # input split: how many heads I send to each rank
    input_head_counts = [len(send_order_local_idx[r]) for r in range(P)]
    input_split_sizes = [B * c * S * D for c in input_head_counts]

    # output split: how many heads I receive from each source rank.
    # From src rank s, I receive the heads that (a) are in my dest set and
    # (b) were held by s in uniform layout.
    my_dst_start = sum(num_list[:rank])
    my_dst_heads = set(idx_list[my_dst_start:my_dst_start + num_list[rank]])
    recv_head_counts = []
    recv_src_global_ids: List[List[int]] = []
    for s in range(P):
        s_start = sum(src_num_list[:s])
        s_heads = set(range(s_start, s_start + src_num_list[s]))
        got = sorted(my_dst_heads & s_heads)
        recv_head_counts.append(len(got))
        recv_src_global_ids.append(got)
    output_split_sizes = [B * c * S * D for c in recv_head_counts]

    x_flat = x_send.permute(1, 0, 2, 3).contiguous().view(-1)  # heads-major
    output_flat = torch.empty(sum(output_split_sizes), device=x.device, dtype=x.dtype)
    dist.all_to_all_single(
        output_flat, x_flat,
        output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes,
        group=cp_group,
    )

    # Reassemble received heads, then reorder into balanced local order (idx_list order).
    recv_global_ids_in_recv_order = [g for s in range(P) for g in recv_src_global_ids[s]]
    chunks = []
    offset = 0
    for c in recv_head_counts:
        sz = B * c * S * D
        if c > 0:
            chunk = output_flat[offset:offset + sz].reshape(c, B, S, D)
            chunks.append(chunk)
        offset += sz
    if chunks:
        recv = torch.cat(chunks, dim=0)  # [H_dst_local, B, S, D] in recv order
    else:
        recv = torch.empty(0, B, S, D, device=x.device, dtype=x.dtype)

    # Target order: idx_list[my_dst_start : my_dst_start+num_list[rank]]
    target_order = idx_list[my_dst_start:my_dst_start + num_list[rank]]
    pos_in_recv = {g: i for i, g in enumerate(recv_global_ids_in_recv_order)}
    reorder = [pos_in_recv[g] for g in target_order]
    recv = recv[reorder, :, :, :]  # [H_dst_local, B, S, D]
    out = recv.permute(1, 0, 2, 3).contiguous()  # [B, H_dst_local, S, D]
    return out


def _diffonly_is_safe(idx_list: List[int], num_list: List[int],
                       src_num_list: List[int]) -> bool:
    """Check whether diff-only redistribute is safe for ALL ranks.

    Diff-only sends only heads whose destination rank ≠ source rank.  This is
    unsafe when any rank sends *nothing* (``total_moving == 0``) because NCCL
    ``all_to_all_single`` may hang with an empty input tensor on that rank.

    Both ranks must agree on the communication pattern, so this check is
    deterministic from the global allocation (same ``idx_list``/``num_list``
    on every rank after the stats all_gather).

    Returns True when every rank has at least one head that changes rank.
    """
    for r in range(len(num_list)):
        r_start = sum(src_num_list[:r])
        r_heads = set(range(r_start, r_start + src_num_list[r]))
        dst_start = sum(num_list[:r])
        r_targets = set(idx_list[dst_start:dst_start + num_list[r]])
        if r_heads.issubset(r_targets):
            # All of rank r's heads stay → rank r sends nothing → unsafe.
            return False
    return True


def _balanced_head_redistribute_diffonly(
    x: torch.Tensor,
    cp_group,
    idx_list: List[int],
    num_list: List[int],
    src_num_list: List[int],
) -> torch.Tensor:
    """Redistribute only heads that CHANGE rank via all-to-all; keep resident heads.

    Unlike ``_balanced_head_redistribute`` which sends ALL heads (including self-
    sends), this sends only heads whose destination rank differs from their source
    rank.  For typical 2-GPU allocations like [5, 7] from a [6, 6] uniform layout,
    only **1 head** moves instead of 6 — an ~83% reduction in communication volume.

    Heads that stay on their source rank are kept in place and reordered at the end
    with zero network traffic.
    """
    B, H_src_local, S, D = x.shape
    P = dist.get_world_size(cp_group) if cp_group is not None else 1
    rank = dist.get_rank(cp_group) if cp_group is not None else 0

    if P == 1:
        return x[:, idx_list, :, :].contiguous()

    # ---- map global head-id → destination rank (shared routing table) ----------
    dest_rank_of_head: Dict[int, int] = {}
    cursor = 0
    for r in range(P):
        for h in idx_list[cursor:cursor + num_list[r]]:
            dest_rank_of_head[h] = r
        cursor += num_list[r]

    # ---- classify every local head as *keep* or *send* ------------------------
    src_start = sum(src_num_list[:rank])
    local_global_ids = list(range(src_start, src_start + H_src_local))

    my_dst_start = sum(num_list[:rank])
    my_dst_heads = set(idx_list[my_dst_start:my_dst_start + num_list[rank]])

    keep_local_idx: List[int] = []               # heads staying on this rank
    send_order: List[List[int]] = [[] for _ in range(P)]  # moving heads → dest rank

    for li, gid in enumerate(local_global_ids):
        if gid in my_dst_heads:
            keep_local_idx.append(li)
        else:
            send_order[dest_rank_of_head[gid]].append(li)

    # ---- fast path: nothing moves in EITHER direction → just reorder ---------
    total_moving = sum(len(so) for so in send_order)

    # Compute receive counts early — needed for the fast-path guard.
    # (A rank may send nothing but still need to RECEIVE heads from others.)
    recv_head_counts: List[int] = []
    recv_src_global_ids: List[List[int]] = []
    for s in range(P):
        if s == rank:
            recv_head_counts.append(0)
            recv_src_global_ids.append([])
            continue
        s_start = sum(src_num_list[:s])
        s_heads = set(range(s_start, s_start + src_num_list[s]))
        got = sorted(my_dst_heads & s_heads)
        recv_head_counts.append(len(got))
        recv_src_global_ids.append(got)
    total_recv_heads = sum(recv_head_counts)

    if total_moving == 0 and total_recv_heads == 0:
        target_order = idx_list[my_dst_start:my_dst_start + num_list[rank]]
        pos = {g: i for i, g in enumerate(local_global_ids)}
        reorder = [pos[g] for g in target_order]
        return x[:, reorder, :, :].contiguous()

    # ---- build send buffer (moving heads only, grouped by destination rank) ---
    perm_send = [li for r in range(P) for li in send_order[r]]
    x_send = x[:, perm_send, :, :].contiguous()   # [B, H_moving, S, D]
    input_head_counts = [len(send_order[r]) for r in range(P)]
    input_split_sizes = [B * c * S * D for c in input_head_counts]

    output_split_sizes = [B * c * S * D for c in recv_head_counts]
    total_recv = sum(output_split_sizes)

    # ---- all-to-all for moving heads only ------------------------------------
    if total_recv > 0:
        x_flat = x_send.permute(1, 0, 2, 3).contiguous().view(-1)
        output_flat = torch.empty(total_recv, device=x.device, dtype=x.dtype)
        dist.all_to_all_single(
            output_flat, x_flat,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=cp_group,
        )

        # reassemble → [H_recv, B, S, D]
        chunks: List[torch.Tensor] = []
        offset = 0
        for c in recv_head_counts:
            sz = B * c * S * D
            if c > 0:
                chunk = output_flat[offset:offset + sz].reshape(c, B, S, D)
                chunks.append(chunk)
            offset += sz
        recv = torch.cat(chunks, dim=0) if chunks else \
            torch.empty(0, B, S, D, device=x.device, dtype=x.dtype)
    else:
        recv = torch.empty(0, B, S, D, device=x.device, dtype=x.dtype)

    # ---- merge kept + received, reorder to target (idx_list) order -----------
    keep_global_ids = [local_global_ids[li] for li in keep_local_idx]
    recv_global_ids_flat = [g for s in range(P) for g in recv_src_global_ids[s]]
    all_local_gids = keep_global_ids + recv_global_ids_flat

    # keep heads → head-major: [H_keep, B, S, D]
    x_keep_h = x[:, keep_local_idx, :, :].permute(1, 0, 2, 3) \
        if keep_local_idx else \
        torch.empty(0, B, S, D, device=x.device, dtype=x.dtype)

    if x_keep_h.shape[0] > 0 and recv.shape[0] > 0:
        merged = torch.cat([x_keep_h, recv], dim=0)      # [H_total, B, S, D]
    elif x_keep_h.shape[0] > 0:
        merged = x_keep_h
    else:
        merged = recv

    target_order = idx_list[my_dst_start:my_dst_start + num_list[rank]]
    pos_in_merged = {g: i for i, g in enumerate(all_local_gids)}
    reorder = [pos_in_merged[g] for g in target_order]
    merged = merged[reorder, :, :, :]                     # [H_dst, B, S, D]
    out = merged.permute(1, 0, 2, 3).contiguous()         # [B, H_dst, S, D]
    return out


def _balanced_a2a_head_to_seq(
    x: torch.Tensor,
    cp_group,
    idx_list: List[int],
    num_list: List[int],
    num_heads: int,
) -> torch.Tensor:
    """Balanced Ulysses reverse: head-parallel (uneven) → seq-parallel.

    Input:  [B, H_local, S,   D]  (balanced heads, full sequence)
    Output: [B, H,       S/P, D]  (all heads restored to original order)
    """
    B, local_heads, S, D = x.shape
    P = dist.get_world_size(cp_group) if cp_group is not None else 1
    S_local = S // P
    H = num_heads

    if P == 1:
        # Single rank: heads are in idx_list order; restore original order.
        inv = torch.argsort(torch.tensor(idx_list, device=x.device))
        return x[:, inv, :, :].contiguous()

    x_r = x.reshape(B, local_heads, P, S_local, D)
    x_t = x_r.permute(2, 0, 1, 3, 4).contiguous()  # [P, B, local_heads, S/P, D]

    send_per_dest = B * local_heads * S_local * D
    input_split_sizes = [send_per_dest] * P
    output_split_sizes = [B * n * S_local * D for n in num_list]

    x_flat = x_t.reshape(-1)
    output_flat = torch.empty(sum(output_split_sizes), device=x.device, dtype=x.dtype)
    dist.all_to_all_single(
        output_flat, x_flat,
        output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes,
        group=cp_group,
    )

    chunks = []
    offset = 0
    for src_r in range(P):
        sz = B * num_list[src_r] * S_local * D
        chunk = output_flat[offset:offset + sz].reshape(B, num_list[src_r], S_local, D)
        chunks.append(chunk)
        offset += sz
    output = torch.cat(chunks, dim=1)  # [B, H, S/P, D] in idx_list order

    inv_perm = torch.argsort(torch.tensor(idx_list, device=x.device))
    output = output[:, inv_perm, :, :].contiguous()
    return output


# ═══════════════════════════════════════════════════════════════════════════════
# Per-head metadata redistribution (labels, dynamic_map, cluster sizes)
# ═══════════════════════════════════════════════════════════════════════════════


def _redistribute_head_meta(
    tensor: torch.Tensor,   # [B, H_src_local, *]  per-head metadata
    cp_group,
    idx_list: List[int],
    num_list: List[int],
    src_num_list: List[int],
) -> torch.Tensor:
    """Redistribute a per-head metadata tensor with the SAME routing as QKV.

    Works for any [B, H_src_local, ...] tensor (labels [.,.,S], dynamic_map
    [.,.,qc,kc], sizes [.,.,qc]). Flattens trailing dims, reuses the head-move
    logic, restores shape.
    """
    B, H_src_local = tensor.shape[0], tensor.shape[1]
    trailing = tensor.shape[2:]
    flat = tensor.reshape(B, H_src_local, -1)  # [B, H_src_local, F]
    F = flat.shape[-1]
    # Reuse the redistribute by treating F as "D" and S=1.
    x = flat.unsqueeze(2)  # [B, H_src_local, 1, F]  → S=1, D=F
    moved = _balanced_head_redistribute(x, cp_group, idx_list, num_list, src_num_list)
    # moved: [B, H_dst_local, 1, F]
    H_dst_local = moved.shape[1]
    out = moved.reshape(B, H_dst_local, *trailing)
    return out


def _balanced_head_redistribute_multi(
    tensors: List[torch.Tensor],
    cp_group,
    idx_list: List[int],
    num_list: List[int],
    src_num_list: List[int],
) -> List[torch.Tensor]:
    """Fused balanced redistribution: 1 all-to-all for N tensors (was N calls).

    All tensors share the SAME head routing (idx_list/num_list). Each has shape
    [B, H_src, *trailing_dims]. Tensors with different dtypes are temporarily
    cast to float32; output tensors are cast back to their original dtypes.

    Returns a list of [B, H_dst, *trailing_dims] in the same order as input.
    """
    if len(tensors) == 0:
        return []

    P = dist.get_world_size(cp_group) if cp_group is not None else 1
    B = tensors[0].shape[0]
    H_src = tensors[0].shape[1]

    # Flatten each tensor to [B, H_src, F_i], tracking original info.
    flat_parts = []
    meta = []  # (orig_shape, trailing, F_i, orig_dtype)
    for t in tensors:
        trailing = t.shape[2:]
        orig_dtype = t.dtype
        # Cast non-float dtypes to float32 for the collective.
        if t.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            t_float = t.float()
        else:
            t_float = t
        flat = t_float.reshape(B, H_src, -1)
        flat_parts.append(flat)
        meta.append((t.shape, trailing, flat.shape[-1], orig_dtype))

    # Concatenate: [B, H_src, F_total]
    fused = torch.cat(flat_parts, dim=-1)

    # Redistribute using existing primitive (treat F_total as D, insert S=1).
    fused_4d = fused.unsqueeze(2)  # [B, H_src, 1, F_total]
    out_4d = _balanced_head_redistribute(
        fused_4d.to(tensors[0].device), cp_group, idx_list, num_list, src_num_list
    )
    # out_4d: [B, H_dst, 1, F_total]
    H_dst = out_4d.shape[1]
    fused_out = out_4d.squeeze(2)  # [B, H_dst, F_total]

    # Split and restore shapes + dtypes.
    results = []
    offset = 0
    for orig_shape, trailing, F_i, orig_dtype in meta:
        chunk = fused_out[:, :, offset:offset + F_i]
        # Restore original shape.
        chunk = chunk.reshape(B, H_dst, *trailing)
        # Cast back to original dtype if needed.
        if chunk.dtype != orig_dtype:
            chunk = chunk.to(orig_dtype)
        results.append(chunk)
        offset += F_i

    return results


def _balanced_head_redistribute_multi_diffonly(
    tensors: List[torch.Tensor],
    cp_group,
    idx_list: List[int],
    num_list: List[int],
    src_num_list: List[int],
) -> List[torch.Tensor]:
    """Fused diff-only balanced redistribution: 1 all-to-all for N tensors.

    Like ``_balanced_head_redistribute_multi`` but only sends heads that CHANGE
    rank.  All tensors share the same head routing.  Non-float dtypes are cast to
    float32 for the collective and restored afterwards.

    This is the fused-QKV companion to ``_balanced_head_redistribute_diffonly``.
    Use it when you have 3 tensors (Q, K, V) that move together — 1 network round
    instead of 3.
    """
    if len(tensors) == 0:
        return []

    P = dist.get_world_size(cp_group) if cp_group is not None else 1
    rank = dist.get_rank(cp_group) if cp_group is not None else 0
    B = tensors[0].shape[0]
    H_src = tensors[0].shape[1]

    # ---- shared routing table ------------------------------------------------
    dest_rank_of_head: Dict[int, int] = {}
    cursor = 0
    for r in range(P):
        for h in idx_list[cursor:cursor + num_list[r]]:
            dest_rank_of_head[h] = r
        cursor += num_list[r]

    src_start = sum(src_num_list[:rank])
    local_global_ids = list(range(src_start, src_start + H_src))
    my_dst_start = sum(num_list[:rank])
    my_dst_heads = set(idx_list[my_dst_start:my_dst_start + num_list[rank]])

    # ---- classify: keep vs send -----------------------------------------------
    keep_local_idx: List[int] = []
    send_order: List[List[int]] = [[] for _ in range(P)]

    for li, gid in enumerate(local_global_ids):
        if gid in my_dst_heads:
            keep_local_idx.append(li)
        else:
            send_order[dest_rank_of_head[gid]].append(li)

    total_moving = sum(len(so) for so in send_order)

    # ---- flatten + concat all tensors → [B, H_src, F_total] -------------------
    flat_parts: List[torch.Tensor] = []
    meta: List[Tuple] = []   # (orig_shape, trailing, F_i, orig_dtype)
    for t in tensors:
        trailing = t.shape[2:]
        orig_dtype = t.dtype
        if t.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            t_float = t.float()
        else:
            t_float = t
        flat = t_float.reshape(B, H_src, -1)
        flat_parts.append(flat)
        meta.append((t.shape, trailing, flat.shape[-1], orig_dtype))

    fused = torch.cat(flat_parts, dim=-1)               # [B, H_src, F_total]
    F_total = fused.shape[-1]

    # ---- compute receive counts early (needed for fast-path guard) --------------
    recv_head_counts: List[int] = []
    recv_src_gids: List[List[int]] = []
    for s in range(P):
        if s == rank:
            recv_head_counts.append(0)
            recv_src_gids.append([])
            continue
        s_start = sum(src_num_list[:s])
        s_heads = set(range(s_start, s_start + src_num_list[s]))
        got = sorted(my_dst_heads & s_heads)
        recv_head_counts.append(len(got))
        recv_src_gids.append(got)
    total_recv_heads = sum(recv_head_counts)

    if total_moving == 0 and total_recv_heads == 0:
        # Fast path: nothing moves in either direction, just reorder in-place.
        target_order = idx_list[my_dst_start:my_dst_start + num_list[rank]]
        pos = {g: i for i, g in enumerate(local_global_ids)}
        reorder = [pos[g] for g in target_order]
        H_dst = num_list[rank]
        results: List[torch.Tensor] = []
        offset = 0
        for orig_shape, trailing, F_i, orig_dtype in meta:
            chunk = fused[:, reorder, offset:offset + F_i]
            chunk = chunk.reshape(B, H_dst, *trailing)
            if chunk.dtype != orig_dtype:
                chunk = chunk.to(orig_dtype)
            results.append(chunk)
            offset += F_i
        return results

    # ---- send buffer: moving heads only --------------------------------------
    perm_send = [li for r in range(P) for li in send_order[r]]
    fused_send = fused[:, perm_send, :].contiguous()     # [B, H_moving, F]

    # Pack as [B, H_moving, F] → [H_moving, B, 1, F] → flatten
    fused_4d = fused_send.permute(1, 0, 2).unsqueeze(2)  # [H_moving, B, 1, F]
    x_flat = fused_4d.contiguous().view(-1)

    input_head_counts = [len(send_order[r]) for r in range(P)]
    input_split_sizes = [B * c * 1 * F_total for c in input_head_counts]

    output_split_sizes = [B * c * 1 * F_total for c in recv_head_counts]
    total_recv = sum(output_split_sizes)

    # ---- all-to-all for moving heads -----------------------------------------
    if total_recv > 0:
        output_flat = torch.empty(total_recv, device=fused.device, dtype=fused.dtype)
        dist.all_to_all_single(
            output_flat, x_flat,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=cp_group,
        )
        # reassemble → [H_recv, B, 1, F]
        chunks: List[torch.Tensor] = []
        offset = 0
        for c in recv_head_counts:
            sz = B * c * 1 * F_total
            if c > 0:
                chunk = output_flat[offset:offset + sz].reshape(c, B, 1, F_total)
                chunks.append(chunk)
            offset += sz
        recv_4d = torch.cat(chunks, dim=0) if chunks else \
            torch.empty(0, B, 1, F_total, device=fused.device, dtype=fused.dtype)
        recv_fused = recv_4d.squeeze(2)                  # [H_recv, B, F]
    else:
        recv_fused = torch.empty(0, B, F_total, device=fused.device, dtype=fused.dtype)

    # ---- merge kept + received, reorder --------------------------------------
    keep_global_ids = [local_global_ids[li] for li in keep_local_idx]
    recv_global_ids_flat = [g for s in range(P) for g in recv_src_gids[s]]
    all_local_gids = keep_global_ids + recv_global_ids_flat

    fused_keep_h = fused[:, keep_local_idx, :].permute(1, 0, 2) \
        if keep_local_idx else \
        torch.empty(0, B, F_total, device=fused.device, dtype=fused.dtype)

    if fused_keep_h.shape[0] > 0 and recv_fused.shape[0] > 0:
        merged = torch.cat([fused_keep_h, recv_fused], dim=0)
    elif fused_keep_h.shape[0] > 0:
        merged = fused_keep_h
    else:
        merged = recv_fused

    target_order = idx_list[my_dst_start:my_dst_start + num_list[rank]]
    pos_in_merged = {g: i for i, g in enumerate(all_local_gids)}
    reorder = [pos_in_merged[g] for g in target_order]
    merged = merged[reorder, :, :]                        # [H_dst, B, F]
    H_dst = merged.shape[0]
    fused_out = merged.permute(1, 0, 2).contiguous()      # [B, H_dst, F]

    # ---- split into original tensors -----------------------------------------
    results = []
    offset = 0
    for orig_shape, trailing, F_i, orig_dtype in meta:
        chunk = fused_out[:, :, offset:offset + F_i]
        chunk = chunk.reshape(B, H_dst, *trailing)
        if chunk.dtype != orig_dtype:
            chunk = chunk.to(orig_dtype)
        results.append(chunk)
        offset += F_i

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Stats Collection
# ═══════════════════════════════════════════════════════════════════════════════


def compute_per_head_burden(
    dynamic_map: torch.Tensor,       # [B, H_local, qc, kc]
    q_cluster_sizes: torch.Tensor,   # [B, H_local, qc]
    k_cluster_sizes: torch.Tensor,   # [B, H_local, kc]
    return_tile_burden: bool = False,
    Br: int = 64,
    Bc: int = 128,
):
    """Per-head (density, active_blocks, [tile_burden]) from K-Means results.

    density:       token-weighted block density (0~1, lower = sparser)
    active_blocks: number of selected QxK blocks (unweighted count)
    tile_burden:   per-head sum of ceil(qc_sz/Br)*ceil(kc_sz/Bc) over active
                   blocks. Directly proportional to Tensor Core tile count.
                   Only returned when return_tile_burden=True.

    Br, Bc: FA2 kernel Q-tile and KV-tile sizes (default 64, 128 for Ampere).
            Used only when return_tile_burden=True.
    """
    import math

    clustered_block_size = q_cluster_sizes[:, :, :, None].float() * k_cluster_sizes[:, :, None, :].float()
    masked_block_size = clustered_block_size * dynamic_map.float()
    density = masked_block_size.sum(dim=(2, 3)) / clustered_block_size.sum(dim=(2, 3)).clamp(min=1)
    density = density.mean(dim=0)  # [H_local]

    active_blocks = dynamic_map.sum(dim=(2, 3)).float().mean(dim=0)  # [H_local]

    if return_tile_burden:
        # Tile-adjusted burden: ceil(qc_sz/Br) * ceil(kc_sz/Bc) per active block.
        # This accounts for Tensor Core tile quantization waste.
        q_tiles = (q_cluster_sizes.float() + Br - 1) // Br   # ceil division
        k_tiles = (k_cluster_sizes.float() + Bc - 1) // Bc   # ceil division
        # Per-block tile cost: outer product [B, H_local, qc, kc]
        tile_cost = q_tiles[:, :, :, None] * k_tiles[:, :, None, :]
        tile_burden = (tile_cost * dynamic_map.float()).sum(dim=(2, 3)).mean(dim=0)
        return density, active_blocks, tile_burden

    return density, active_blocks


def all_gather_head_stats(
    local_stats: torch.Tensor,       # [H_local]
    local_head_ids: torch.Tensor,    # [H_local] global ids
    num_heads: int,
    cp_group,
) -> torch.Tensor:
    """All-gather per-head stats into a full [H] vector (float)."""
    P = dist.get_world_size(cp_group) if cp_group is not None else 1
    device = local_stats.device

    if P == 1:
        out = torch.zeros(num_heads, dtype=torch.float, device=device)
        out[local_head_ids.long()] = local_stats.float()
        return out

    h_local = torch.tensor([local_stats.numel()], device=device, dtype=torch.long)
    h_counts = [torch.zeros_like(h_local) for _ in range(P)]
    dist.all_gather(h_counts, h_local, group=cp_group)
    max_h = int(torch.stack(h_counts).max().item())

    pad_ids = torch.full((max_h,), -1, dtype=torch.long, device=device)
    pad_stats = torch.zeros((max_h,), dtype=torch.float, device=device)
    pad_ids[:local_stats.numel()] = local_head_ids.long()
    pad_stats[:local_stats.numel()] = local_stats.float()

    buf_ids = [torch.zeros_like(pad_ids) for _ in range(P)]
    buf_stats = [torch.zeros_like(pad_stats) for _ in range(P)]
    dist.all_gather(buf_ids, pad_ids, group=cp_group)
    dist.all_gather(buf_stats, pad_stats, group=cp_group)

    out = torch.zeros(num_heads, dtype=torch.float, device=device)
    all_ids = torch.cat(buf_ids)
    all_stats = torch.cat(buf_stats)
    valid = all_ids >= 0
    out[all_ids[valid]] = all_stats[valid]
    return out


def all_gather_head_stats_fused(
    local_density: torch.Tensor,       # [H_local]
    local_blocks: torch.Tensor,        # [H_local]
    local_head_ids: torch.Tensor,      # [H_local] global ids
    num_heads: int,
    cp_group,
    local_tile: Optional[torch.Tensor] = None,  # [H_local] or None
) -> Tuple[torch.Tensor, ...]:
    """Fused all-gather for density+blocks[+tile_burden]: 2 all_gather calls.

    Optimization over calling all_gather_head_stats() separately:
      - Removes the h_counts probe (uniform layout → fixed H/P per rank).
      - Packs density+blocks[+tile] into [H_local, 2 or 3] so one all_gather
        handles all metrics.

    When local_tile is provided, returns (global_density, global_blocks, global_tile).
    Otherwise returns (global_density, global_blocks).
    """
    P = dist.get_world_size(cp_group) if cp_group is not None else 1
    device = local_density.device
    n_metrics = 3 if local_tile is not None else 2

    if P == 1:
        out_d = torch.zeros(num_heads, dtype=torch.float, device=device)
        out_b = torch.zeros(num_heads, dtype=torch.float, device=device)
        ids = local_head_ids.long()
        out_d[ids] = local_density.float()
        out_b[ids] = local_blocks.float()
        if local_tile is not None:
            out_t = torch.zeros(num_heads, dtype=torch.float, device=device)
            out_t[ids] = local_tile.float()
            return out_d, out_b, out_t
        return out_d, out_b

    H_per_rank = num_heads // P
    H_local = local_density.numel()

    # Pack density + blocks + [tile] into [H_local, n_metrics].
    tensors = [local_density.float(), local_blocks.float()]
    if local_tile is not None:
        tensors.append(local_tile.float())
    local_packed = torch.stack(tensors, dim=-1)  # [H_local, n_metrics]

    pad_ids = torch.full((H_per_rank,), -1, dtype=torch.long, device=device)
    pad_stats = torch.zeros((H_per_rank, n_metrics), dtype=torch.float, device=device)
    pad_ids[:H_local] = local_head_ids.long()
    pad_stats[:H_local] = local_packed

    buf_ids = [torch.zeros_like(pad_ids) for _ in range(P)]
    buf_stats = [torch.zeros_like(pad_stats) for _ in range(P)]
    dist.all_gather(buf_ids, pad_ids, group=cp_group)     # call 1 of 2
    dist.all_gather(buf_stats, pad_stats, group=cp_group)  # call 2 of 2

    all_ids = torch.cat(buf_ids)
    all_stats = torch.cat(buf_stats)  # [P * H_per_rank, n_metrics]
    valid = all_ids >= 0
    valid_ids = all_ids[valid]

    out_d = torch.zeros(num_heads, dtype=torch.float, device=device)
    out_b = torch.zeros(num_heads, dtype=torch.float, device=device)
    out_d[valid_ids] = all_stats[valid, 0]
    out_b[valid_ids] = all_stats[valid, 1]
    if local_tile is not None:
        out_t = torch.zeros(num_heads, dtype=torch.float, device=device)
        out_t[valid_ids] = all_stats[valid, 2]
        return out_d, out_b, out_t
    return out_d, out_b


# ═══════════════════════════════════════════════════════════════════════════════
# Main V2 Attention
# ═══════════════════════════════════════════════════════════════════════════════


class SparseUlyssesV2Attention:
    """In-step two-phase head-rebalanced sparse Ulysses (see module docstring)."""

    def __init__(
        self,
        cp_group,
        num_heads: int,
        head_dim: int,
        num_q_centroids: int,
        num_k_centroids: int,
        top_p: float = 0.9,
        min_kc_ratio: float = 0.0,
        alloc_metric: str = "active_blocks",
        tile_br: int = 64,
        tile_bc: int = 128,
    ):
        self.cp_group = cp_group
        self.world_size = dist.get_world_size(cp_group) if cp_group is not None else 1
        self.rank = dist.get_rank(cp_group) if cp_group is not None else 0

        self.H = num_heads
        self.D = head_dim
        self.num_qc = num_q_centroids
        self.num_kc = num_k_centroids
        self.top_p = top_p
        self.min_kc_ratio = min_kc_ratio
        self.alloc_metric = alloc_metric
        self.tile_br = tile_br
        self.tile_bc = tile_bc

        self.step_count = 0
        self.timing_records: List[Dict] = []
        # Per-layer centroid cache for K-Means warm-start.
        # Key: layer_idx → (q_centroids, k_centroids) from the uniform (probe) layout.
        # First call for a layer uses kmeans_iter_init (cold); subsequent calls
        # warm-start from cached centroids with kmeans_iter_step.
        self._centroid_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

    # ------------------------------------------------------------------
    @torch.no_grad()
    def warmup_centroids(
        self,
        query: torch.Tensor,   # [B, H, S, D] full sequence, full heads (dense step)
        key: torch.Tensor,
        layer_idx: int,
        warmup_iters: int = 5,
    ):
        """Seed centroid cache during dense-attention steps.

        Called from the full-attention path (dense steps) to populate
        ``_centroid_cache`` before the first sparse step.  Only runs when
        the cache for *layer_idx* is empty, so each layer is warmed up
        exactly once.

        The K-Means operates on the heads that will be local in the uniform
        A2A layout (``self.rank * heads_per_rank`` …), matching what the
        sparse-path ``kmeans_adapter`` sees after the first all-to-all.
        """
        if layer_idx in self._centroid_cache:
            return  # already warmed up

        from svg.kmeans_utils import batch_kmeans_Euclid

        B, H_full, S, D = query.shape
        P = self.world_size
        hp = H_full // P                          # heads_per_rank

        # Select the same head slice that the uniform A2A would send here.
        q_loc = query[:, self.rank * hp:(self.rank + 1) * hp, :, :].contiguous()
        k_loc = key[:,   self.rank * hp:(self.rank + 1) * hp, :, :].contiguous()

        qlabels, qcentroids, qc_sizes, _ = batch_kmeans_Euclid(
            q_loc.reshape(B * hp, S, D),
            n_clusters=self.num_qc,
            max_iters=warmup_iters,
            init_centroids=None,
        )
        klabels, kcentroids, kc_sizes, _ = batch_kmeans_Euclid(
            k_loc.reshape(B * hp, S, D),
            n_clusters=self.num_kc,
            max_iters=warmup_iters,
            init_centroids=None,
        )
        self._centroid_cache[layer_idx] = (qcentroids.detach(), kcentroids.detach())

        # ── Warm up tile_burden CUDA kernels (ceil-div, outer product, masked sum).
        #     Without this the first sparse step pays a ~20s JIT compilation cost.
        qc_v = qc_sizes.view(B, hp, self.num_qc)
        kc_v = kc_sizes.view(B, hp, self.num_kc)
        dummy_map = torch.ones(B, hp, self.num_qc, self.num_kc,
                               dtype=torch.float, device=query.device)
        compute_per_head_burden(
            dummy_map, qc_v, kc_v,
            return_tile_burden=True, Br=self.tile_br, Bc=self.tile_bc,
        )

    def forward(
        self,
        query: torch.Tensor,   # [B, H, S, D] FULL sequence (NOT pre-sharded)
        key: torch.Tensor,
        value: torch.Tensor,
        layer_idx: int,
        timestep: torch.Tensor,
        kmeans_step_fn,
        identify_map_fn,
        block_sparse_fn,
        permute_fn,
        inv_permute_fn,
        scatter_mean_fn=None,
        is_ear: bool = False,
        is_full_attention: bool = False,
    ) -> Tuple[torch.Tensor, Dict]:
        B, H, S_full, D = query.shape
        P = self.world_size
        assert H == self.H
        assert S_full % P == 0, \
            f"Sequence length {S_full} not divisible by world_size {P}. Cannot scatter evenly."
        S_local = S_full // P
        heads_per_rank = H // P
        src_num_list = [heads_per_rank] * P

        # ================================================================
        # ⓪ Seq scatter: each rank keeps S/P of the sequence.
        #    The Wan pipeline runs FULL sequence on every rank (no model
        #    parallelism), so we must shard here before the Ulysses A2A.
        #    Restored by an all_gather at the end.
        # ================================================================
        q_shard = query[:, :, self.rank * S_local:(self.rank + 1) * S_local, :].contiguous()
        k_shard = key[:,   :, self.rank * S_local:(self.rank + 1) * S_local, :].contiguous()
        v_shard = value[:, :, self.rank * S_local:(self.rank + 1) * S_local, :].contiguous()

        # ================================================================
        # ① Uniform All-to-All: seq → head parallel
        # ================================================================
        t0 = time.time()
        if _V2_FUSION:
            q_u, k_u, v_u = _uniform_a2a_seq_to_head_fused(
                q_shard, k_shard, v_shard, self.cp_group
            )
        else:
            q_u = _uniform_a2a_seq_to_head(q_shard, self.cp_group)
            k_u = _uniform_a2a_seq_to_head(k_shard, self.cp_group)
            v_u = _uniform_a2a_seq_to_head(v_shard, self.cp_group)
        if query.is_cuda:
            torch.cuda.synchronize()
        a2a1_ms = (time.time() - t0) * 1000.0

        H_u = q_u.shape[1]           # = heads_per_rank
        S = q_u.shape[2]             # full sequence
        uniform_local_ids = list(range(self.rank * heads_per_rank,
                                        (self.rank + 1) * heads_per_rank))

        # ================================================================
        # ② Local K-Means + dynamic map (uniform layout)
        #    Warm-start from cached centroids when available (per-layer).
        # ================================================================
        t1 = time.time()
        init_centroids = self._centroid_cache.get(layer_idx, None)
        qlabels, qcentroids, qc_sizes, _, klabels, kcentroids, kc_sizes, _ = \
            kmeans_step_fn(q_u, k_u, layer_idx, init_centroids=init_centroids)
        # Cache centroids for next call (same layer, future step/branch).
        self._centroid_cache[layer_idx] = (qcentroids.detach(), kcentroids.detach())

        qc_sizes_v = qc_sizes.view(B, H_u, self.num_qc)
        kc_sizes_v = kc_sizes.view(B, H_u, self.num_kc)
        qcentroids_v = qcentroids.view(B, H_u, self.num_qc, D)
        kcentroids_v = kcentroids.view(B, H_u, self.num_kc, D)

        if is_ear:
            # EAR: dynamic_map is a placeholder here; estimate_map computed after
            # redistribution. For STATS we still need a burden proxy — use the
            # SAP-style identify_map on the uniform layout purely to measure burden.
            dynamic_map = identify_map_fn(
                qcentroids_v, kcentroids_v, qc_sizes_v, kc_sizes_v,
                self.top_p, self.min_kc_ratio,
            )
        else:
            dynamic_map = identify_map_fn(
                qcentroids_v, kcentroids_v, qc_sizes_v, kc_sizes_v,
                self.top_p, self.min_kc_ratio,
            )
        if query.is_cuda:
            torch.cuda.synchronize()
        kmeans_ms = (time.time() - t1) * 1000.0

        # ================================================================
        # ③ Stats + allocation (CURRENT step drives CURRENT step)
        #    TIMED — exposes the all_gather + DP solver overhead.
        # ================================================================
        t_stats = time.time()

        # Lazy tile_burden: only compute when using tile_adjusted metric.
        need_tile = (self.alloc_metric == "tile_adjusted")
        if need_tile:
            local_density, local_blocks, local_tile_burden = compute_per_head_burden(
                dynamic_map, qc_sizes_v, kc_sizes_v,
                return_tile_burden=True, Br=self.tile_br, Bc=self.tile_bc,
            )
        else:
            local_density, local_blocks = compute_per_head_burden(
                dynamic_map, qc_sizes_v, kc_sizes_v,
                return_tile_burden=False, Br=self.tile_br, Bc=self.tile_bc,
            )
            local_tile_burden = None

        local_ids_t = torch.tensor(uniform_local_ids, device=query.device)
        if _V2_FUSION:
            if need_tile:
                global_density, global_blocks, global_tile = all_gather_head_stats_fused(
                    local_density, local_blocks, local_ids_t, H, self.cp_group,
                    local_tile=local_tile_burden,
                )
            else:
                global_density, global_blocks = all_gather_head_stats_fused(
                    local_density, local_blocks, local_ids_t, H, self.cp_group,
                )
                global_tile = None
        else:
            global_density = all_gather_head_stats(local_density, local_ids_t, H, self.cp_group)
            global_blocks = all_gather_head_stats(local_blocks, local_ids_t, H, self.cp_group)
            if need_tile:
                global_tile = all_gather_head_stats(local_tile_burden, local_ids_t, H, self.cp_group)
            else:
                global_tile = None

        burden_sp = (1.0 - global_density).tolist()
        burden_blk = global_blocks.tolist()
        burden_tile = global_tile.tolist() if global_tile is not None else burden_blk

        # Lazy DP: only solve all 3 metrics every 10 steps (for logging).
        # Every step solves ONLY the active alloc_metric.
        log_this_step = (self.rank == 0 and self.step_count % 10 == 0)
        if self.alloc_metric == "sparsity":
            alloc_sp, num_sp = solve_head_allocation(burden_sp, P)
            idx_list, num_list = alloc_sp, num_sp
            if log_this_step:
                alloc_blk, num_blk = solve_head_allocation(burden_blk, P)
                alloc_tile, num_tile = solve_head_allocation(burden_tile, P)
        elif self.alloc_metric == "tile_adjusted":
            alloc_tile, num_tile = solve_head_allocation(burden_tile, P)
            idx_list, num_list = alloc_tile, num_tile
            if log_this_step:
                alloc_sp, num_sp = solve_head_allocation(burden_sp, P)
                alloc_blk, num_blk = solve_head_allocation(burden_blk, P)
        else:  # active_blocks
            alloc_blk, num_blk = solve_head_allocation(burden_blk, P)
            idx_list, num_list = alloc_blk, num_blk
            if log_this_step:
                alloc_sp, num_sp = solve_head_allocation(burden_sp, P)
                alloc_tile, num_tile = solve_head_allocation(burden_tile, P)

        if log_this_step:
            sp_loads = self._eval_loads(alloc_sp, num_sp, burden_tile)
            blk_loads = self._eval_loads(alloc_blk, num_blk, burden_tile)
            tile_loads = self._eval_loads(alloc_tile, num_tile, burden_tile)
            sp_imb = max(sp_loads) / (min(sp_loads) + 1e-8)
            blk_imb = max(blk_loads) / (min(blk_loads) + 1e-8)
            tile_imb = max(tile_loads) / (min(tile_loads) + 1e-8)
            print(
                f"[SU-v2][alloc] step={self.step_count} L={layer_idx} "
                f"metric={self.alloc_metric} | "
                f"sparsity: num={num_sp} imb={sp_imb:.3f}x | "
                f"blocks: num={num_blk} imb={blk_imb:.3f}x | "
                f"tile: num={num_tile} imb={tile_imb:.3f}x",
                flush=True,
            )

        if query.is_cuda:
            torch.cuda.synchronize()
        stats_ms = (time.time() - t_stats) * 1000.0

        # ================================================================
        # ④ Balanced All-to-All: redistribute WHOLE heads (QKV + metadata)
        #    QKV uses diff-only when safe (both ranks send >0 heads);
        #    falls back to full redistribute otherwise to avoid NCCL hangs.
        # ================================================================
        t2 = time.time()

        # Reshape labels to per-head view before redistribution.
        qlabels_v = qlabels.view(B, H_u, S)
        klabels_v = klabels.view(B, H_u, S)

        _use_diffonly = _diffonly_is_safe(idx_list, num_list, src_num_list)

        if _V2_FUSION:
            if _use_diffonly:
                # -- Diff-only QKV (1 fused all-to-all for moving heads only) --
                q_b, k_b, v_b = _balanced_head_redistribute_multi_diffonly(
                    [q_u, k_u, v_u],
                    self.cp_group, idx_list, num_list, src_num_list,
                )
            else:
                # -- Full QKV (safe fallback for asymmetric allocations) --
                q_b, k_b, v_b = _balanced_head_redistribute_multi(
                    [q_u, k_u, v_u],
                    self.cp_group, idx_list, num_list, src_num_list,
                )
            # -- Full metadata redistribution (small tensors) --
            meta_tensors = [qlabels_v, klabels_v, dynamic_map, qc_sizes_v, kc_sizes_v]
            if is_ear:
                meta_tensors.extend([qcentroids_v, kcentroids_v])
            meta_moved = _balanced_head_redistribute_multi(
                meta_tensors,
                self.cp_group, idx_list, num_list, src_num_list,
            )
            qlabels_b, klabels_b, dynmap_b, qc_sizes_b, kc_sizes_b = meta_moved[:5]
            if is_ear:
                qcent_b, kcent_b = meta_moved[5], meta_moved[6]
        else:
            if _use_diffonly:
                q_b = _balanced_head_redistribute_diffonly(q_u, self.cp_group, idx_list, num_list, src_num_list)
                k_b = _balanced_head_redistribute_diffonly(k_u, self.cp_group, idx_list, num_list, src_num_list)
                v_b = _balanced_head_redistribute_diffonly(v_u, self.cp_group, idx_list, num_list, src_num_list)
            else:
                q_b = _balanced_head_redistribute(q_u, self.cp_group, idx_list, num_list, src_num_list)
                k_b = _balanced_head_redistribute(k_u, self.cp_group, idx_list, num_list, src_num_list)
                v_b = _balanced_head_redistribute(v_u, self.cp_group, idx_list, num_list, src_num_list)
            qlabels_b = _redistribute_head_meta(qlabels_v, self.cp_group, idx_list, num_list, src_num_list)
            klabels_b = _redistribute_head_meta(klabels_v, self.cp_group, idx_list, num_list, src_num_list)
            dynmap_b = _redistribute_head_meta(dynamic_map, self.cp_group, idx_list, num_list, src_num_list)
            qc_sizes_b = _redistribute_head_meta(qc_sizes_v, self.cp_group, idx_list, num_list, src_num_list)
            kc_sizes_b = _redistribute_head_meta(kc_sizes_v, self.cp_group, idx_list, num_list, src_num_list)
            if is_ear:
                qcent_b = _redistribute_head_meta(qcentroids_v, self.cp_group, idx_list, num_list, src_num_list)
                kcent_b = _redistribute_head_meta(kcentroids_v, self.cp_group, idx_list, num_list, src_num_list)

        H_b = q_b.shape[1]  # balanced local head count
        # labels must match kmeans_step_fn's expected flat layout [B*H_b, S]
        qlabels_b_flat = qlabels_b.reshape(B * H_b, S).contiguous()
        klabels_b_flat = klabels_b.reshape(B * H_b, S).contiguous()

        if query.is_cuda:
            torch.cuda.synchronize()
        a2a2_ms = (time.time() - t2) * 1000.0

        # Permute (cheap) in balanced layout using moved labels — NO K-Means rerun.
        q_perm_b, q_sorted_idx_b = permute_fn(q_b, qlabels_b_flat, dim=2)
        k_perm_b, k_sorted_idx_b = permute_fn(k_b, klabels_b_flat, dim=2)
        v_perm_b, _ = permute_fn(v_b, klabels_b_flat, dim=2, sorted_indices=k_sorted_idx_b)

        # ================================================================
        # ⑤ Block-sparse attention (balanced layout) — TIMED
        # ================================================================
        t3 = time.time()
        if is_ear:
            from svg.kmeans_utils import identify_dynamic_map_estimated
            qc_sizes_bv = qc_sizes_b.view(B, H_b, self.num_qc)
            kc_sizes_bv = kc_sizes_b.view(B, H_b, self.num_kc)
            qcent_bv = qcent_b.view(B, H_b, self.num_qc, D)
            kcent_bv = kcent_b.view(B, H_b, self.num_kc, D)
            vcent_bv = scatter_mean_fn(
                v_perm_b.view(B, H_b, S, D),
                kc_sizes_bv,
            ).view(B, H_b, self.num_kc, D)
            estimate_map = identify_dynamic_map_estimated(
                q_perm_b, k_perm_b, v_perm_b, qc_sizes_bv, kc_sizes_bv,
                qcent_bv, kcent_bv, vcent_bv,
                top_p=self.top_p, gamma=1, min_kc_ratio=0.05,
            ).contiguous()
            output_perm = block_sparse_fn(
                q_perm_b, k_perm_b, v_perm_b, kcent_bv, vcent_bv,
                estimate_map, qc_sizes_bv, kc_sizes_bv, is_cpu=False,
            )
        else:
            output_perm = block_sparse_fn(
                q_perm_b, k_perm_b, v_perm_b,
                dynmap_b.view(B, H_b, self.num_qc, self.num_kc),
                qc_sizes_b.view(B, H_b, self.num_qc),
                kc_sizes_b.view(B, H_b, self.num_kc),
                is_cpu=False,
            )
        if query.is_cuda:
            torch.cuda.synchronize()
        compute_ms = (time.time() - t3) * 1000.0

        # ================================================================
        # ⑥ Inverse permute + Inverse Balanced A2A → seq-parallel
        # ================================================================
        attn = inv_permute_fn(output_perm, q_sorted_idx_b, dim=2)  # [B, H_b, S, D]

        t4 = time.time()
        output_shard = _balanced_a2a_head_to_seq(attn, self.cp_group, idx_list, num_list, H)
        # output_shard: [B, H, S_local, D] — one rank's sequence chunk

        # ⓿ All-gather to reconstruct FULL sequence (undo step ⓪'s scatter).
        gathered = [torch.empty_like(output_shard) for _ in range(P)]
        dist.all_gather(gathered, output_shard, group=self.cp_group)
        output = torch.cat(gathered, dim=2)  # [B, H, S_full, D]
        if query.is_cuda:
            torch.cuda.synchronize()
        a2a_rev_ms = (time.time() - t4) * 1000.0

        # ================================================================
        # Record
        # ================================================================
        timing = {
            'rank': self.rank,
            'step': self.step_count,
            'layer': layer_idx,
            'mode': 'v2_balanced',
            'a2a1_ms': a2a1_ms,
            'kmeans_ms': kmeans_ms,
            'stats_ms': stats_ms,
            'a2a2_ms': a2a2_ms,
            'compute_ms': compute_ms,
            'a2a_rev_ms': a2a_rev_ms,
            'total_ms': a2a1_ms + kmeans_ms + stats_ms + a2a2_ms + compute_ms + a2a_rev_ms,
            'local_heads': H_b,
            'avg_density': local_density.mean().item(),
            'total_blocks': int(local_blocks.sum().item()),
        }
        self.timing_records.append(timing)

        if self.rank == 0 and self.step_count % 10 == 0:
            print(
                f"[SU-v2] step={self.step_count:3d} L={layer_idx:2d} "
                f"heads={H_b:2d} a2a1={a2a1_ms:6.2f} kms={kmeans_ms:6.2f} "
                f"stats={stats_ms:6.2f} a2a2={a2a2_ms:6.2f} "
                f"comp={compute_ms:7.2f} rev={a2a_rev_ms:6.2f} (ms)",
                flush=True,
            )

        self.step_count += 1
        if output.device != query.device:
            output = output.to(query.device)
        return output, timing

    # ------------------------------------------------------------------
    def _eval_loads(self, idx_list, num_list, burden):
        loads = []
        start = 0
        for n in num_list:
            heads = idx_list[start:start + n]
            loads.append(sum(burden[h] for h in heads))
            start += n
        return loads

    def get_balanced_loads(self) -> Optional[Dict]:
        if not self.timing_records:
            return None
        import numpy as np
        by_step = {}
        for r in self.timing_records:
            by_step.setdefault(r['step'], {})[r['rank']] = r['compute_ms']
        latest = max(by_step.keys())
        per_rank = by_step[latest]
        times = list(per_rank.values())
        return {
            'step': latest,
            'per_rank_compute_ms': per_rank,
            'max_ms': max(times),
            'min_ms': min(times),
            'mean_ms': float(np.mean(times)),
            'imbalance_ratio': max(times) / (min(times) + 1e-8),
            'std_ms': float(np.std(times)),
        }

    def print_summary(self):
        import numpy as np
        recs = self.timing_records
        if not recs:
            print("[SU-v2] no timing records.")
            return
        comps = [r['compute_ms'] for r in recs]
        a2a1s = [r['a2a1_ms'] for r in recs]
        a2a2s = [r['a2a2_ms'] for r in recs]
        revs  = [r['a2a_rev_ms'] for r in recs]
        totals = [r['total_ms'] for r in recs]
        kms = [r['kmeans_ms'] for r in recs]
        stats = [r.get('stats_ms', 0.0) for r in recs]
        print(f"\n{'='*60}")
        print(f"[Sparse-Ulysses-V2] Timing Summary  (records={len(recs)})")
        print(f"  {'':>10} {'mean':>8} {'max':>8} {'min':>8}")
        print(f"  {'a2a1':>10} {np.mean(a2a1s):8.2f} {np.max(a2a1s):8.2f} {np.min(a2a1s):8.2f}  ms")
        print(f"  {'kmeans':>10} {np.mean(kms):8.2f} {np.max(kms):8.2f} {np.min(kms):8.2f}  ms")
        print(f"  {'stats':>10} {np.mean(stats):8.2f} {np.max(stats):8.2f} {np.min(stats):8.2f}  ms")
        print(f"  {'a2a2':>10} {np.mean(a2a2s):8.2f} {np.max(a2a2s):8.2f} {np.min(a2a2s):8.2f}  ms")
        print(f"  {'compute':>10} {np.mean(comps):8.2f} {np.max(comps):8.2f} {np.min(comps):8.2f}  ms")
        print(f"  {'rev':>10} {np.mean(revs):8.2f} {np.max(revs):8.2f} {np.min(revs):8.2f}  ms")
        print(f"  {'total':>10} {np.mean(totals):8.2f} {np.max(totals):8.2f} {np.min(totals):8.2f}  ms")
        loads = self.get_balanced_loads()
        if loads:
            print(f"\n  Last step (#{loads['step']}) per-rank compute:")
            for r, t in sorted(loads['per_rank_compute_ms'].items()):
                bar = '█' * int(t / (loads['max_ms'] + 1e-8) * 40)
                print(f"    Rank {r}: {t:8.2f}ms {bar}")
            print(f"  Imbalance: {loads['imbalance_ratio']:.3f}x  std: {loads['std_ms']:.2f}ms")
        print(f"{'='*60}\n")


def create_sparse_ulysses_v2_attention(
    cp_group,
    num_heads: int,
    head_dim: int,
    num_q_centroids: int = 50,
    num_k_centroids: int = 200,
    top_p: float = 0.9,
    min_kc_ratio: float = 0.0,
    alloc_metric: str = "active_blocks",
) -> SparseUlyssesV2Attention:
    return SparseUlyssesV2Attention(
        cp_group=cp_group,
        num_heads=num_heads,
        head_dim=head_dim,
        num_q_centroids=num_q_centroids,
        num_k_centroids=num_k_centroids,
        top_p=top_p,
        min_kc_ratio=min_kc_ratio,
        alloc_metric=alloc_metric,
    )
