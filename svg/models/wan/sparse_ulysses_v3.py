"""
Sparse Ulysses V3 — Unified Ulysses × Ring 2D Parallelism
===========================================================

Three-mode sparse attention with K-Means sequence parallelism:

    Mode "ulysses"  — Pure head-parallel (Ulysses All-to-All), same as V2.
    Mode "ring"     — Pure sequence-parallel (Ring P2P), like ring attention.
    Mode "hybrid"   — 2D mesh: Ulysses (head split) × Ring (sequence split).

Key innovations over V2:
  - K-Means runs in **sequence-parallel** mode (all-reduce centroids), so it
    works on scattered sequences without gathering first.
  - Ring attention provides full-context attention for long sequences.
  - Hybrid mode composes both: Ulysses reduces per-GPU head count, Ring
    handles long sequences within each head group.

Process-group topology (hybrid, P = U × R):
  - GPU grid:  [U ulysses groups] × [R ring groups]
  - Ulysses group (size R): GPUs that exchange heads via A2A.
  - Ring group (size U):     GPUs that exchange K/V around a ring.

Tensor format: [B, H, S, D] throughout (SVG convention).
"""

import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════════════════════════
# Ring Attention (inference-only, simplified)
# ═══════════════════════════════════════════════════════════════════════════════


# ── Stream cache (avoid creating streams every call) ──
_stream_cache = {}

def _get_stream(device, key="comp"):
    """Get or create a cached CUDA stream for *device*."""
    cache_key = (device.index, key)
    s = _stream_cache.get(cache_key)
    if s is None:
        s = torch.cuda.Stream(device=device)
        _stream_cache[cache_key] = s
    return s


def _prep_q_flat(q: torch.Tensor):
    """Pre-compute Q in FlashInfer layout [S, B*H, D] for reuse across ring steps.

    Returns ``(q_flat, meta)`` where *meta* bundles shape/dtype info needed
    later by ``_flash_attn_kv``.
    """
    B, H, Sq, D = q.shape
    q_fi = q if q.dtype in (torch.float16, torch.bfloat16) else q.half()
    q_flat = q_fi.reshape(B * H, Sq, D).transpose(0, 1).contiguous()
    return q_flat, (B, H, Sq, D, q.dtype)


def _flash_attn_kv(
    q_flat: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    meta: tuple,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Like ``_flash_attn_step`` but *q_flat* is pre-computed once per ring call.

    Saves ``(P-1)`` costly reshapes + contiguous copies of Q per ring-attention
    forward (the largest saving for long sequences / many GPUs).
    """
    B, H, Sq, D, q_dtype = meta
    Sk, Sv = k.shape[2], v.shape[2]

    try:
        import flashinfer

        k_fi = k if k.dtype in (torch.float16, torch.bfloat16) else k.half()
        v_fi = v if v.dtype in (torch.float16, torch.bfloat16) else v.half()
        k_flat = k_fi.reshape(B * H, Sk, D).transpose(0, 1).contiguous()
        v_flat = v_fi.reshape(B * H, Sv, D).transpose(0, 1).contiguous()

        o_flat, lse_flat = flashinfer.single_prefill_with_kv_cache(
            q_flat, k_flat, v_flat, causal=False, return_lse=True,
        )
        o = o_flat.transpose(0, 1).reshape(B, H, Sq, D).to(q_dtype)
        lse = lse_flat.transpose(0, 1).reshape(B, H, Sq)
        return o, lse

    except (ImportError, KeyError, RuntimeError):
        # SDPA fallback
        q_ = q_flat.transpose(0, 1).reshape(B, H, Sq, D)
        k_ = k.reshape(B * H, Sk, D)
        v_ = v.reshape(B * H, Sv, D)
        o_ = F.scaled_dot_product_attention(q_, k_, v_, scale=scale)
        o = o_.reshape(B, H, Sq, D)

        scores = torch.matmul(q_, k_.transpose(-2, -1)) * scale
        max_scores = scores.max(dim=-1, keepdim=True).values
        lse = max_scores.squeeze(-1) + torch.log(
            torch.exp(scores - max_scores).sum(dim=-1) + 1e-12
        )
        return o, lse


def _ring_neighbors(group: dist.ProcessGroup):
    """Return (send_to, recv_from) global ranks for a ring over `group`."""
    ranks = dist.get_process_group_ranks(group)
    world_size = len(ranks)
    my_rank = dist.get_rank(group)
    send_to = ranks[(my_rank + 1) % world_size]
    recv_from = ranks[(my_rank - 1) % world_size]
    return send_to, recv_from


def _ring_p2p_exchange(
    send_k: torch.Tensor,
    send_v: torch.Tensor,
    send_to: int,
    recv_from: int,
    group: dist.ProcessGroup,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Blocking P2P K/V exchange: send mine, receive from neighbour."""
    recv_k = torch.empty_like(send_k)
    recv_v = torch.empty_like(send_v)

    ops = [
        dist.P2POp(dist.isend, send_k, send_to, group),
        dist.P2POp(dist.isend, send_v, send_to, group),
        dist.P2POp(dist.irecv, recv_k, recv_from, group),
        dist.P2POp(dist.irecv, recv_v, recv_from, group),
    ]
    for req in dist.batch_isend_irecv(ops):
        req.wait()
    return recv_k, recv_v


# ═══════════════════════════════════════════════════════════════════════════════
# Sparse Communication Helpers (for ring sparse attention)
# ═══════════════════════════════════════════════════════════════════════════════


def _compute_k_needed_mask(
    qlabels: torch.Tensor,
    dynamic_map: torch.Tensor,
) -> torch.Tensor:
    """Compute per-head boolean mask of which K-clusters are needed.

    Vectorised: uses ``torch.bincount`` per (b,h) for Q-cluster presence,
    then max-reduce over dynamic_map.

    Args:
        qlabels:     [B*H, S_local]  int64 — Q-cluster assignments (local chunk)
        dynamic_map: [B, H, num_qc, num_kc]  bool — active (qc,kc) blocks

    Returns:
        needed_mask: [B, H, num_kc]  bool — K-clusters this GPU's Q needs
    """
    BH, S_local = qlabels.shape
    B = dynamic_map.shape[0]
    H = dynamic_map.shape[1]
    num_qc = dynamic_map.shape[2]
    num_kc = dynamic_map.shape[3]

    qlabels_2d = qlabels.reshape(B, H, S_local)  # [B, H, S_local]

    # ── Q-cluster presence: which Q-clusters have ≥1 token per (b,h) ──
    # bincount per (b,h): [B*H, num_qc]
    flat_labels = qlabels_2d.reshape(B * H, S_local)  # [B*H, S_local]
    # Shift by bh offset for batched bincount
    offsets = (torch.arange(B * H, device=qlabels.device) * num_qc).unsqueeze(1)  # [B*H, 1]
    shifted = flat_labels + offsets  # [B*H, S_local]
    counts_flat = torch.bincount(shifted.reshape(-1), minlength=B * H * num_qc)
    counts = counts_flat.reshape(B, H, num_qc)  # [B, H, num_qc]
    qc_present = counts > 0  # [B, H, num_qc]

    # ── Union over needed K-clusters (pure bool, no float conversion) ──
    # qc_present[b,h,qc]=True → needed_mask[b,h,:] |= dynamic_map[b,h,qc,:]
    needed_mask = (qc_present.unsqueeze(-1) & dynamic_map).any(dim=2)  # [B, H, num_kc]
    return needed_mask


def _ring_exchange_sized(
    send_tensors: List[torch.Tensor],
    recv_shapes: List[Tuple[int, ...]],
    send_to: int,
    recv_from: int,
    group: dist.ProcessGroup,
) -> List[torch.Tensor]:
    """Variable-length P2P exchange: send tensors, receive tensors of known shapes.

    Each send tensor must be contiguous.  Receive buffers are allocated to the
    exact sizes given in ``recv_shapes``.  Adapted from the pattern in
    ``svg/parallel/ring_sparse_cp_attention.py``.

    Args:
        send_tensors: list of contiguous tensors to send.
        recv_shapes:  list of shapes (1:1 with send_tensors) for receive buffers.
        send_to, recv_from: global ranks (see ``_ring_neighbors``).
        group: NCCL process group.

    Returns:
        recv_tensors: list of received tensors in same order as ``recv_shapes``.
    """
    send_tensors = [t.contiguous() for t in send_tensors]
    recv_tensors = [
        torch.empty(shape, dtype=t.dtype, device=t.device)
        for t, shape in zip(send_tensors, recv_shapes)
    ]
    ops = []
    for s in send_tensors:
        ops.append(dist.P2POp(dist.isend, s, send_to, group))
    for r in recv_tensors:
        ops.append(dist.P2POp(dist.irecv, r, recv_from, group))
    for req in dist.batch_isend_irecv(ops):
        req.wait()
    return recv_tensors


def _ring_build_union(
    local_mask: torch.Tensor,
    world_size: int,
    send_to: int,
    recv_from: int,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    """OR-reduce masks across the ring via bidirectional P2P.

    Masks are exchanged in **both** directions simultaneously, so the global
    union is known after ⌈(P−1)/2⌉ hops instead of P−1.

    ======== ======== ==========
       P      before     after
    ======== ======== ==========
       2        1         1
       4        3         2  (−33%)
       8        7         4  (−43%)
    ======== ======== ==========

    Args:
        local_mask: [B, H, num_kc] bool — this GPU's needed K-clusters.
        world_size: number of GPUs in the ring.
        send_to, recv_from: ring neighbour ranks (send_to = (rank+1)%P,
                            recv_from = (rank-1)%P).
        group: NCCL process group.

    Returns:
        union_mask: [B, H, num_kc] bool — identical on all GPUs.
    """
    if world_size <= 1:
        return local_mask.clone()

    acc = local_mask.to(torch.uint8).contiguous()
    # Forward:  send to (rank+1)%P, recv from (rank-1)%P
    # Backward: send to (rank-1)%P, recv from (rank+1)%P
    cur_fwd = acc.clone()
    cur_bwd = acc.clone()

    n_hops = (world_size - 1 + 1) // 2  # ceil((P-1)/2)

    for _ in range(n_hops):
        recv_fwd = torch.empty_like(cur_fwd)
        recv_bwd = torch.empty_like(cur_bwd)
        ops = [
            dist.P2POp(dist.isend, cur_fwd.contiguous(), send_to, group),
            dist.P2POp(dist.irecv, recv_fwd, recv_from, group),
            dist.P2POp(dist.isend, cur_bwd.contiguous(), recv_from, group),
            dist.P2POp(dist.irecv, recv_bwd, send_to, group),
        ]
        for req in dist.batch_isend_irecv(ops):
            req.wait()
        cur_fwd = recv_fwd
        cur_bwd = recv_bwd
        acc |= cur_fwd
        acc |= cur_bwd

    return acc.bool()


# ═══════════════════════════════════════════════════════════════════════
# Optimized helpers — replace P2P ring with all_gather for nano-tensors
# ═══════════════════════════════════════════════════════════════════════


def _all_gather_needed_masks(
    needed_mask: torch.Tensor,
    cp_group: dist.ProcessGroup,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """All-gather needed_masks from all ranks → compute global union.

    Replaces ``_ring_build_union`` with a **single** all_gather (~1 KB total
    for B=1, H=32, num_kc=200).  For tiny tensors, NCCL all_gather (tree /
    ring algorithm, O(log P) latency) is faster than P−1 sequential P2P hops.

    Args:
        needed_mask: [B, H, num_kc]  bool — this rank's needed K-clusters.
        cp_group:    NCCL process group.

    Returns:
        union_mask: [B, H, num_kc]       bool — global union (all ranks equal).
        all_masks:  [P, B, H, num_kc]    bool — raw masks (exposed for
                     metadata fusion — caller may reuse the gathered buffer).
    """
    P = dist.get_world_size(cp_group) if cp_group is not None else 1
    if P <= 1:
        return needed_mask.clone(), needed_mask.unsqueeze(0)

    mask_uint8 = needed_mask.to(torch.uint8).contiguous()
    mask_list = [torch.zeros_like(mask_uint8) for _ in range(P)]
    dist.all_gather(mask_list, mask_uint8, group=cp_group)
    all_masks = torch.stack([m.bool() for m in mask_list], dim=0)  # [P, B, H, num_kc]
    union_mask = all_masks.any(dim=0)  # [B, H, num_kc]
    return union_mask, all_masks


def _pack_ring_metadata(
    rows: int, bh_counts: torch.Tensor, device: torch.device,
) -> torch.Tensor:
    """Pack rows + bh_counts into a flat 1-D int64 tensor for a single all_gather.

    Returns ``[1 + B*H]`` tensor: ``[rows, bh_counts_flat...]``.
    """
    row_t = torch.tensor([rows], dtype=torch.int64, device=device)
    bh_flat = bh_counts.reshape(-1).to(torch.int64)
    return torch.cat([row_t, bh_flat])


def _unpack_ring_metadata(
    meta_list: list, B: int, H: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unpack all_gathered metadata lists → rows_per_rank, bh_counts_all.

    Args:
        meta_list: list of P tensors, each [1 + B*H] int64.
        B, H:      batch size, num heads.

    Returns:
        rows_per_rank:  [P] int64
        bh_counts_all:  [P, B, H] int64
    """
    stacked = torch.stack(meta_list)  # [P, 1 + B*H]
    rows_per_rank = stacked[:, 0]  # [P]
    bh_counts_all = stacked[:, 1:].reshape(len(meta_list), B, H)  # [P, B, H]
    return rows_per_rank, bh_counts_all


def _pack_kv_sparse(
    k: torch.Tensor,
    v: torch.Tensor,
    klabels_flat: torch.Tensor,
    union_mask: torch.Tensor,
):
    """Pack K/V into sparse packets containing only union-cluster tokens.

    Vectorised: uses ``torch.gather`` + ``torch.sort`` — no per-head Python loops.

    Returns:
        k_packed:   [rows, D]  packed K rows (bh-ordered)
        v_packed:   [rows, D]  packed V rows
        bh_counts:  [B, H]     int64 — num rows per (batch, head) group
        rows:       int         total rows
    """
    B, H, S_local, D = k.shape
    device = k.device

    klabels_2d = klabels_flat.view(B, H, S_local)  # [B, H, S_local]

    # ── ① Vectorised keep mask: gather union_mask values per token ──
    # union_mask: [B, H, num_kc], klabels_2d: [B, H, S_local] (int64 indices)
    # torch.gather along dim=2 → [B, H, S_local]
    keep = torch.gather(union_mask, 2, klabels_2d)  # [B, H, S_local] bool

    bh_counts = keep.sum(dim=-1)  # [B, H] int64
    rows = int(keep.sum().item())

    if rows == 0:
        k_packed = torch.zeros(1, D, dtype=k.dtype, device=device)
        v_packed = torch.zeros(1, D, dtype=v.dtype, device=device)
        return k_packed, v_packed, bh_counts, 0

    # ── ② Get (b,h,s) triples of kept tokens ──
    # torch.where on C-contiguous tensor traverses in row-major (C) order,
    # so (sb, sh, ss) is already bh-contiguous — no sort needed.
    sb, sh, ss = torch.where(keep)  # each [rows], already bh-ordered

    # ── ③ Gather rows into flat packed tensor ──
    # Use int32 for the index tensor to halve its memory footprint
    # (rows×D×4 bytes instead of rows×D×8).
    lin_idx = (sb.unsqueeze(-1).to(torch.int32) * (H * S_local * D) +
               sh.unsqueeze(-1).to(torch.int32) * (S_local * D) +
               ss.unsqueeze(-1).to(torch.int32) * D +
               torch.arange(D, dtype=torch.int32, device=device))  # [rows, D]
    k_packed = k.reshape(-1)[lin_idx].contiguous()
    v_packed = v.reshape(-1)[lin_idx].contiguous()

    return k_packed, v_packed, bh_counts, rows


def _flash_attn_step(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute attention with FlashInfer, returning (output, lse).

    q, k, v: [B, H, S_local, D]
    Returns: output [B, H, S_local, D], lse [B, H, S_local]
    """
    B, H, Sq, D = q.shape
    Sk = k.shape[2]
    Sv = v.shape[2]

    try:
        import flashinfer

        # FlashInfer requires float16/bfloat16; cast if needed
        q_fi = q if q.dtype in (torch.float16, torch.bfloat16) else q.half()
        k_fi = k if k.dtype in (torch.float16, torch.bfloat16) else k.half()
        v_fi = v if v.dtype in (torch.float16, torch.bfloat16) else v.half()

        q_flat = q_fi.reshape(B * H, Sq, D).transpose(0, 1).contiguous()
        k_flat = k_fi.reshape(B * H, Sk, D).transpose(0, 1).contiguous()
        v_flat = v_fi.reshape(B * H, Sv, D).transpose(0, 1).contiguous()

        o_flat, lse_flat = flashinfer.single_prefill_with_kv_cache(
            q_flat, k_flat, v_flat, causal=False, return_lse=True,
        )
        o = o_flat.transpose(0, 1).reshape(B, H, Sq, D).to(q.dtype)
        lse = lse_flat.transpose(0, 1).reshape(B, H, Sq)
        return o, lse

    except (ImportError, KeyError, RuntimeError):
        # PyTorch SDPA fallback (flashinfer not installed, unsupported dtype, etc.)
        q_ = q.reshape(B * H, Sq, D)
        k_ = k.reshape(B * H, Sk, D)
        v_ = v.reshape(B * H, Sv, D)
        o_ = F.scaled_dot_product_attention(q_, k_, v_, scale=scale)
        o = o_.reshape(B, H, Sq, D)

        # Approximate LSE for merge (exact for SDPA, close enough)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        max_scores = scores.max(dim=-1, keepdim=True).values
        lse = max_scores.squeeze(-1) + torch.log(
            torch.exp(scores - max_scores).sum(dim=-1) + 1e-12
        )
        return o, lse


@torch.no_grad()
def ring_all_gather_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cp_group: dist.ProcessGroup,
    scale: float = None,
) -> torch.Tensor:
    """Ring attention — all_gather variant (simplest, highest memory).

    Each GPU all_gathers K/V from all peers, assembling full [B,H,S,D].
    Then a single FlashInfer call computes full attention locally.

    Simpler than P2P rotation — no online-softmax merge needed — but uses
    P× more K/V memory.
    """
    B, H, S_local, D = q.shape
    P = dist.get_world_size(cp_group) if cp_group is not None else 1

    if P <= 1:
        if scale is None:
            scale = D ** -0.5
        o, _ = _flash_attn_step(q, k, v, scale)
        return o

    if scale is None:
        scale = D ** -0.5

    # All-gather K and V into full sequence
    k_list = [torch.empty_like(k) for _ in range(P)]
    v_list = [torch.empty_like(v) for _ in range(P)]
    dist.all_gather(k_list, k.contiguous(), group=cp_group)
    dist.all_gather(v_list, v.contiguous(), group=cp_group)
    k_full = torch.cat(k_list, dim=2)  # [B, H, S, D]
    v_full = torch.cat(v_list, dim=2)  # [B, H, S, D]

    # Single full-attention call (no merge loop needed)
    o, _ = _flash_attn_step(q, k_full, v_full, scale)
    return o


@torch.no_grad()
def ring_p2p_sequential_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cp_group: dist.ProcessGroup,
    scale: float = None,
) -> torch.Tensor:
    """Ring attention — chunked P2P K/V rotation, no communication overlap.

    Each GPU holds a sequence chunk [B, H, S/P, D].  K/V blocks are rotated
    around a ring; at each step the current K/V are used to compute partial
    attention, merged via online softmax (LSE accumulation).

    Communication and computation are serial: compute→exchange→compute→...

    Mathematically equivalent to single-GPU full attention on the concatenated
    sequence — no approximations.
    """
    B, H, S_local, D = q.shape
    P = dist.get_world_size(cp_group) if cp_group is not None else 1

    if P <= 1:
        if scale is None:
            scale = D ** -0.5
        o, _ = _flash_attn_step(q, k, v, scale)
        return o

    if scale is None:
        scale = D ** -0.5

    # Pre-compute Q in FlashInfer layout once (same Q every ring step)
    q_flat, q_meta = _prep_q_flat(q)

    send_to, recv_from = _ring_neighbors(cp_group)

    # Online-softmax accumulators (float32 for precision)
    acc = torch.zeros(B, H, S_local, D, dtype=torch.float32, device=q.device)
    m_run = torch.full((B, H, S_local), float("-inf"), dtype=torch.float32, device=q.device)
    l_run = torch.zeros((B, H, S_local), dtype=torch.float32, device=q.device)

    cur_k, cur_v = k.contiguous(), v.contiguous()

    for step in range(P):
        # Compute attention with current K, V block
        o_step, lse_step = _flash_attn_kv(q_flat, cur_k, cur_v, scale, q_meta)

        # Fix NaNs from empty rows
        lse_step = torch.nan_to_num(lse_step, nan=float("-inf"))
        o_step = torch.nan_to_num(o_step, nan=0.0)

        # Online-softmax merge
        m_new = torch.maximum(m_run, lse_step)
        alpha = torch.exp(m_run - m_new)
        beta = torch.exp(lse_step - m_new)
        alpha = torch.nan_to_num(alpha, nan=0.0)
        beta = torch.nan_to_num(beta, nan=0.0)

        l_run = l_run * alpha + beta
        acc = acc * alpha.unsqueeze(-1) + o_step.to(torch.float32) * beta.unsqueeze(-1)
        m_run = m_new

        # Exchange K/V for next step (serial — blocks until recv completes)
        if step < P - 1:
            cur_k, cur_v = _ring_p2p_exchange(cur_k, cur_v, send_to, recv_from, cp_group)

    # Normalize
    l_safe = torch.where(l_run == 0.0, torch.ones_like(l_run), l_run)
    output = (acc / l_safe.unsqueeze(-1)).to(q.dtype)
    return output


@torch.no_grad()
def ring_p2p_overlap_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cp_group: dist.ProcessGroup,
    scale: float = None,
) -> torch.Tensor:
    """Ring attention — chunked P2P K/V rotation with CUDA-stream overlap.

    Uses two CUDA streams to pipeline communication behind computation:
      stream_comp:  FlashInfer attention + online-softmax merge
      stream_comm:  P2P K/V exchange (P2P copies + NCCL)

    Timeline (P=4, after April-2026 fix — event-gated, not stream-gated):
      stream_comm:  [──exch#0──]              [──exch#1──]              [──exch#2──]
      stream_comp:     [──attn(K0)──]  [──attn(K1)──]  [──attn(K2)──]  [──attn(K3)──]

    Each exchange *N* is launched after attention *N*'s compute is enqueued,
    overlaps with attention *N+1* on the other stream, and is gated by a
    dedicated CUDA event (not a whole-stream wait).  Only *prefetch* exchange
    #0 runs during attention step 0 (which uses local K/V so no wait).

    Mathematically identical to ``ring_p2p_sequential_attention``.
    """
    B, H, S_local, D = q.shape
    P = dist.get_world_size(cp_group) if cp_group is not None else 1

    if P <= 1:
        if scale is None:
            scale = D ** -0.5
        o, _ = _flash_attn_step(q, k, v, scale)
        return o

    if scale is None:
        scale = D ** -0.5

    # Pre-compute Q in FlashInfer layout once (same Q every ring step)
    q_flat, q_meta = _prep_q_flat(q)

    send_to, recv_from = _ring_neighbors(cp_group)

    # Cached streams — avoid creating new streams every call
    stream_comp = _get_stream(q.device, "comp")
    stream_comm = _get_stream(q.device, "comm")

    # Online-softmax accumulators (float32 for precision)
    acc = torch.zeros(B, H, S_local, D, dtype=torch.float32, device=q.device)
    m_run = torch.full((B, H, S_local), float("-inf"), dtype=torch.float32, device=q.device)
    l_run = torch.zeros((B, H, S_local), dtype=torch.float32, device=q.device)

    # Double-buffer: cur = active K/V for this step, next = staging for recv
    cur_k, cur_v = k.contiguous(), v.contiguous()
    next_k = torch.empty_like(cur_k)
    next_v = torch.empty_like(cur_v)

    # ── Prefetch: exchange #0 → next_{k,v} receives neighbour's K/V ──
    # This runs concurrently with attention step 0 (which uses local K/V).
    with torch.cuda.stream(stream_comm):
        ops = [
            dist.P2POp(dist.isend, cur_k, send_to, cp_group),
            dist.P2POp(dist.isend, cur_v, send_to, cp_group),
            dist.P2POp(dist.irecv, next_k, recv_from, cp_group),
            dist.P2POp(dist.irecv, next_v, recv_from, cp_group),
        ]
        dist.batch_isend_irecv(ops)
    # Event tracks ONLY exchange #0 completion (not later exchanges on stream_comm)
    exch_done = torch.cuda.Event()
    exch_done.record(stream_comm)

    for step in range(P):
        if step > 0:
            # Wait ONLY for the specific exchange that produced next_{k,v}
            # (not for the entire stream_comm, which may have later exchanges too)
            exch_done.wait(stream_comp)
            # Swap double buffers: received K/V → current, old current → staging
            cur_k, next_k = next_k, cur_k
            cur_v, next_v = next_v, cur_v

        # Compute attention on stream_comp (may overlap with exchange on stream_comm)
        with torch.cuda.stream(stream_comp):
            o_step, lse_step = _flash_attn_kv(q_flat, cur_k, cur_v, scale, q_meta)

            lse_step = torch.nan_to_num(lse_step, nan=float("-inf"))
            o_step = torch.nan_to_num(o_step, nan=0.0)

            # Online-softmax merge
            m_new = torch.maximum(m_run, lse_step)
            alpha = torch.exp(m_run - m_new)
            beta = torch.exp(lse_step - m_new)
            alpha = torch.nan_to_num(alpha, nan=0.0)
            beta = torch.nan_to_num(beta, nan=0.0)

            l_run = l_run * alpha + beta
            acc = acc * alpha.unsqueeze(-1) + o_step.to(torch.float32) * beta.unsqueeze(-1)
            m_run = m_new

        # Launch next exchange — AFTER the swap above, so it targets next_{k,v}
        # (= old cur, safe to overwrite). Overlaps with the NEXT step's attn.
        # Must be step > 0 (at least 1 prefetch exchange done) and
        # step < P-1 (need P-1 total exchanges; prefetch covers one).
        if step > 0 and step < P - 1:
            with torch.cuda.stream(stream_comm):
                ops = [
                    dist.P2POp(dist.isend, cur_k, send_to, cp_group),
                    dist.P2POp(dist.isend, cur_v, send_to, cp_group),
                    dist.P2POp(dist.irecv, next_k, recv_from, cp_group),
                    dist.P2POp(dist.irecv, next_v, recv_from, cp_group),
                ]
                dist.batch_isend_irecv(ops)
            exch_done = torch.cuda.Event()
            exch_done.record(stream_comm)

    # Wait for all streams to complete
    torch.cuda.current_stream(q.device).wait_stream(stream_comp)

    # Normalize
    l_safe = torch.where(l_run == 0.0, torch.ones_like(l_run), l_run)
    output = (acc / l_safe.unsqueeze(-1)).to(q.dtype)
    return output


# ═══════════════════════════════════════════════════════════════════════════════
# Ring Sparse Attention — union-mask filtered communication
# ═══════════════════════════════════════════════════════════════════════════════


@torch.no_grad()
def ring_p2p_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qlabels: torch.Tensor,
    klabels: torch.Tensor,
    dynamic_map: torch.Tensor,
    cp_group: dist.ProcessGroup,
    scale: float = None,
) -> torch.Tensor:
    """Ring attention with sparse K/V payload — sequential (no overlap).

    Each GPU only sends K/V tokens belonging to K-clusters in the **global union**
    of needed clusters (OR of every rank's demand mask).  The union is computed
    via a single all_gather of the tiny needed_masks (replaces P−1 P2P hops).

    At each ring step the received sparse packet is unpacked, attention is
    computed via FlashInfer, and results are merged with online-softmax.

    Communication summary (P GPUs):
      ① all_gather needed_masks (~1 KB) → union         (1 call)
      ② pack K/V (local)
      ③ all_gather metadata (~0.3 KB) → receive sizes   (1 call)
      ④ P2P ring of sparse K/V packets                  (P−1 calls)
      Total: P+1  (vs 2P−1 before optimization)

    Args:
        q, k, v:      [B, H, S_local, D]  seq-parallel chunks
        qlabels:       [B*H, S_local]  int64 — Q-cluster assignments
        klabels:       [B*H, S_local]  int64 — K-cluster assignments
        dynamic_map:   [B, H, num_qc, num_kc]  bool — active (qc,kc) blocks
        cp_group:      ring process group
        scale:         attention scale (default: 1/sqrt(D))

    Returns:
        output: [B, H, S_local, D]  attention result for local q
    """
    B, H, S_local, D = q.shape
    P = dist.get_world_size(cp_group) if cp_group is not None else 1

    if P <= 1:
        if scale is None:
            scale = D ** -0.5
        o, _ = _flash_attn_step(q, k, v, scale)
        return o

    if scale is None:
        scale = D ** -0.5

    send_to, recv_from = _ring_neighbors(cp_group)
    num_kc = dynamic_map.shape[3]

    # ── ① Compute local K-cluster demand mask ──
    needed_mask = _compute_k_needed_mask(qlabels, dynamic_map)  # [B, H, num_kc]

    # ── ② Build global union mask via P2P ring OR-reduce (P−1 hops) ──
    union_mask = _ring_build_union(needed_mask, P, send_to, recv_from, cp_group)

    # ── ③ Pack local K/V into sparse packet ──
    k_packed, v_packed, bh_counts_local, rows = _pack_kv_sparse(k, v, klabels, union_mask)

    # ── ④ All-gather per-rank metadata (rows + bh_counts) — tiny (~300 B) ──
    meta = _pack_ring_metadata(rows, bh_counts_local, q.device)
    meta_all = [torch.zeros_like(meta) for _ in range(P)]
    dist.all_gather(meta_all, meta, group=cp_group)
    rows_per_rank, bh_counts_all = _unpack_ring_metadata(meta_all, B, H)

    # ── ⑤ Pre-compute Q in FlashInfer layout ──
    q_flat, q_meta = _prep_q_flat(q)
    my_rank = dist.get_rank(cp_group)

    # ── ⑥ Online-softmax accumulators ──
    acc = torch.zeros(B, H, S_local, D, dtype=torch.float32, device=q.device)
    m_run = torch.full((B, H, S_local), float("-inf"), dtype=torch.float32, device=q.device)
    l_run = torch.zeros((B, H, S_local), dtype=torch.float32, device=q.device)

    # Current packet: start with our own (source = my_rank)
    cur_src = my_rank
    cur_counts = bh_counts_all[cur_src]

    # Pull row counts to Python once — avoids GPU→CPU syncs inside the ring loop.
    rows_list = rows_per_rank.tolist()

    for step in range(P):
        # ── Unpack via per-head counts (no slot needed) ──
        cur_k, cur_v = _unpack_packet_by_counts(k_packed, v_packed, cur_counts, B, H, D)

        # ── Compute attention (all union-filtered tokens) ──
        o_step, lse_step = _flash_attn_kv(q_flat, cur_k, cur_v, scale, q_meta)

        lse_step = torch.nan_to_num(lse_step, nan=float("-inf"))
        o_step = torch.nan_to_num(o_step, nan=0.0)

        # ── Online-softmax merge ──
        m_new = torch.maximum(m_run, lse_step)
        alpha = torch.exp(m_run - m_new)
        beta = torch.exp(lse_step - m_new)
        alpha = torch.nan_to_num(alpha, nan=0.0)
        beta = torch.nan_to_num(beta, nan=0.0)

        l_run = l_run * alpha + beta
        acc = acc * alpha.unsqueeze(-1) + o_step.to(torch.float32) * beta.unsqueeze(-1)
        m_run = m_new

        # ── Exchange sparse packet for next step ──
        if step < P - 1:
            nxt_src = (my_rank - (step + 1)) % P
            nxt_rows = max(rows_list[nxt_src], 1)
            k_packed, v_packed = _ring_exchange_sized(
                [k_packed, v_packed],
                [(nxt_rows, D), (nxt_rows, D)],
                send_to, recv_from, cp_group,
            )
            cur_src = nxt_src
            cur_counts = bh_counts_all[cur_src]

    # ── Normalize ──
    l_safe = torch.where(l_run == 0.0, torch.ones_like(l_run), l_run)
    output = (acc / l_safe.unsqueeze(-1)).to(q.dtype)
    return output


def _unpack_packet_by_counts(
    k_packed: torch.Tensor,
    v_packed: torch.Tensor,
    bh_counts: torch.Tensor,
    B: int, H: int, D: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unpack a flat sparse packet [rows, D] into [B, H, max_n, D] using per-head counts.

    The flat packet is ordered by (b, h) groups.  Uses pre-computed offset
    table for O(1) slicing; Python loop only over B*H ≤ 32 (negligible).

    Returns:
        k_out, v_out: [B, H, max_n, D] padded tensors
    """
    max_n = int(bh_counts.max().item())
    max_n = max(max_n, 1)

    k_out = torch.zeros(B, H, max_n, D, dtype=k_packed.dtype, device=k_packed.device)
    v_out = torch.zeros(B, H, max_n, D, dtype=v_packed.dtype, device=k_packed.device)

    # Pre-compute offsets: cumsum along flattened (b,h)
    offsets = torch.zeros(B * H, dtype=torch.int64, device=bh_counts.device)
    flat_counts = bh_counts.reshape(-1)
    if B * H > 1:
        offsets[1:] = torch.cumsum(flat_counts[:-1], 0)

    # Pull to Python once — avoids B*H GPU→CPU syncs inside the loop.
    counts_list = flat_counts.tolist()
    offsets_list = offsets.tolist()

    for idx in range(B * H):
        n = counts_list[idx]
        if n > 0:
            off = offsets_list[idx]
            b, h = divmod(idx, H)
            k_out[b, h, :n] = k_packed[off:off + n]
            v_out[b, h, :n] = v_packed[off:off + n]

    return k_out, v_out


@torch.no_grad()
def ring_p2p_overlap_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qlabels: torch.Tensor,
    klabels: torch.Tensor,
    dynamic_map: torch.Tensor,
    cp_group: dist.ProcessGroup,
    scale: float = None,
) -> torch.Tensor:
    """Ring sparse attention with CUDA-stream overlap.

    Same sparsity logic as ``ring_p2p_sparse_attention`` but pipelines the
    sparse-packet P2P exchange behind the FlashInfer attention call using two
    CUDA streams.  Double-buffered sparse packets.

    Timeline (P=4):
      stream_comm:  [──sparse exch#0──]           [──exch#1──]           [──exch#2──]
      stream_comp:     [──attn(pkt0)──]  [──attn(pkt1)──]  [──attn(pkt2)──]  [──attn(pkt3)──]
    """
    B, H, S_local, D = q.shape
    P = dist.get_world_size(cp_group) if cp_group is not None else 1

    if P <= 1:
        if scale is None:
            scale = D ** -0.5
        o, _ = _flash_attn_step(q, k, v, scale)
        return o

    if scale is None:
        scale = D ** -0.5

    my_rank = dist.get_rank(cp_group)
    send_to, recv_from = _ring_neighbors(cp_group)

    # ── Cached streams ──
    stream_comp = _get_stream(q.device, "comp")
    stream_comm = _get_stream(q.device, "comm")

    # ── ① Compute needed mask, build global union ──
    needed_mask = _compute_k_needed_mask(qlabels, dynamic_map)  # [B, H, num_kc]
    union_mask = _ring_build_union(needed_mask, P, send_to, recv_from, cp_group)

    # ── ② Pack local K/V ──
    k_packed, v_packed, bh_counts_local, my_rows = _pack_kv_sparse(k, v, klabels, union_mask)

    # ── ③ All-gather per-rank metadata (rows + bh_counts) — tiny (~300 B) ──
    meta = _pack_ring_metadata(my_rows, bh_counts_local, q.device)
    meta_all = [torch.zeros_like(meta) for _ in range(P)]
    dist.all_gather(meta_all, meta, group=cp_group)
    rows_per_rank, bh_counts_all = _unpack_ring_metadata(meta_all, B, H)

    # ── ④ Pre-compute Q in FlashInfer layout ──
    q_flat, q_meta = _prep_q_flat(q)

    # Pull row counts to Python once — avoids GPU→CPU syncs inside the ring loop.
    rows_list = rows_per_rank.tolist()

    # ── ⑤ Double-buffer for sparse packets ──
    cur_k, cur_v = k_packed.contiguous(), v_packed.contiguous()
    cur_src = my_rank
    cur_counts = bh_counts_all[cur_src]

    # ── ⑥ Prefetch: exchange #0 → next_{k,v} ──
    nxt_src = (my_rank - 1) % P
    nxt_rows = max(rows_list[nxt_src], 1)
    with torch.cuda.stream(stream_comm):
        next_k, next_v = _ring_exchange_sized(
            [cur_k, cur_v],
            [(nxt_rows, D), (nxt_rows, D)],
            send_to, recv_from, cp_group,
        )
    exch_done = torch.cuda.Event()
    exch_done.record(stream_comm)

    # ── ⑦ Online-softmax accumulators ──
    acc = torch.zeros(B, H, S_local, D, dtype=torch.float32, device=q.device)
    m_run = torch.full((B, H, S_local), float("-inf"), dtype=torch.float32, device=q.device)
    l_run = torch.zeros((B, H, S_local), dtype=torch.float32, device=q.device)

    for step in range(P):
        if step > 0:
            exch_done.wait(stream_comp)
            cur_k, next_k = next_k, cur_k
            cur_v, next_v = next_v, cur_v
            cur_src = (my_rank - step) % P
            cur_counts = bh_counts_all[cur_src]

        # Unpack and compute attention on stream_comp
        with torch.cuda.stream(stream_comp):
            step_k, step_v = _unpack_packet_by_counts(cur_k, cur_v, cur_counts, B, H, D)
            o_step, lse_step = _flash_attn_kv(q_flat, step_k, step_v, scale, q_meta)

            lse_step = torch.nan_to_num(lse_step, nan=float("-inf"))
            o_step = torch.nan_to_num(o_step, nan=0.0)

            m_new = torch.maximum(m_run, lse_step)
            alpha = torch.exp(m_run - m_new)
            beta = torch.exp(lse_step - m_new)
            alpha = torch.nan_to_num(alpha, nan=0.0)
            beta = torch.nan_to_num(beta, nan=0.0)

            l_run = l_run * alpha + beta
            acc = acc * alpha.unsqueeze(-1) + o_step.to(torch.float32) * beta.unsqueeze(-1)
            m_run = m_new

        # Launch next exchange on stream_comm
        if step > 0 and step < P - 1:
            nxt_src = (my_rank - (step + 1)) % P
            nxt_rows2 = max(rows_list[nxt_src], 1)
            with torch.cuda.stream(stream_comm):
                next_k, next_v = _ring_exchange_sized(
                    [cur_k, cur_v],
                    [(nxt_rows2, D), (nxt_rows2, D)],
                    send_to, recv_from, cp_group,
                )
            exch_done = torch.cuda.Event()
            exch_done.record(stream_comm)

    # Wait for all compute streams to complete
    torch.cuda.current_stream(q.device).wait_stream(stream_comp)

    # Normalize
    l_safe = torch.where(l_run == 0.0, torch.ones_like(l_run), l_run)
    output = (acc / l_safe.unsqueeze(-1)).to(q.dtype)
    return output


@torch.no_grad()
def ring_all_gather_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qlabels: torch.Tensor,
    klabels: torch.Tensor,
    dynamic_map: torch.Tensor,
    cp_group: dist.ProcessGroup,
    scale: float = None,
) -> torch.Tensor:
    """Sparse all_gather ring attention.

    Each GPU all_gathers only K/V tokens belonging to the **union** of all
    ranks' needed K-clusters (not the full sequence).  After all_gathering,
    a single FlashInfer call computes full attention on the gathered subset.

    Simpler than P2P rotation — no online-softmax merge — but the union may
    be larger than strictly needed by any single recipient.

    Args:
        q, k, v:      [B, H, S_local, D]
        qlabels:       [B*H, S_local]  Q-cluster assignments
        klabels:       [B*H, S_local]  K-cluster assignments
        dynamic_map:   [B, H, num_qc, num_kc]  block mask
        cp_group:      process group
        scale:         attention scale

    Returns:
        output: [B, H, S_local, D]
    """
    B, H, S_local, D = q.shape
    P = dist.get_world_size(cp_group) if cp_group is not None else 1

    if P <= 1:
        if scale is None:
            scale = D ** -0.5
        o, _ = _flash_attn_step(q, k, v, scale)
        return o

    if scale is None:
        scale = D ** -0.5

    num_kc = dynamic_map.shape[3]

    # ── ① Compute local K-cluster demand ──
    needed_mask = _compute_k_needed_mask(qlabels, dynamic_map)  # [B, H, num_kc]

    # ── ② All-gather needed masks (tiny: P × B × H × num_kc bool) ──
    union_mask, _ = _all_gather_needed_masks(needed_mask, cp_group)

    # ── ③ Pack local K/V to union clusters ──
    k_packed, v_packed, bh_counts, rows = _pack_kv_sparse(k, v, klabels, union_mask)

    # ── ④ All-gather rows + bh_counts in ONE call (fused, ~300 B total) ──
    meta = _pack_ring_metadata(rows, bh_counts, q.device)
    meta_all = [torch.zeros_like(meta) for _ in range(P)]
    dist.all_gather(meta_all, meta, group=cp_group)
    rows_per_rank_t, bh_counts_all = _unpack_ring_metadata(meta_all, B, H)
    max_rows = int(rows_per_rank_t.max().item())
    max_rows = max(max_rows, 1)

    # ── ⑤ Pad + all_gather K/V in ONE fused call ──
    kv_packed = torch.cat([
        torch.nn.functional.pad(k_packed, (0, 0, 0, max_rows - k_packed.shape[0])),
        torch.nn.functional.pad(v_packed, (0, 0, 0, max_rows - v_packed.shape[0])),
    ], dim=0).contiguous()  # [2 * max_rows, D]

    kv_all = [torch.zeros_like(kv_packed) for _ in range(P)]
    dist.all_gather(kv_all, kv_packed, group=cp_group)

    # Split back: each kv_all[i] → k_all[i], v_all[i]
    k_all = [kv[:max_rows] for kv in kv_all]
    v_all = [kv[max_rows:] for kv in kv_all]

    # ── ⑥ Reconstruct per-head K/V from gathered sparse packets ──
    # Pull to Python once — avoids GPU→CPU syncs in nested loops.
    rows_list_py = rows_per_rank_t.tolist()
    bh_counts_py = bh_counts_all.cpu().tolist()  # [P, B, H]

    k_chunks = []
    v_chunks = []
    for src_r in range(P):
        src_rows = max(rows_list_py[src_r], 1)
        src_k = k_all[src_r][:src_rows]
        src_v = v_all[src_r][:src_rows]

        # Per-head max count for this source
        src_counts = bh_counts_py[src_r]  # list of lists: [B][H]
        max_need = max(max(c for c in row) for row in src_counts) if B > 0 else 1
        max_need = max(max_need, 1)
        k_src = torch.zeros(B, H, max_need, D, dtype=k.dtype, device=q.device)
        v_src = torch.zeros(B, H, max_need, D, dtype=v.dtype, device=q.device)

        offset = 0
        for b in range(B):
            for h in range(H):
                n = src_counts[b][h]
                if n > 0 and offset + n <= src_k.shape[0]:
                    k_src[b, h, :n] = src_k[offset:offset + n]
                    v_src[b, h, :n] = src_v[offset:offset + n]
                    offset += n

        k_chunks.append(k_src)
        v_chunks.append(v_src)

    # ── ⑦ Concatenate across all source ranks ──
    k_full = torch.cat(k_chunks, dim=2)  # [B, H, total_union, D]
    v_full = torch.cat(v_chunks, dim=2)

    # ── ⑧ Single FlashInfer call ──
    o, _ = _flash_attn_step(q, k_full, v_full, scale)
    return o


@torch.no_grad()
def ring_full_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cp_group: dist.ProcessGroup,
    scale: float = None,
    ring_method: str = "p2p_seq",
    qlabels: torch.Tensor = None,
    klabels: torch.Tensor = None,
    dynamic_map: torch.Tensor = None,
) -> torch.Tensor:
    """Ring attention dispatcher — select variant via ``ring_method``.

    Args:
        q, k, v:   [B, H, S_local, D]  seq-parallel chunks
        cp_group:  ring process group
        scale:     attention scale (default: 1/sqrt(D))
        ring_method:
            ``"all_gather"``         — all_gather K/V, single full attention (high memory)
            ``"p2p_seq"``            — chunked P2P rotation, no overlap (default)
            ``"p2p_overlap"``        — chunked P2P rotation, CUDA-stream overlap
            ``"p2p_sparse"``         — chunked P2P with sparse K/V payload (union filtered)
            ``"all_gather_sparse"``  — all_gather sparse K/V (union filtered)
        qlabels:     [B*H, S_local]  Q-cluster labels (required for sparse variants)
        klabels:     [B*H, S_local]  K-cluster labels (required for sparse variants)
        dynamic_map: [B, H, num_qc, num_kc]  block mask (required for sparse variants)

    Returns:
        output: [B, H, S_local, D] attention result for local q
    """
    if ring_method == "all_gather":
        return ring_all_gather_attention(q, k, v, cp_group, scale)
    elif ring_method == "p2p_overlap":
        return ring_p2p_overlap_attention(q, k, v, cp_group, scale)
    elif ring_method == "p2p_overlap_sparse":
        return ring_p2p_overlap_sparse_attention(
            q, k, v, qlabels, klabels, dynamic_map, cp_group, scale,
        )
    elif ring_method == "p2p_sparse":
        return ring_p2p_sparse_attention(
            q, k, v, qlabels, klabels, dynamic_map, cp_group, scale,
        )
    elif ring_method == "all_gather_sparse":
        return ring_all_gather_sparse_attention(
            q, k, v, qlabels, klabels, dynamic_map, cp_group, scale,
        )
    else:
        # Default: p2p_seq
        return ring_p2p_sequential_attention(q, k, v, cp_group, scale)


# ═══════════════════════════════════════════════════════════════════════════════
# 2D Mesh Group Manager (lightweight, adapted for Sparse Ulysses V3)
# ═══════════════════════════════════════════════════════════════════════════════


class MeshGroups:
    """Manages Ulysses and Ring sub-groups for 2D hybrid parallelism.

    Given a flat CP group of P = U * R GPUs, creates:
      - U ulysses groups of size R each (for head A2A)
      - R ring groups of size U each (for sequence ring & K-Means all-reduce)

    GPU grid layout (row-major):
        rank = u * R + r   where  u ∈ [0, U),  r ∈ [0, R)
    """

    def __init__(self, cp_group: dist.ProcessGroup, ulysses_size: int, ring_size: int):
        self.cp_group = cp_group
        self.ulysses_size = ulysses_size
        self.ring_size = ring_size

        all_ranks = dist.get_process_group_ranks(cp_group)
        P = len(all_ranks)
        assert P == ulysses_size * ring_size, \
            f"CP group size {P} ≠ ulysses_size({ulysses_size}) × ring_size({ring_size})"

        # Map global rank → (u, r) position in 2D grid
        self._rank_to_pos = {}
        for idx, rank in enumerate(all_ranks):
            u = idx // ring_size
            r = idx % ring_size
            self._rank_to_pos[rank] = (u, r)

        # Build ulysses groups: GPUs with same u (row), different r (column)
        self.ulysses_groups: List[dist.ProcessGroup] = []
        for u in range(ulysses_size):
            group_ranks = [all_ranks[u * ring_size + r] for r in range(ring_size)]
            self.ulysses_groups.append(dist.new_group(ranks=group_ranks))

        # Build ring groups: GPUs with same r (column), different u (row)
        self.ring_groups: List[dist.ProcessGroup] = []
        for r in range(ring_size):
            group_ranks = [all_ranks[u * ring_size + r] for u in range(ulysses_size)]
            self.ring_groups.append(dist.new_group(ranks=group_ranks))

        self._rank = dist.get_rank()
        self._local_u, self._local_r = self._rank_to_pos[self._rank]

    @property
    def ulysses_group(self) -> dist.ProcessGroup:
        """This rank's ulysses group (for head A2A)."""
        return self.ulysses_groups[self._local_u]

    @property
    def ring_group(self) -> dist.ProcessGroup:
        """This rank's ring group (for sequence ring & K-Means all-reduce)."""
        return self.ring_groups[self._local_r]

    @property
    def ulysses_rank(self) -> int:
        """Rank within the ulysses group."""
        return self._local_r

    @property
    def ring_rank(self) -> int:
        """Rank within the ring group."""
        return self._local_u

    def get_ulysses_group(self, u: int) -> dist.ProcessGroup:
        return self.ulysses_groups[u]

    def get_ring_group(self, r: int) -> dist.ProcessGroup:
        return self.ring_groups[r]


# ═══════════════════════════════════════════════════════════════════════════════
# All-to-All Communication Primitives (V3-private, [B, H, S, D] format)
# ═══════════════════════════════════════════════════════════════════════════════


def _uniform_a2a_seq_to_head(x: torch.Tensor, cp_group) -> torch.Tensor:
    """Uniform Ulysses: seq-parallel → head-parallel.

    Input:  [B, H,   S/P, D]
    Output: [B, H/P, S,   D]
    """
    B, H, S_local, D = x.shape
    P = dist.get_world_size(cp_group) if cp_group is not None else 1
    if P == 1:
        return x
    assert H % P == 0, f"H ({H}) must be divisible by world_size ({P})"
    heads_per_rank = H // P

    x_r = x.reshape(B, P, heads_per_rank, S_local, D)
    x_t = x_r.permute(1, 0, 2, 3, 4).contiguous()  # [P, B, H/P, S/P, D]

    send_size = B * heads_per_rank * S_local * D
    input_flat = x_t.reshape(-1)
    output_flat = torch.empty_like(input_flat)
    dist.all_to_all_single(
        output_flat, input_flat,
        output_split_sizes=[send_size] * P,
        input_split_sizes=[send_size] * P,
        group=cp_group,
    )
    output = output_flat.reshape(P, B, heads_per_rank, S_local, D)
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
    if P == 1:
        return x
    S_local = S // P
    H = heads_per_rank * P

    x_r = x.reshape(B, heads_per_rank, P, S_local, D)
    x_t = x_r.permute(2, 0, 1, 3, 4).contiguous()  # [P, B, H/P, S/P, D]

    send_size = B * heads_per_rank * S_local * D
    input_flat = x_t.reshape(-1)
    output_flat = torch.empty_like(input_flat)
    dist.all_to_all_single(
        output_flat, input_flat,
        output_split_sizes=[send_size] * P,
        input_split_sizes=[send_size] * P,
        group=cp_group,
    )
    output = output_flat.reshape(P, B, heads_per_rank, S_local, D)
    output = output.permute(1, 0, 2, 3, 4).contiguous()  # [B, P, H/P, S/P, D]
    output = output.reshape(B, H, S_local, D)
    return output


def _balanced_a2a_seq_to_head(
    x: torch.Tensor,
    cp_group,
    idx_list: List[int],
    num_list: List[int],
) -> torch.Tensor:
    """Balanced Ulysses: seq-parallel → head-parallel with uneven head counts.

    Input:  [B, H,       S/P, D]
    Output: [B, H_local,  S,   D]

    idx_list: head permutation (length H), heads listed in dest-rank order.
    num_list: head count per rank (length P).
    """
    B, H, S_local, D = x.shape
    P = dist.get_world_size(cp_group) if cp_group is not None else 1
    rank = dist.get_rank(cp_group) if cp_group is not None else 0
    local_heads = num_list[rank]
    assert sum(num_list) == H

    if P == 1:
        return x[:, idx_list, :, :].contiguous()

    # Reorder heads: rank-0's heads first, then rank-1's, etc.
    x_reorder = x[:, idx_list, :, :].contiguous()  # [B, H, S_local, D]

    x_flat = x_reorder.reshape(-1)
    input_split_sizes = [B * n * S_local * D for n in num_list]
    output_split_sizes = [B * local_heads * S_local * D] * P

    total_recv = sum(output_split_sizes)
    output_flat = torch.empty(total_recv, device=x.device, dtype=x.dtype)

    dist.all_to_all_single(
        output_flat, x_flat,
        output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes,
        group=cp_group,
    )

    output = output_flat.reshape(P, B, local_heads, S_local, D)
    output = output.permute(1, 2, 0, 3, 4).contiguous()
    output = output.reshape(B, local_heads, P * S_local, D)
    return output


def _balanced_a2a_head_to_seq(
    x: torch.Tensor,
    cp_group,
    idx_list: List[int],
    num_list: List[int],
    num_heads: int,
) -> torch.Tensor:
    """Balanced Ulysses reverse: head-parallel → seq-parallel.

    Input:  [B, H_local,  S,   D]
    Output: [B, H,        S/P, D]  (heads restored to original order)
    """
    B, local_heads, S, D = x.shape
    P = dist.get_world_size(cp_group) if cp_group is not None else 1
    S_local = S // P
    H = num_heads

    if P == 1:
        inv = torch.argsort(torch.tensor(idx_list, device=x.device))
        return x[:, inv, :, :].contiguous()

    x_r = x.reshape(B, local_heads, P, S_local, D)
    x_t = x_r.permute(2, 0, 1, 3, 4).contiguous()  # [P, B, local_heads, S/P, D]

    send_per_dest = B * local_heads * S_local * D
    input_split_sizes = [send_per_dest] * P
    output_split_sizes = [B * n * S_local * D for n in num_list]

    x_flat = x_t.reshape(-1)
    total_recv = sum(output_split_sizes)
    output_flat = torch.empty(total_recv, device=x.device, dtype=x.dtype)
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


def _balanced_head_redistribute(
    x: torch.Tensor,
    cp_group,
    idx_list: List[int],
    num_list: List[int],
    src_num_list: List[int],
) -> torch.Tensor:
    """Redistribute WHOLE heads between ranks (same sequence length).

    Input:  x [B, H_src_local, S, D]   (current layout)
    Output:   [B, H_dst_local, S, D]   (target layout per idx_list/num_list)
    """
    B, H_src_local, S, D = x.shape
    P = dist.get_world_size(cp_group) if cp_group is not None else 1
    rank = dist.get_rank(cp_group) if cp_group is not None else 0

    if P == 1:
        return x[:, idx_list, :, :].contiguous()

    src_start = sum(src_num_list[:rank])
    local_global_ids = list(range(src_start, src_start + H_src_local))

    # Map global head id → destination rank
    dest_rank_of_head: Dict[int, int] = {}
    cursor = 0
    for r in range(P):
        for h in idx_list[cursor:cursor + num_list[r]]:
            dest_rank_of_head[h] = r
        cursor += num_list[r]

    # Group local heads by destination
    send_order_local_idx = [[] for _ in range(P)]
    for li, gid in enumerate(local_global_ids):
        send_order_local_idx[dest_rank_of_head[gid]].append(li)

    perm_local = [li for r in range(P) for li in send_order_local_idx[r]]
    x_send = x[:, perm_local, :, :].contiguous()

    input_head_counts = [len(send_order_local_idx[r]) for r in range(P)]
    input_split_sizes = [B * c * S * D for c in input_head_counts]

    my_dst_start = sum(num_list[:rank])
    my_dst_heads = set(idx_list[my_dst_start:my_dst_start + num_list[rank]])
    recv_head_counts = []
    for s in range(P):
        s_start = sum(src_num_list[:s])
        s_heads = set(range(s_start, s_start + src_num_list[s]))
        got = sorted(my_dst_heads & s_heads)
        recv_head_counts.append(len(got))
    output_split_sizes = [B * c * S * D for c in recv_head_counts]

    x_flat = x_send.permute(1, 0, 2, 3).contiguous().view(-1)
    output_flat = torch.empty(sum(output_split_sizes), device=x.device, dtype=x.dtype)
    dist.all_to_all_single(
        output_flat, x_flat,
        output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes,
        group=cp_group,
    )

    # Reassemble in target order
    recv_global_ids_in_recv_order = []
    for s in range(P):
        s_start = sum(src_num_list[:s])
        s_heads = set(range(s_start, s_start + src_num_list[s]))
        got = sorted(my_dst_heads & s_heads)
        recv_global_ids_in_recv_order.extend(got)

    chunks = []
    offset = 0
    for c in recv_head_counts:
        sz = B * c * S * D
        if c > 0:
            chunk = output_flat[offset:offset + sz].reshape(c, B, S, D)
            chunks.append(chunk)
        offset += sz
    recv = torch.cat(chunks, dim=0) if chunks else \
        torch.empty(0, B, S, D, device=x.device, dtype=x.dtype)

    target_order = idx_list[my_dst_start:my_dst_start + num_list[rank]]
    pos = {g: i for i, g in enumerate(recv_global_ids_in_recv_order)}
    reorder = [pos[g] for g in target_order]
    recv = recv[reorder, :, :, :]
    out = recv.permute(1, 0, 2, 3).contiguous()
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Per-Head Stats (reused from V2 pattern, adapted for seq-parallel)
# ═══════════════════════════════════════════════════════════════════════════════


def _compute_per_head_burden(dynamic_map, qc_sizes, kc_sizes, Br=64, Bc=128):
    """Per-head density and active-block count from K-Means results."""
    import math

    clustered_block_size = qc_sizes[:, :, :, None].float() * kc_sizes[:, :, None, :].float()
    masked_block_size = clustered_block_size * dynamic_map.float()
    density = masked_block_size.sum(dim=(2, 3)) / clustered_block_size.sum(dim=(2, 3)).clamp(min=1)
    density = density.mean(dim=0)  # [H_local]

    active_blocks = dynamic_map.sum(dim=(2, 3)).float().mean(dim=0)  # [H_local]

    # Tile-adjusted burden
    q_tiles = (qc_sizes.float() + Br - 1) // Br
    k_tiles = (kc_sizes.float() + Bc - 1) // Bc
    tile_cost = q_tiles[:, :, :, None] * k_tiles[:, :, None, :]
    tile_burden = (tile_cost * dynamic_map.float()).sum(dim=(2, 3)).mean(dim=0)

    return density, active_blocks, tile_burden


def _all_gather_stats(local_stats, local_ids, num_heads, cp_group):
    """All-gather per-head stats into full [H] vector."""
    P = dist.get_world_size(cp_group) if cp_group is not None else 1
    device = local_stats.device

    if P == 1:
        out = torch.zeros(num_heads, dtype=torch.float, device=device)
        out[local_ids.long()] = local_stats.float()
        return out

    H_per_rank = num_heads // P
    H_local = local_stats.numel()

    pad_ids = torch.full((H_per_rank,), -1, dtype=torch.long, device=device)
    pad_stats = torch.zeros((H_per_rank,), dtype=torch.float, device=device)
    pad_ids[:H_local] = local_ids.long()
    pad_stats[:H_local] = local_stats.float()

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


# ═══════════════════════════════════════════════════════════════════════════════
# Head Allocation Solver (reused from V2)
# ═══════════════════════════════════════════════════════════════════════════════


def _solve_head_allocation(burden, world_size):
    """Thin wrapper around the DP/LPT solver."""
    import heapq

    head_num = len(burden)
    if head_num == 0:
        return [], [0] * world_size

    if all(0.0 <= v <= 1.0 for v in burden):
        burden = [1.0 - v for v in burden]

    if world_size >= head_num:
        idx_list = list(range(head_num))
        num_list = [1] * head_num + [0] * (world_size - head_num)
        return idx_list, num_list

    if world_size == 2:
        # Exact DP subset-sum
        scale = 1000000
        int_burden = [int(round(x * scale)) for x in burden]
        target = sum(int_burden) // 2
        dp = {0: -1}
        for i, val in enumerate(int_burden):
            new_states = {}
            for s in dp:
                ns = s + val
                if ns <= target and ns not in dp:
                    new_states[ns] = i
            dp.update(new_states)
        best_s = max(dp.keys())
        group0 = set()
        curr = best_s
        while curr > 0:
            idx = dp[curr]
            group0.add(idx)
            curr -= int_burden[idx]
        group_heads = [[], []]
        for i in range(head_num):
            group_heads[0 if i in group0 else 1].append(i)
    else:
        # LPT greedy
        indexed = sorted(enumerate(burden), key=lambda x: x[1], reverse=True)
        load_heap = [(0.0, i) for i in range(world_size)]
        heapq.heapify(load_heap)
        group_heads = [[] for _ in range(world_size)]
        for head_idx, b in indexed:
            cur_load, rk = heapq.heappop(load_heap)
            group_heads[rk].append(head_idx)
            heapq.heappush(load_heap, (cur_load + b, rk))

    idx_list = []
    num_list = []
    for g in group_heads:
        idx_list.extend(g)
        num_list.append(len(g))
    return idx_list, num_list


# ═══════════════════════════════════════════════════════════════════════════════
# Sparse Ulysses V3 — Main Module
# ═══════════════════════════════════════════════════════════════════════════════


class SparseUlyssesV3Attention:
    """Unified three-mode sparse Ulysses with 2D parallelism.

    Modes:
      - ``"ulysses"``  Pure head-parallel (Ulysses All-to-All), like V2.
      - ``"ring"``     Pure sequence-parallel (Ring P2P + all-reduce K-Means).
      - ``"hybrid"``   2D mesh: Ulysses (head split) × Ring (sequence split).

    In ring/hybrid modes, K-Means runs in sequence-parallel mode (all-reduce
    centroids across the ring group).  This is **mathematically equivalent**
    to single-GPU K-Means on the full concatenated sequence.

    Parameters
    ----------
    cp_group : ProcessGroup
        Base communication group (all GPUs in the parallelism domain).
    num_heads : int
        Total number of attention heads (H).
    head_dim : int
        Dimension per head (D).
    mode : str
        ``"ulysses_standard"`` | ``"ulysses_balanced"`` | ``"ring"`` | ``"hybrid"``.
    ulysses_size : int
        Number of GPUs per Ulysses group.  Must be a divisor of world_size.
        For ``"ring"`` mode this is 1 (no Ulysses).  Default: world_size.
    ring_size : int
        Number of GPUs per Ring group.  Must satisfy ulysses_size × ring_size
        = world_size.  For ``"ulysses"`` mode this is 1 (no Ring).  Default: 1.
    num_q_centroids, num_k_centroids : int
        K-Means cluster counts.
    top_p : float
        Top-p threshold for dynamic block selection.
    min_kc_ratio : float
        Minimum fraction of key clusters to always retain.
    alloc_metric : str
        ``"active_blocks"`` | ``"sparsity"`` | ``"tile_adjusted"``.
    attention_mode : str
        ``"block_sparse"`` — K-Means → block-sparse FlashInfer (local).
        ``"ring_full"``   — ring P2P → full attention at each step.
    ring_method : str
        ``"all_gather"``  — all_gather K/V, single full attention (high memory).
        ``"p2p_seq"``     — chunked P2P rotation, no overlap (default).
        ``"p2p_overlap"`` — chunked P2P rotation, CUDA-stream overlap.
    tile_br, tile_bc : int
        FA2 tile sizes for burden estimation.
    """

    def __init__(
        self,
        cp_group,
        num_heads: int,
        head_dim: int,
        mode: str = "ulysses_balanced",
        ulysses_size: int = None,
        ring_size: int = None,
        num_q_centroids: int = 50,
        num_k_centroids: int = 200,
        top_p: float = 0.9,
        min_kc_ratio: float = 0.0,
        alloc_metric: str = "active_blocks",
        attention_mode: str = "block_sparse",
        ring_method: str = "p2p_seq",
        tile_br: int = 64,
        tile_bc: int = 128,
        logging_file: str = None,
        per_head_timing: bool = False,
    ):
        self.cp_group = cp_group
        self.world_size = dist.get_world_size(cp_group) if cp_group is not None else 1
        self.rank = dist.get_rank(cp_group) if cp_group is not None else 0
        self.logging_file = logging_file
        if self.logging_file is not None and self.rank == 0:
            import os
            abs_path = os.path.abspath(self.logging_file)
            print(f"[SU-v3] Timing log: {abs_path}", flush=True)

        self.H = num_heads
        self.D = head_dim
        self.mode = mode
        self.attention_mode = attention_mode
        self.ring_method = ring_method
        self.num_qc = num_q_centroids
        self.num_kc = num_k_centroids
        self.top_p = top_p
        self.min_kc_ratio = min_kc_ratio
        self.alloc_metric = alloc_metric
        self.tile_br = tile_br
        self.tile_bc = tile_bc

        # ---- Validate mode ----
        _valid_modes = {"ulysses_standard", "ulysses_balanced", "ring", "hybrid", "hybrid_balanced"}
        if mode not in _valid_modes:
            raise ValueError(f"Unknown mode: {mode!r}. Valid: {_valid_modes}")

        # ---- Resolve group topology ----
        P = self.world_size
        self._is_balanced = (mode in ("ulysses_balanced", "hybrid_balanced"))

        if mode == "ring":
            self.ulysses_size = 1
            self.ring_size = P
            self.mesh = None
            self._active_ulysses_group = None         # no Ulysses A2A
            self._active_ring_group = cp_group        # ring across all GPUs
            self._active_kmeans_group = cp_group      # K-Means all-reduce across all GPUs
        elif mode in ("ulysses_standard", "ulysses_balanced"):
            # Pure Ulysses: all GPUs in one ulysses group, no ring
            self.ulysses_size = P
            self.ring_size = 1
            self.mesh = None
            self._active_ulysses_group = cp_group     # A2A across all GPUs
            self._active_ring_group = None            # no ring
            self._active_kmeans_group = cp_group      # K-Means all-reduce across all GPUs
        elif mode in ("hybrid", "hybrid_balanced"):
            self.ulysses_size = ulysses_size if ulysses_size is not None else P
            self.ring_size = ring_size if ring_size is not None else 1
            if self.ulysses_size * self.ring_size != P:
                raise ValueError(
                    f"ulysses_size({self.ulysses_size}) × ring_size({self.ring_size}) "
                    f"≠ world_size({P})"
                )
            if cp_group is not None:
                self.mesh = MeshGroups(cp_group, self.ulysses_size, self.ring_size)
                self._active_ulysses_group = self.mesh.ulysses_group
                self._active_ring_group = self.mesh.ring_group
                self._active_kmeans_group = self.mesh.ring_group
            else:
                self.mesh = None
                self._active_ulysses_group = None
                self._active_ring_group = None
                self._active_kmeans_group = None

        # ---- State ----
        self.step_count = 0
        self.timing_records: List[Dict] = []
        # Per-layer centroid cache (warm-start for K-Means). key: layer_idx.
        self._centroid_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        # Track whether the previous layer returned scattered output, so the
        # next ring-mode layer can skip the redundant scatter step.
        self._ring_scattered_input: bool = False
        # Per-head timing: when True, instrument each head's attention time
        # after the normal batched compute (does not affect output).
        self._per_head_timing = per_head_timing
        self._per_head_records: List[Dict] = []

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def use_ulysses(self) -> bool:
        return self.mode in ("ulysses_standard", "ulysses_balanced", "hybrid")

    @property
    def is_balanced(self) -> bool:
        """Whether head load-balancing is active (stats gathering + allocation)."""
        return self.mode in ("ulysses_balanced",)

    @property
    def use_ring(self) -> bool:
        return self.mode in ("ring", "hybrid")

    @property
    def ulysses_group(self):
        """Process group for Ulysses All-to-All (head exchange)."""
        return self._active_ulysses_group

    @property
    def ring_group(self):
        """Process group for Ring P2P (sequence exchange)."""
        return self._active_ring_group

    @property
    def kmeans_group(self):
        """Process group for K-Means all-reduce.

        In pure-Ulysses modes this is the ulysses (A2A) group.
        In ring/hybrid modes this is the ring group.
        """
        return self._active_kmeans_group

    @property
    def ulysses_world_size(self) -> int:
        if self._active_ulysses_group is None:
            return 1
        return dist.get_world_size(self._active_ulysses_group)

    @property
    def ring_world_size(self) -> int:
        if self._active_ring_group is None:
            return 1
        return dist.get_world_size(self._active_ring_group)

    # ------------------------------------------------------------------
    # Centroid warm-up (during dense-attention steps)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def warmup_centroids(self, query, key, layer_idx, warmup_iters=5):
        """Seed centroid cache during dense-attention steps.

        Runs K-Means on the full sequence (or local chunk in ring mode) to
        populate ``_centroid_cache`` before the first sparse step.
        """
        if layer_idx in self._centroid_cache:
            return

        from svg.kmeans_utils import batch_kmeans_Euclid, batch_kmeans_euclid_sp

        B, H_full, S, D = query.shape
        S_local = S // self.world_size

        # Scatter sequence
        q_loc = query[:, :, self.rank * S_local:(self.rank + 1) * S_local, :].contiguous()
        k_loc = key[:, :, self.rank * S_local:(self.rank + 1) * S_local, :].contiguous()

        # Run K-Means: always seq-parallel when there's a kmeans group.
        # For hybrid mode, use the full cp_group (all GPUs) because the
        # 1D sequence scatter spans all 4 ranks, not just a sub-group.
        warmup_group = self.cp_group if self.mode in ("hybrid", "hybrid_balanced") else self.kmeans_group
        km_kw = dict(cp_group=warmup_group) if warmup_group is not None else {}
        km_fn = batch_kmeans_euclid_sp if warmup_group is not None else batch_kmeans_Euclid

        qlabels, qcentroids, qc_sizes, _ = km_fn(
            q_loc.reshape(B * H_full, S_local, D),
            n_clusters=self.num_qc, max_iters=warmup_iters,
            init_centroids=None, **km_kw,
        )
        klabels, kcentroids, kc_sizes, _ = km_fn(
            k_loc.reshape(B * H_full, S_local, D),
            n_clusters=self.num_kc, max_iters=warmup_iters,
            init_centroids=None, **km_kw,
        )

        # For hybrid mode: warmup computed centroids for ALL H_full heads,
        # but the forward path expects only H_local = H_full / ring_size
        # heads per rank.  Slice to this rank's heads before caching.
        if self.mode == "hybrid" and self.mesh is not None:
            u_rank = self.mesh.ulysses_rank   # position within ulysses group
            H_local = H_full // self.ring_size
            qcentroids = qcentroids.view(B, H_full, self.num_qc, D)[
                :, u_rank * H_local:(u_rank + 1) * H_local].reshape(-1, D).detach()
            kcentroids = kcentroids.view(B, H_full, self.num_kc, D)[
                :, u_rank * H_local:(u_rank + 1) * H_local].reshape(-1, D).detach()
            # Tile-burden warmup: keep 3-D [B, H_local, C] for _compute_per_head_burden
            qc_v = qc_sizes.view(B, H_full, self.num_qc)[
                :, u_rank * H_local:(u_rank + 1) * H_local].contiguous().view(B, H_local, self.num_qc)
            kc_v = kc_sizes.view(B, H_full, self.num_kc)[
                :, u_rank * H_local:(u_rank + 1) * H_local].contiguous().view(B, H_local, self.num_kc)
            dummy_H = H_local
        else:
            qc_v = qc_sizes.view(B, H_full, self.num_qc)
            kc_v = kc_sizes.view(B, H_full, self.num_kc)
            dummy_H = H_full

        self._centroid_cache[layer_idx] = (qcentroids.detach(), kcentroids.detach())

        # Warm up tile_burden CUDA kernels
        dummy_map = torch.ones(B, dummy_H, self.num_qc, self.num_kc,
                               dtype=torch.float, device=query.device)
        _compute_per_head_burden(dummy_map, qc_v, kc_v, Br=self.tile_br, Bc=self.tile_bc)

    # ------------------------------------------------------------------
    # Main forward
    # ------------------------------------------------------------------

    def forward(
        self,
        query: torch.Tensor,    # [B, H, S, D] FULL sequence
        key: torch.Tensor,
        value: torch.Tensor,
        layer_idx: int,
        timestep: torch.Tensor,
        # Callbacks (same signature as V2)
        kmeans_step_fn,
        identify_map_fn,
        block_sparse_fn,
        permute_fn,
        inv_permute_fn,
        scatter_mean_fn=None,
        is_ear: bool = False,
        is_full_attention: bool = False,
        gather_output: bool = True,
    ) -> Tuple[torch.Tensor, Dict]:
        """Single-step sparse Ulysses V3 forward.

        Dispatches to mode-specific implementation.

        When ``gather_output=False`` and mode is ``"ring"``, the final
        all_gather is skipped.  The returned tensor has shape
        ``[B, H, S/P, D]`` (scattered).  Callers can set this to avoid a
        redundant all_gather + scatter between consecutive ring-mode layers.
        """
        B, H, S_full, D = query.shape
        P = self.world_size
        assert H == self.H
        assert S_full % P == 0, \
            f"Sequence length {S_full} not divisible by world_size {P}."

        # Dispatch
        if self.mode == "ulysses_standard":
            output, timing = self._forward_ulysses_standard(
                query, key, value, layer_idx, timestep,
                kmeans_step_fn, identify_map_fn, block_sparse_fn,
                permute_fn, inv_permute_fn,
                scatter_mean_fn, is_ear, is_full_attention,
            )
        elif self.mode == "ulysses_balanced":
            output, timing = self._forward_ulysses_balanced(
                query, key, value, layer_idx, timestep,
                kmeans_step_fn, identify_map_fn, block_sparse_fn,
                permute_fn, inv_permute_fn,
                scatter_mean_fn, is_ear, is_full_attention,
            )
        elif self.mode == "ring":
            output, timing = self._forward_ring(
                query, key, value, layer_idx, timestep,
                kmeans_step_fn, identify_map_fn, block_sparse_fn,
                permute_fn, inv_permute_fn,
                scatter_mean_fn, is_ear, is_full_attention,
                gather_output=gather_output,
            )
        elif self.mode == "hybrid":
            output, timing = self._forward_hybrid(
                query, key, value, layer_idx, timestep,
                kmeans_step_fn, identify_map_fn, block_sparse_fn,
                permute_fn, inv_permute_fn,
                scatter_mean_fn, is_ear, is_full_attention,
            )
        elif self.mode == "hybrid_balanced":
            output, timing = self._forward_hybrid_balanced(
                query, key, value, layer_idx, timestep,
                kmeans_step_fn, identify_map_fn, block_sparse_fn,
                permute_fn, inv_permute_fn,
                scatter_mean_fn, is_ear, is_full_attention,
            )

        if output.device != query.device:
            output = output.to(query.device)

        self.step_count += 1
        return output, timing

    # ------------------------------------------------------------------
    # Mode: Ring (pure sequence-parallel)
    # ------------------------------------------------------------------

    def _forward_ring(
        self, query, key, value, layer_idx, timestep,
        kmeans_step_fn, identify_map_fn, block_sparse_fn,
        permute_fn, inv_permute_fn,
        scatter_mean_fn, is_ear, is_full_attention,
        gather_output: bool = True,
    ) -> Tuple[torch.Tensor, Dict]:
        """Ring mode: scatter → seq-parallel K-Means → ring attention → [all-gather].

        When ``gather_output=False`` the final all_gather is skipped and the
        returned tensor has shape ``[B, H, S/P, D]`` (scattered).  Consecutive
        ring-mode layers can use this to save one all_gather + scatter per
        layer pair.
        """
        B, H, S_full, D = query.shape
        P = self.world_size
        S_local = S_full // P
        ring_g = self.ring_group  # same as cp_group

        # ⓪ Scatter sequence (skip if input is already scattered from a previous
        #    ring layer that returned with gather_output=False).
        if query.shape[2] == S_local and self._ring_scattered_input:
            q_shard = query.contiguous()
            k_shard = key.contiguous()
            v_shard = value.contiguous()
        else:
            q_shard = query[:, :, self.rank * S_local:(self.rank + 1) * S_local, :].contiguous()
            k_shard = key[:,   :, self.rank * S_local:(self.rank + 1) * S_local, :].contiguous()
            v_shard = value[:, :, self.rank * S_local:(self.rank + 1) * S_local, :].contiguous()

        timing = {}
        t0 = time.time()

        # ① Seq-parallel K-Means (all-reduce centroids within ring group)
        from svg.kmeans_utils import batch_kmeans_euclid_sp

        init_centroids = self._centroid_cache.get(layer_idx, None)
        if init_centroids is not None:
            init_qc, init_kc = init_centroids
            init_qc = init_qc.reshape(B * H, self.num_qc, D)
            init_kc = init_kc.reshape(B * H, self.num_kc, D)

        # K-Means always runs in seq-parallel mode for ring/hybrid,
        # regardless of SAP/EAR (clustering is identical for both).
        qlabels, qcentroids, qc_sizes, _ = batch_kmeans_euclid_sp(
            q_shard.reshape(B * H, S_local, D),
            n_clusters=self.num_qc, max_iters=3,
            init_centroids=init_qc if init_centroids is not None else None,
            cp_group=ring_g,
        )
        klabels, kcentroids, kc_sizes, _ = batch_kmeans_euclid_sp(
            k_shard.reshape(B * H, S_local, D),
            n_clusters=self.num_kc, max_iters=3,
            init_centroids=init_kc if init_centroids is not None else None,
            cp_group=ring_g,
        )

        # Cache centroids
        self._centroid_cache[layer_idx] = (qcentroids.detach(), kcentroids.detach())

        # Dynamic map from global centroids (same on all GPUs)
        qc_v = qc_sizes.view(B, H, self.num_qc)
        kc_v = kc_sizes.view(B, H, self.num_kc)
        qcent_v = qcentroids.view(B, H, self.num_qc, D)
        kcent_v = kcentroids.view(B, H, self.num_kc, D)
        dynamic_map = identify_map_fn(qcent_v, kcent_v, qc_v, kc_v, self.top_p, self.min_kc_ratio)

        if query.is_cuda:
            torch.cuda.synchronize()
        kmeans_ms = (time.time() - t0) * 1000.0

        # ② Permute by cluster labels (local)
        qlabels_flat = qlabels.reshape(B * H, S_local)
        klabels_flat = klabels.reshape(B * H, S_local)
        q_perm, q_sorted = permute_fn(q_shard, qlabels_flat, dim=2)
        k_perm, k_sorted = permute_fn(k_shard, klabels_flat, dim=2)
        v_perm, _ = permute_fn(v_shard, klabels_flat, dim=2, sorted_indices=k_sorted)

        # ③ Attention
        t2 = time.time()

        if self.attention_mode == "ring_full":
            # Ring full attention on original (unpermuted) Q/K/V
            # Pass clustering metadata for sparse ring_method variants
            is_sparse = "sparse" in self.ring_method
            attn_out = ring_full_attention(
                q_shard, k_shard, v_shard, ring_g,
                ring_method=self.ring_method,
                qlabels=qlabels if is_sparse else None,
                klabels=klabels if is_sparse else None,
                dynamic_map=dynamic_map if is_sparse else None,
            )
        else:
            # Block-sparse attention (APPROXIMATE: S/P context only)
            if is_ear:
                from svg.kmeans_utils import identify_dynamic_map_estimated
                vcentroids = scatter_mean_fn(
                    v_perm.view(B, H, S_local, D),
                    kc_v,
                )
                estimate_map = identify_dynamic_map_estimated(
                    q_perm, k_perm, v_perm, qc_v, kc_v,
                    qcent_v, kcent_v, vcentroids.view(B, H, self.num_kc, D),
                    top_p=self.top_p, gamma=1, min_kc_ratio=0.05,
                ).contiguous()
                attn_perm = block_sparse_fn(
                    q_perm, k_perm, v_perm, kcent_v, vcentroids,
                    estimate_map, qc_v, kc_v, is_cpu=False,
                )
            else:
                attn_perm = block_sparse_fn(
                    q_perm, k_perm, v_perm, dynamic_map, qc_v, kc_v, is_cpu=False,
                )
            # Inverse permute
            attn_out = inv_permute_fn(attn_perm, q_sorted, dim=2)

        if query.is_cuda:
            torch.cuda.synchronize()
        compute_ms = (time.time() - t2) * 1000.0

        # ── Per-head timing (optional, after normal batched compute) ──
        if self._per_head_timing:
            per_head_ms = []
            if self.attention_mode == "ring_full":
                # Full attention: per-head ring_full_attention on unpermuted Q/K/V
                for h in range(H):
                    q_h = q_shard[:, h:h+1, :, :].contiguous()
                    k_h = k_shard[:, h:h+1, :, :].contiguous()
                    v_h = v_shard[:, h:h+1, :, :].contiguous()
                    if query.is_cuda:
                        torch.cuda.synchronize()
                    t_h = time.time()
                    ring_full_attention(q_h, k_h, v_h, ring_g,
                                        ring_method=self.ring_method)
                    if query.is_cuda:
                        torch.cuda.synchronize()
                    per_head_ms.append((time.time() - t_h) * 1000.0)
            else:
                # Block-sparse: per-head block_sparse on permuted Q/K/V
                for h in range(H):
                    q_h = q_perm[:, h:h+1, :, :].contiguous()
                    k_h = k_perm[:, h:h+1, :, :].contiguous()
                    v_h = v_perm[:, h:h+1, :, :].contiguous()
                    dmap_h = dynamic_map[:, h:h+1, :, :]
                    qc_h = qc_v[:, h:h+1, :]
                    kc_h = kc_v[:, h:h+1, :]
                    if query.is_cuda:
                        torch.cuda.synchronize()
                    t_h = time.time()
                    if is_ear:
                        from svg.kmeans_utils import identify_dynamic_map_estimated
                        vcent_h = scatter_mean_fn(
                            v_perm[:, h:h+1, :, :].reshape(B, 1, S_local, D), kc_h)
                        est_h = identify_dynamic_map_estimated(
                            q_h, k_h, v_h, qc_h, kc_h,
                            qcent_v[:, h:h+1, :, :],
                            kcent_v[:, h:h+1, :, :],
                            vcent_h.view(B, 1, self.num_kc, D),
                            top_p=self.top_p, gamma=1, min_kc_ratio=0.05,
                        ).contiguous()
                        block_sparse_fn(
                            q_h, k_h, v_h,
                            kcent_v[:, h:h+1, :, :],
                            vcent_h, est_h, qc_h, kc_h, is_cpu=False,
                        )
                    else:
                        block_sparse_fn(q_h, k_h, v_h, dmap_h, qc_h, kc_h, is_cpu=False)
                    if query.is_cuda:
                        torch.cuda.synchronize()
                    per_head_ms.append((time.time() - t_h) * 1000.0)
            timing['per_head_ms'] = per_head_ms
            timing['per_head_total_ms'] = sum(per_head_ms)
            self._per_head_records.append(timing)

        # ④ All-gather to reconstruct full sequence (skipped when gather_output=False)
        t3 = time.time()
        if gather_output and self.cp_group is not None:
            gathered = [torch.empty_like(attn_out) for _ in range(P)]
            dist.all_gather(gathered, attn_out.contiguous(), group=self.cp_group)
            output = torch.cat(gathered, dim=2)  # [B, H, S_full, D]
        else:
            output = attn_out  # [B, H, S_local, D] — scattered
        if query.is_cuda:
            torch.cuda.synchronize()
        gather_ms = (time.time() - t3) * 1000.0

        # Track scattered state for potential next layer.
        self._ring_scattered_input = not gather_output

        # Stats
        local_density, local_blocks, _ = _compute_per_head_burden(
            dynamic_map, qc_v, kc_v, Br=self.tile_br, Bc=self.tile_bc,
        )

        timing = {
            'rank': self.rank, 'step': self.step_count, 'layer': layer_idx,
            'mode': 'ring',
            'kmeans_ms': kmeans_ms,
            'compute_ms': compute_ms,
            'gather_ms': gather_ms,
            'total_ms': kmeans_ms + compute_ms + gather_ms,
            'local_heads': H,
            'avg_density': local_density.mean().item(),
            'total_blocks': int(local_blocks.sum().item()),
            'head_density': local_density.detach().cpu().tolist(),
            'head_blocks': local_blocks.detach().cpu().tolist(),
        }
        self.timing_records.append(timing)
        self._log_timing(timing)

        if self.rank == 0 and self.step_count % 10 == 0:
            print(
                f"[SU-v3 ring] step={self.step_count:3d} L={layer_idx:2d} "
                f"kms={kmeans_ms:6.2f} comp={compute_ms:7.2f} "
                f"gather={gather_ms:6.2f} (ms)",
                flush=True,
            )

        return output, timing

    # ------------------------------------------------------------------
    # Mode: Ulysses Standard (uniform head distribution, K-Means before A2A)
    # ------------------------------------------------------------------

    def _forward_ulysses_standard(
        self, query, key, value, layer_idx, timestep,
        kmeans_step_fn, identify_map_fn, block_sparse_fn,
        permute_fn, inv_permute_fn,
        scatter_mean_fn, is_ear, is_full_attention,
    ) -> Tuple[torch.Tensor, Dict]:
        """Standard Ulysses: SP K-Means → uniform A2A → block-sparse attention.

        Pipeline:
          ⓪ Scatter: [B,H,S,D] → [B,H,S/P,D]
          ① Seq-parallel K-Means on local chunks (all-reduce centroids)
          ② Dynamic map from global centroids
          ③ Uniform A2A: seq→head [B,H,S/P,D] → [B,H/P,S,D]
             Labels also redistributed through A2A
          ④ Permute → Block-sparse attention → Inverse permute
          ⑤ Reverse uniform A2A + all-gather
        """
        B, H, S_full, D = query.shape
        P = self.world_size
        S_local = S_full // P
        heads_per_rank = H // P
        a2a_g = self.ulysses_group  # all GPUs in one group for pure Ulysses

        # ⓪ Scatter
        q_shard = query[:, :, self.rank * S_local:(self.rank + 1) * S_local, :].contiguous()
        k_shard = key[:, :, self.rank * S_local:(self.rank + 1) * S_local, :].contiguous()
        v_shard = value[:, :, self.rank * S_local:(self.rank + 1) * S_local, :].contiguous()

        timing = {}
        t0 = time.time()

        # ① Seq-parallel K-Means on LOCAL chunks (before A2A!)
        #    Each GPU has [B*H, S/P, D]; all-reduce centroids within kmeans group
        from svg.kmeans_utils import batch_kmeans_euclid_sp

        init_centroids = self._centroid_cache.get(layer_idx, None)
        init_qc = init_kc = None
        if init_centroids is not None:
            init_qc, init_kc = init_centroids
            init_qc = init_qc.reshape(B * H, self.num_qc, D)
            init_kc = init_kc.reshape(B * H, self.num_kc, D)

        qlabels, qcentroids, qc_sizes, _ = batch_kmeans_euclid_sp(
            q_shard.reshape(B * H, S_local, D),
            n_clusters=self.num_qc, max_iters=3,
            init_centroids=init_qc, cp_group=self.kmeans_group,
        )
        klabels, kcentroids, kc_sizes, _ = batch_kmeans_euclid_sp(
            k_shard.reshape(B * H, S_local, D),
            n_clusters=self.num_kc, max_iters=3,
            init_centroids=init_kc, cp_group=self.kmeans_group,
        )
        self._centroid_cache[layer_idx] = (qcentroids.detach(), kcentroids.detach())

        # ② Dynamic map from global centroids (same on all GPUs)
        qc_v = qc_sizes.view(B, H, self.num_qc)
        kc_v = kc_sizes.view(B, H, self.num_kc)
        qcent_v = qcentroids.view(B, H, self.num_qc, D)
        kcent_v = kcentroids.view(B, H, self.num_kc, D)
        dynamic_map = identify_map_fn(qcent_v, kcent_v, qc_v, kc_v, self.top_p, self.min_kc_ratio)

        if query.is_cuda:
            torch.cuda.synchronize()
        kmeans_ms = (time.time() - t0) * 1000.0

        # ③ Uniform A2A: seq-parallel → head-parallel
        #    QKV: [B, H, S/P, D] → [B, H/P, S, D]
        #    Labels: [B*H, S_local] → [B, H, S_local] → A2A → [B, H/P, S]
        t1 = time.time()

        q_u = _uniform_a2a_seq_to_head(q_shard, a2a_g)
        k_u = _uniform_a2a_seq_to_head(k_shard, a2a_g)
        v_u = _uniform_a2a_seq_to_head(v_shard, a2a_g)

        # Redistribute labels through the same A2A pattern
        qlabels_v = qlabels.reshape(B, H, S_local)           # [B, H, S_local]
        klabels_v = klabels.reshape(B, H, S_local)
        qlabels_u = _uniform_a2a_seq_to_head(qlabels_v.unsqueeze(-1), a2a_g).squeeze(-1)  # [B, H/P, S]
        klabels_u = _uniform_a2a_seq_to_head(klabels_v.unsqueeze(-1), a2a_g).squeeze(-1)
        # Select local heads for dynamic_map & cluster_sizes (no redistribution needed —
        # they are [B, H, ...] and we select H/P heads locally after A2A)
        local_head_start = self.rank * heads_per_rank
        dynmap_u = dynamic_map[:, local_head_start:local_head_start + heads_per_rank, :, :]
        qc_u = qc_v[:, local_head_start:local_head_start + heads_per_rank, :]
        kc_u = kc_v[:, local_head_start:local_head_start + heads_per_rank, :]

        H_u = q_u.shape[1]  # = heads_per_rank
        S = q_u.shape[2]     # full sequence

        qlabels_u_flat = qlabels_u.reshape(B * H_u, S).contiguous().long()
        klabels_u_flat = klabels_u.reshape(B * H_u, S).contiguous().long()

        if query.is_cuda:
            torch.cuda.synchronize()
        a2a_fwd_ms = (time.time() - t1) * 1000.0

        # ④ Permute by labels → Block-sparse attention
        t2 = time.time()

        q_perm, q_sorted = permute_fn(q_u, qlabels_u_flat, dim=2)
        k_perm, k_sorted = permute_fn(k_u, klabels_u_flat, dim=2)
        v_perm, _ = permute_fn(v_u, klabels_u_flat, dim=2, sorted_indices=k_sorted)

        if is_ear:
            from svg.kmeans_utils import identify_dynamic_map_estimated
            vcentroids = scatter_mean_fn(
                v_perm.view(B, H_u, S, D), kc_u,
            )
            estimate_map = identify_dynamic_map_estimated(
                q_perm, k_perm, v_perm, qc_u, kc_u,
                qcent_v[:, local_head_start:local_head_start + heads_per_rank],
                kcent_v[:, local_head_start:local_head_start + heads_per_rank],
                vcentroids.view(B, H_u, self.num_kc, D),
                top_p=self.top_p, gamma=1, min_kc_ratio=0.05,
            ).contiguous()
            attn_perm = block_sparse_fn(
                q_perm, k_perm, v_perm,
                kcent_v[:, local_head_start:local_head_start + heads_per_rank],
                vcentroids, estimate_map, qc_u, kc_u, is_cpu=False,
            )
        else:
            attn_perm = block_sparse_fn(
                q_perm, k_perm, v_perm, dynmap_u, qc_u, kc_u, is_cpu=False,
            )

        attn_out = inv_permute_fn(attn_perm, q_sorted, dim=2)  # [B, H_u, S, D]

        if query.is_cuda:
            torch.cuda.synchronize()
        compute_ms = (time.time() - t2) * 1000.0

        # ── Per-head timing (optional, after normal batched compute) ──
        if self._per_head_timing:
            per_head_ms = []
            for h in range(H_u):
                q_h = q_perm[:, h:h+1, :, :].contiguous()
                k_h = k_perm[:, h:h+1, :, :].contiguous()
                v_h = v_perm[:, h:h+1, :, :].contiguous()
                dmap_h = dynmap_u[:, h:h+1, :, :]
                qc_h = qc_u[:, h:h+1, :]
                kc_h = kc_u[:, h:h+1, :]
                if query.is_cuda:
                    torch.cuda.synchronize()
                t_h = time.time()
                if is_ear:
                    from svg.kmeans_utils import identify_dynamic_map_estimated
                    vcentroids_h = scatter_mean_fn(
                        v_h.reshape(B, 1, S, D), kc_h,
                    )
                    est_h = identify_dynamic_map_estimated(
                        q_h, k_h, v_h, qc_h, kc_h,
                        qcent_v[:, local_head_start + h:local_head_start + h + 1],
                        kcent_v[:, local_head_start + h:local_head_start + h + 1],
                        vcentroids_h.view(B, 1, self.num_kc, D),
                        top_p=self.top_p, gamma=1, min_kc_ratio=0.05,
                    ).contiguous()
                    block_sparse_fn(
                        q_h, k_h, v_h,
                        kcent_v[:, local_head_start + h:local_head_start + h + 1],
                        vcentroids_h, est_h, qc_h, kc_h, is_cpu=False,
                    )
                else:
                    block_sparse_fn(q_h, k_h, v_h, dmap_h, qc_h, kc_h, is_cpu=False)
                if query.is_cuda:
                    torch.cuda.synchronize()
                per_head_ms.append((time.time() - t_h) * 1000.0)
            timing['per_head_ms'] = per_head_ms
            timing['per_head_total_ms'] = sum(per_head_ms)
            self._per_head_records.append(timing)

        # ⑤ Reverse uniform A2A + all-gather (or identity for P=1)
        t3 = time.time()
        output_shard = _uniform_a2a_head_to_seq(attn_out, a2a_g)  # [B, H, S/P, D]
        if self.cp_group is not None:
            gathered = [torch.empty_like(output_shard) for _ in range(P)]
            dist.all_gather(gathered, output_shard.contiguous(), group=self.cp_group)
            output = torch.cat(gathered, dim=2)  # [B, H, S_full, D]
        else:
            output = output_shard
        if query.is_cuda:
            torch.cuda.synchronize()
        a2a_rev_ms = (time.time() - t3) * 1000.0

        # Stats
        local_density, local_blocks, _ = _compute_per_head_burden(
            dynmap_u, qc_u, kc_u, Br=self.tile_br, Bc=self.tile_bc,
        )

        timing = {
            'rank': self.rank, 'step': self.step_count, 'layer': layer_idx,
            'mode': 'ulysses_standard',
            'kmeans_ms': kmeans_ms, 'a2a_fwd_ms': a2a_fwd_ms,
            'compute_ms': compute_ms, 'a2a_rev_ms': a2a_rev_ms,
            'total_ms': kmeans_ms + a2a_fwd_ms + compute_ms + a2a_rev_ms,
            'local_heads': H_u, 'avg_density': local_density.mean().item(),
            'total_blocks': int(local_blocks.sum().item()),
            'head_density': local_density.detach().cpu().tolist(),
            'head_blocks': local_blocks.detach().cpu().tolist(),
        }
        self.timing_records.append(timing)
        self._log_timing(timing)

        if self.rank == 0 and self.step_count % 10 == 0:
            print(
                f"[SU-v3 std] step={self.step_count:3d} L={layer_idx:2d} "
                f"heads={H_u:2d} kms={kmeans_ms:6.2f} a2af={a2a_fwd_ms:6.2f} "
                f"comp={compute_ms:7.2f} rev={a2a_rev_ms:6.2f} (ms)",
                flush=True,
            )

        return output, timing

    # ------------------------------------------------------------------
    # Mode: Ulysses Balanced (load-balanced head distribution, K-Means before A2A)
    # ------------------------------------------------------------------

    def _forward_ulysses_balanced(
        self, query, key, value, layer_idx, timestep,
        kmeans_step_fn, identify_map_fn, block_sparse_fn,
        permute_fn, inv_permute_fn,
        scatter_mean_fn, is_ear, is_full_attention,
    ) -> Tuple[torch.Tensor, Dict]:
        """Balanced Ulysses: SP K-Means → stats → allocation → balanced A2A.

        Pipeline:
          ⓪ Scatter: [B,H,S,D] → [B,H,S/P,D]
          ① Seq-parallel K-Means on local chunks (all-reduce centroids)
          ② Dynamic map + per-head stats from global centroids
          ③ All-gather stats → solve optimal head allocation
          ④ Balanced A2A: [B,H,S/P,D] → [B,H_local,S,D] (uneven heads)
             Labels also redistributed through A2A
          ⑤ Permute → Block-sparse attention → Inverse permute
          ⑥ Reverse balanced A2A + all-gather
        """
        B, H, S_full, D = query.shape
        P = self.world_size
        S_local = S_full // P
        heads_per_rank = H // P
        a2a_g = self.ulysses_group

        # ⓪ Scatter
        q_shard = query[:, :, self.rank * S_local:(self.rank + 1) * S_local, :].contiguous()
        k_shard = key[:, :, self.rank * S_local:(self.rank + 1) * S_local, :].contiguous()
        v_shard = value[:, :, self.rank * S_local:(self.rank + 1) * S_local, :].contiguous()

        timing = {}
        t0 = time.time()

        # ① Seq-parallel K-Means on LOCAL chunks (before A2A!)
        from svg.kmeans_utils import batch_kmeans_euclid_sp

        init_centroids = self._centroid_cache.get(layer_idx, None)
        init_qc = init_kc = None
        if init_centroids is not None:
            init_qc, init_kc = init_centroids
            init_qc = init_qc.reshape(B * H, self.num_qc, D)
            init_kc = init_kc.reshape(B * H, self.num_kc, D)

        qlabels, qcentroids, qc_sizes, _ = batch_kmeans_euclid_sp(
            q_shard.reshape(B * H, S_local, D),
            n_clusters=self.num_qc, max_iters=3,
            init_centroids=init_qc, cp_group=self.kmeans_group,
        )
        klabels, kcentroids, kc_sizes, _ = batch_kmeans_euclid_sp(
            k_shard.reshape(B * H, S_local, D),
            n_clusters=self.num_kc, max_iters=3,
            init_centroids=init_kc, cp_group=self.kmeans_group,
        )
        self._centroid_cache[layer_idx] = (qcentroids.detach(), kcentroids.detach())

        # ② Dynamic map + per-head stats from global centroids
        qc_v = qc_sizes.view(B, H, self.num_qc)
        kc_v = kc_sizes.view(B, H, self.num_kc)
        qcent_v = qcentroids.view(B, H, self.num_qc, D)
        kcent_v = kcentroids.view(B, H, self.num_kc, D)
        dynamic_map = identify_map_fn(qcent_v, kcent_v, qc_v, kc_v, self.top_p, self.min_kc_ratio)

        if query.is_cuda:
            torch.cuda.synchronize()
        kmeans_ms = (time.time() - t0) * 1000.0

        # ③ Per-head stats → all-gather → allocation
        t_stats = time.time()
        local_density, local_blocks, local_tile = _compute_per_head_burden(
            dynamic_map, qc_v, kc_v, Br=self.tile_br, Bc=self.tile_bc,
        )
        # _compute_per_head_burden returns stats for ALL H heads; slice to
        # uniform-split local heads so each rank contributes its own share.
        start_h = self.rank * heads_per_rank
        end_h = (self.rank + 1) * heads_per_rank
        local_ids_t = torch.tensor(
            list(range(start_h, end_h)),
            device=query.device,
        )

        global_density = _all_gather_stats(local_density[start_h:end_h], local_ids_t, H, a2a_g)
        global_blocks = _all_gather_stats(local_blocks[start_h:end_h], local_ids_t, H, a2a_g)
        global_tile = _all_gather_stats(local_tile[start_h:end_h], local_ids_t, H, a2a_g)

        if self.alloc_metric == "sparsity":
            use_burden = (1.0 - global_density).tolist()
        elif self.alloc_metric == "tile_adjusted":
            use_burden = global_tile.tolist()
        else:
            use_burden = global_blocks.tolist()

        idx_list, num_list = _solve_head_allocation(use_burden, P)
        src_num_list = [heads_per_rank] * P

        if query.is_cuda:
            torch.cuda.synchronize()
        stats_ms = (time.time() - t_stats) * 1000.0

        # ④ Balanced A2A: seq→head with uneven head counts
        t2 = time.time()

        # QKV: [B, H, S/P, D] → [B, H_local, S, D]
        q_b = _balanced_a2a_seq_to_head(q_shard, a2a_g, idx_list, num_list)
        k_b = _balanced_a2a_seq_to_head(k_shard, a2a_g, idx_list, num_list)
        v_b = _balanced_a2a_seq_to_head(v_shard, a2a_g, idx_list, num_list)

        H_b = q_b.shape[1]  # = num_list[rank]
        S = q_b.shape[2]     # full sequence

        # Redistribute labels: [B, H, S_local] → [B, H_local, S]
        qlabels_v = qlabels.reshape(B, H, S_local)
        klabels_v = klabels.reshape(B, H, S_local)
        qlabels_b = _balanced_a2a_seq_to_head(
            qlabels_v.unsqueeze(-1).to(q_shard.dtype), a2a_g, idx_list, num_list,
        ).squeeze(-1).long()
        klabels_b = _balanced_a2a_seq_to_head(
            klabels_v.unsqueeze(-1).to(q_shard.dtype), a2a_g, idx_list, num_list,
        ).squeeze(-1).long()

        # Select local heads for metadata
        my_start = sum(num_list[:self.rank])
        my_heads = idx_list[my_start:my_start + H_b]
        dynmap_b = dynamic_map[:, my_heads, :, :]
        qc_b = qc_v[:, my_heads, :]
        kc_b = kc_v[:, my_heads, :]
        qcent_b = qcent_v[:, my_heads, :, :]
        kcent_b = kcent_v[:, my_heads, :, :]

        qlabels_b_flat = qlabels_b.reshape(B * H_b, S).contiguous().long()
        klabels_b_flat = klabels_b.reshape(B * H_b, S).contiguous().long()

        if query.is_cuda:
            torch.cuda.synchronize()
        a2a_fwd_ms = (time.time() - t2) * 1000.0

        # ⑤ Permute → Block-sparse attention (TIMED)
        q_perm_b, q_sorted_b = permute_fn(q_b, qlabels_b_flat, dim=2)
        k_perm_b, k_sorted_b = permute_fn(k_b, klabels_b_flat, dim=2)
        v_perm_b, _ = permute_fn(v_b, klabels_b_flat, dim=2, sorted_indices=k_sorted_b)

        t3 = time.time()
        if is_ear:
            from svg.kmeans_utils import identify_dynamic_map_estimated
            vcentroids = scatter_mean_fn(
                v_perm_b.view(B, H_b, S, D), kc_b,
            )
            estimate_map = identify_dynamic_map_estimated(
                q_perm_b, k_perm_b, v_perm_b, qc_b, kc_b,
                qcent_b, kcent_b, vcentroids.view(B, H_b, self.num_kc, D),
                top_p=self.top_p, gamma=1, min_kc_ratio=0.05,
            ).contiguous()
            output_perm = block_sparse_fn(
                q_perm_b, k_perm_b, v_perm_b, kcent_b, vcentroids,
                estimate_map, qc_b, kc_b, is_cpu=False,
            )
        else:
            output_perm = block_sparse_fn(
                q_perm_b, k_perm_b, v_perm_b,
                dynmap_b, qc_b, kc_b, is_cpu=False,
            )
        if query.is_cuda:
            torch.cuda.synchronize()
        compute_ms = (time.time() - t3) * 1000.0

        # ── Per-head timing (optional, after normal batched compute) ──
        if self._per_head_timing:
            per_head_ms = []
            for h in range(H_b):
                q_h = q_perm_b[:, h:h+1, :, :].contiguous()
                k_h = k_perm_b[:, h:h+1, :, :].contiguous()
                v_h = v_perm_b[:, h:h+1, :, :].contiguous()
                dmap_h = dynmap_b[:, h:h+1, :, :]
                qc_h = qc_b[:, h:h+1, :]
                kc_h = kc_b[:, h:h+1, :]
                if query.is_cuda:
                    torch.cuda.synchronize()
                t_h = time.time()
                if is_ear:
                    from svg.kmeans_utils import identify_dynamic_map_estimated
                    vcent_h = scatter_mean_fn(
                        v_h.reshape(B, 1, S, D), kc_h,
                    )
                    est_h = identify_dynamic_map_estimated(
                        q_h, k_h, v_h, qc_h, kc_h,
                        qcent_b[:, h:h+1, :, :],
                        kcent_b[:, h:h+1, :, :],
                        vcent_h.view(B, 1, self.num_kc, D),
                        top_p=self.top_p, gamma=1, min_kc_ratio=0.05,
                    ).contiguous()
                    block_sparse_fn(
                        q_h, k_h, v_h,
                        kcent_b[:, h:h+1, :, :],
                        vcent_h, est_h, qc_h, kc_h, is_cpu=False,
                    )
                else:
                    block_sparse_fn(q_h, k_h, v_h, dmap_h, qc_h, kc_h, is_cpu=False)
                if query.is_cuda:
                    torch.cuda.synchronize()
                per_head_ms.append((time.time() - t_h) * 1000.0)
            timing['per_head_ms'] = per_head_ms
            timing['per_head_total_ms'] = sum(per_head_ms)
            self._per_head_records.append(timing)

        # ⑥ Inverse permute + reverse balanced A2A + all-gather
        attn_b = inv_permute_fn(output_perm, q_sorted_b, dim=2)

        t4 = time.time()
        output_shard = _balanced_a2a_head_to_seq(attn_b, a2a_g, idx_list, num_list, H)
        if self.cp_group is not None:
            gathered = [torch.empty_like(output_shard) for _ in range(P)]
            dist.all_gather(gathered, output_shard.contiguous(), group=self.cp_group)
            output = torch.cat(gathered, dim=2)
        else:
            output = output_shard
        if query.is_cuda:
            torch.cuda.synchronize()
        a2a_rev_ms = (time.time() - t4) * 1000.0

        timing = {
            'rank': self.rank, 'step': self.step_count, 'layer': layer_idx,
            'mode': 'ulysses_balanced',
            'kmeans_ms': kmeans_ms, 'stats_ms': stats_ms,
            'a2a_fwd_ms': a2a_fwd_ms, 'compute_ms': compute_ms,
            'a2a_rev_ms': a2a_rev_ms,
            'total_ms': kmeans_ms + stats_ms + a2a_fwd_ms + compute_ms + a2a_rev_ms,
            'local_heads': H_b, 'avg_density': local_density.mean().item(),
            'total_blocks': int(local_blocks.sum().item()),
            'head_density': local_density.detach().cpu().tolist(),
            'head_blocks': local_blocks.detach().cpu().tolist(),
        }
        self.timing_records.append(timing)
        self._log_timing(timing)

        if self.rank == 0 and self.step_count % 10 == 0:
            print(
                f"[SU-v3 bal] step={self.step_count:3d} L={layer_idx:2d} "
                f"heads={H_b:2d} kms={kmeans_ms:6.2f} stats={stats_ms:6.2f} "
                f"a2af={a2a_fwd_ms:6.2f} comp={compute_ms:7.2f} "
                f"rev={a2a_rev_ms:6.2f} (ms)",
                flush=True,
            )

        return output, timing

    # ------------------------------------------------------------------
    # Mode: Hybrid (Ulysses × Ring 2D mesh)
    # ------------------------------------------------------------------

    def _forward_hybrid(
        self, query, key, value, layer_idx, timestep,
        kmeans_step_fn, identify_map_fn, block_sparse_fn,
        permute_fn, inv_permute_fn,
        scatter_mean_fn, is_ear, is_full_attention,
    ) -> Tuple[torch.Tensor, Dict]:
        """Hybrid mode: scatter → Ulysses A2A → K-Means (SP) → ring attn → reverse."""
        B, H, S_full, D = query.shape
        P = self.world_size
        S_local = S_full // P  # S / (U*R)

        # P=1 fast path: hybrid degenerates to single-GPU (no communication)
        if self.mesh is None:
            from svg.kmeans_utils import batch_kmeans_Euclid

            q_shard = query.contiguous()
            k_shard = key.contiguous()
            v_shard = value.contiguous()

            t0 = time.time()
            init_centroids = self._centroid_cache.get(layer_idx, None)
            init_qc = init_kc = None
            if init_centroids is not None:
                init_qc, init_kc = init_centroids
                init_qc = init_qc.reshape(B * H, self.num_qc, D)
                init_kc = init_kc.reshape(B * H, self.num_kc, D)

            qlabels, qcentroids, qc_sizes, _ = batch_kmeans_Euclid(
                q_shard.reshape(B * H, S_full, D),
                n_clusters=self.num_qc, max_iters=3,
                init_centroids=init_qc,
            )
            klabels, kcentroids, kc_sizes, _ = batch_kmeans_Euclid(
                k_shard.reshape(B * H, S_full, D),
                n_clusters=self.num_kc, max_iters=3,
                init_centroids=init_kc,
            )
            self._centroid_cache[layer_idx] = (qcentroids.detach(), kcentroids.detach())
            qc_v = qc_sizes.view(B, H, self.num_qc)
            kc_v = kc_sizes.view(B, H, self.num_kc)
            qcent_v = qcentroids.view(B, H, self.num_qc, D)
            kcent_v = kcentroids.view(B, H, self.num_kc, D)
            dynamic_map = identify_map_fn(qcent_v, kcent_v, qc_v, kc_v, self.top_p, self.min_kc_ratio)
            if query.is_cuda:
                torch.cuda.synchronize()
            kmeans_ms = (time.time() - t0) * 1000.0

            t2 = time.time()
            qlabels_flat = qlabels.reshape(B * H, S_full)
            klabels_flat = klabels.reshape(B * H, S_full)
            q_perm, q_sorted = permute_fn(q_shard, qlabels_flat, dim=2)
            k_perm, k_sorted = permute_fn(k_shard, klabels_flat, dim=2)
            v_perm, _ = permute_fn(v_shard, klabels_flat, dim=2, sorted_indices=k_sorted)
            if is_ear:
                from svg.kmeans_utils import identify_dynamic_map_estimated
                vcentroids = scatter_mean_fn(v_perm.view(B, H, S_full, D), kc_v)
                estimate_map = identify_dynamic_map_estimated(
                    q_perm, k_perm, v_perm, qc_v, kc_v,
                    qcent_v, kcent_v, vcentroids.view(B, H, self.num_kc, D),
                    top_p=self.top_p, gamma=1, min_kc_ratio=0.05,
                ).contiguous()
                attn_perm = block_sparse_fn(
                    q_perm, k_perm, v_perm, kcent_v, vcentroids,
                    estimate_map, qc_v, kc_v, is_cpu=False,
                )
            else:
                attn_perm = block_sparse_fn(
                    q_perm, k_perm, v_perm, dynamic_map, qc_v, kc_v, is_cpu=False,
                )
            attn_out = inv_permute_fn(attn_perm, q_sorted, dim=2)
            if query.is_cuda:
                torch.cuda.synchronize()
            compute_ms = (time.time() - t2) * 1000.0

            timing = {
                'rank': self.rank, 'step': self.step_count, 'layer': layer_idx,
                'mode': 'hybrid', 'a2a_fwd_ms': 0.0, 'kmeans_ms': kmeans_ms,
                'compute_ms': compute_ms, 'a2a_rev_ms': 0.0,
                'total_ms': kmeans_ms + compute_ms,
                'local_heads': H, 'avg_density': 1.0, 'total_blocks': 0,
                'ulysses_size': 1, 'ring_size': 1,
            }
            self.timing_records.append(timing)
            self._log_timing(timing)
            return attn_out, timing

        U = self.ulysses_size  # number of ulysses groups
        R = self.ring_size     # GPUs per ulysses group
        ulysses_g = self.mesh.ulysses_group   # size R
        ring_g = self.mesh.ring_group         # size U

        # Local position in 2D mesh
        u_rank = self.mesh.ring_rank   # position within ring group (0..U-1)
        r_rank = self.mesh.ulysses_rank  # position within ulysses group (0..R-1)

        timing = {}

        # ⓪ Scatter sequence across ALL GPUs
        q_shard = query[:, :, self.rank * S_local:(self.rank + 1) * S_local, :].contiguous()
        k_shard = key[:, :, self.rank * S_local:(self.rank + 1) * S_local, :].contiguous()
        v_shard = value[:, :, self.rank * S_local:(self.rank + 1) * S_local, :].contiguous()

        # ① Ulysses A2A within ulysses group (size R): seq→head
        #    [B, H, S/P, D] → [B, H/R, S/U, D]
        #    (R GPUs × S/P tokens = S/U full sequence per rank after A2A)
        t0 = time.time()
        q_u = _uniform_a2a_seq_to_head(q_shard, ulysses_g)
        k_u = _uniform_a2a_seq_to_head(k_shard, ulysses_g)
        v_u = _uniform_a2a_seq_to_head(v_shard, ulysses_g)
        if query.is_cuda:
            torch.cuda.synchronize()
        a2a_fwd_ms = (time.time() - t0) * 1000.0

        H_local = q_u.shape[1]  # H/R heads
        S_local_u = q_u.shape[2]  # S/U sequence

        # ② Seq-parallel K-Means within ring group (size U)
        #    Each GPU: [B*H_local, S/U, D], ring = U GPUs → full S context
        t1 = time.time()
        from svg.kmeans_utils import batch_kmeans_euclid_sp

        init_centroids = self._centroid_cache.get(layer_idx, None)
        init_qc = init_kc = None
        if init_centroids is not None:
            init_qc, init_kc = init_centroids
            init_qc = init_qc.reshape(B * H_local, self.num_qc, D)
            init_kc = init_kc.reshape(B * H_local, self.num_kc, D)

        qlabels, qcentroids, qc_sizes, _ = batch_kmeans_euclid_sp(
            q_u.reshape(B * H_local, S_local_u, D),
            n_clusters=self.num_qc, max_iters=3,
            init_centroids=init_qc, cp_group=ring_g,
        )
        klabels, kcentroids, kc_sizes, _ = batch_kmeans_euclid_sp(
            k_u.reshape(B * H_local, S_local_u, D),
            n_clusters=self.num_kc, max_iters=3,
            init_centroids=init_kc, cp_group=ring_g,
        )
        self._centroid_cache[layer_idx] = (qcentroids.detach(), kcentroids.detach())

        # Dynamic map from global centroids
        qc_v = qc_sizes.view(B, H_local, self.num_qc)
        kc_v = kc_sizes.view(B, H_local, self.num_kc)
        qcent_v = qcentroids.view(B, H_local, self.num_qc, D)
        kcent_v = kcentroids.view(B, H_local, self.num_kc, D)
        dynamic_map = identify_map_fn(qcent_v, kcent_v, qc_v, kc_v, self.top_p, self.min_kc_ratio)

        if query.is_cuda:
            torch.cuda.synchronize()
        kmeans_ms = (time.time() - t1) * 1000.0

        # ③ Attention in head-parallel + sequence-parallel layout
        t2 = time.time()

        if self.attention_mode == "ring_full":
            # Ring full attention: P2P rotate K/V within ring group
            is_sparse = "sparse" in self.ring_method
            attn_out = ring_full_attention(q_u, k_u, v_u, ring_g,
                                            ring_method=self.ring_method,
                                            qlabels=qlabels if is_sparse else None,
                                            klabels=klabels if is_sparse else None,
                                            dynamic_map=dynamic_map if is_sparse else None)
        else:
            # Block-sparse attention (APPROXIMATE within S/U context)
            qlabels_flat = qlabels.reshape(B * H_local, S_local_u)
            klabels_flat = klabels.reshape(B * H_local, S_local_u)
            q_perm, q_sorted = permute_fn(q_u, qlabels_flat, dim=2)
            k_perm, k_sorted = permute_fn(k_u, klabels_flat, dim=2)
            v_perm, _ = permute_fn(v_u, klabels_flat, dim=2, sorted_indices=k_sorted)

            if is_ear:
                from svg.kmeans_utils import identify_dynamic_map_estimated
                vcentroids = scatter_mean_fn(
                    v_perm.view(B, H_local, S_local_u, D),
                    kc_v,
                )
                estimate_map = identify_dynamic_map_estimated(
                    q_perm, k_perm, v_perm, qc_v, kc_v,
                    qcent_v, kcent_v, vcentroids.view(B, H_local, self.num_kc, D),
                    top_p=self.top_p, gamma=1, min_kc_ratio=0.05,
                ).contiguous()
                attn_perm = block_sparse_fn(
                    q_perm, k_perm, v_perm, kcent_v, vcentroids,
                    estimate_map, qc_v, kc_v, is_cpu=False,
                )
            else:
                attn_perm = block_sparse_fn(
                    q_perm, k_perm, v_perm, dynamic_map, qc_v, kc_v, is_cpu=False,
                )
            attn_out = inv_permute_fn(attn_perm, q_sorted, dim=2)

        if query.is_cuda:
            torch.cuda.synchronize()
        compute_ms = (time.time() - t2) * 1000.0

        # ④ Reverse Ulysses A2A (head→seq)
        t3 = time.time()
        output_shard = _uniform_a2a_head_to_seq(attn_out, ulysses_g)
        # Now: [B, H, S/P, D] — one rank's sequence chunk with all heads

        # ⑤ All-gather within base CP group to reconstruct full sequence (or identity for P=1)
        if self.cp_group is not None:
            gathered = [torch.empty_like(output_shard) for _ in range(P)]
            dist.all_gather(gathered, output_shard.contiguous(), group=self.cp_group)
            output = torch.cat(gathered, dim=2)  # [B, H, S_full, D]
        else:
            output = output_shard
        if query.is_cuda:
            torch.cuda.synchronize()
        a2a_rev_ms = (time.time() - t3) * 1000.0

        # Stats
        local_density, local_blocks, _ = _compute_per_head_burden(
            dynamic_map, qc_v, kc_v, Br=self.tile_br, Bc=self.tile_bc,
        )

        timing = {
            'rank': self.rank, 'step': self.step_count, 'layer': layer_idx,
            'mode': 'hybrid',
            'a2a_fwd_ms': a2a_fwd_ms,
            'kmeans_ms': kmeans_ms,
            'compute_ms': compute_ms,
            'a2a_rev_ms': a2a_rev_ms,
            'total_ms': a2a_fwd_ms + kmeans_ms + compute_ms + a2a_rev_ms,
            'local_heads': H_local,
            'avg_density': local_density.mean().item(),
            'total_blocks': int(local_blocks.sum().item()),
            'head_density': local_density.detach().cpu().tolist(),
            'head_blocks': local_blocks.detach().cpu().tolist(),
            'ulysses_size': U, 'ring_size': R,
        }
        self.timing_records.append(timing)
        self._log_timing(timing)

        if self.rank == 0 and self.step_count % 10 == 0:
            print(
                f"[SU-v3 hybrid] step={self.step_count:3d} L={layer_idx:2d} "
                f"U={U} R={R} heads={H_local:2d} a2af={a2a_fwd_ms:6.2f} "
                f"kms={kmeans_ms:6.2f} comp={compute_ms:7.2f} "
                f"a2ar={a2a_rev_ms:6.2f} (ms)", flush=True,
            )

        return output, timing

    # ------------------------------------------------------------------
    # Mode: Hybrid Balanced (balanced Ulysses A2A × Ring 2D mesh)
    # ------------------------------------------------------------------

    def _forward_hybrid_balanced(
        self, query, key, value, layer_idx, timestep,
        kmeans_step_fn, identify_map_fn, block_sparse_fn,
        permute_fn, inv_permute_fn,
        scatter_mean_fn, is_ear, is_full_attention,
    ) -> Tuple[torch.Tensor, Dict]:
        """Hybrid Balanced: K-Means (full group) → stats → balanced A2A → ring attn.

        Pipeline:
          ⓪ Scatter: 1D split → [B, H, S/P, D]
          ① K-Means: full cp_group, all H heads → centroids, dynamic_map
          ② Per-head stats → all-gather within ulysses group → balanced allocation
          ③ Balanced A2A: seq→head within ulysses group
          ④ Ring attention within ring group
          ⑤ Reverse balanced A2A: head→seq
          ⑥ All-gather within full cp_group → [B, H, S, D]
        """
        import time
        from svg.kmeans_utils import batch_kmeans_Euclid, batch_kmeans_euclid_sp

        B, H, S_full, D = query.shape
        P = self.world_size
        S_local = S_full // P

        # P=1 degenerate path — no communication
        if self.mesh is None:
            # Fall through to pure single-GPU; delegate to _forward_hybrid (P=1 path)
            return self._forward_hybrid(
                query, key, value, layer_idx, timestep,
                kmeans_step_fn, identify_map_fn, block_sparse_fn,
                permute_fn, inv_permute_fn,
                scatter_mean_fn, is_ear, is_full_attention,
            )

        U = self.ulysses_size
        R = self.ring_size
        ulysses_g = self.mesh.ulysses_group
        ring_g = self.mesh.ring_group
        r_rank = self.mesh.ulysses_rank  # position within ulysses group (0..R-1)
        heads_per_rank = H // R

        # Special case: R=1 → no ulysses A2A needed, pure ring
        if R == 1:
            return self._forward_ring(
                query, key, value, layer_idx, timestep,
                kmeans_step_fn, identify_map_fn, block_sparse_fn,
                permute_fn, inv_permute_fn,
                scatter_mean_fn, is_ear, is_full_attention,
            )

        timing = {}

        # ⓪ Scatter sequence across ALL GPUs
        q_shard = query[:, :, self.rank * S_local:(self.rank + 1) * S_local, :].contiguous()
        k_shard = key[:, :, self.rank * S_local:(self.rank + 1) * S_local, :].contiguous()
        v_shard = value[:, :, self.rank * S_local:(self.rank + 1) * S_local, :].contiguous()

        # ① K-Means: seq-parallel across FULL cp_group (all GPUs), all H heads.
        #    This ensures every rank sees the same global centroids → stats are
        #    comparable across different ulysses groups → same allocation everywhere.
        t0 = time.time()

        init_centroids = self._centroid_cache.get(layer_idx, None)
        init_qc = init_kc = None
        if init_centroids is not None:
            init_qc, init_kc = init_centroids
            init_qc = init_qc.reshape(B * H, self.num_qc, D)
            init_kc = init_kc.reshape(B * H, self.num_kc, D)

        qlabels, qcentroids, qc_sizes, _ = batch_kmeans_euclid_sp(
            q_shard.reshape(B * H, S_local, D),
            n_clusters=self.num_qc, max_iters=3,
            init_centroids=init_qc, cp_group=self.cp_group,
        )
        klabels, kcentroids, kc_sizes, _ = batch_kmeans_euclid_sp(
            k_shard.reshape(B * H, S_local, D),
            n_clusters=self.num_kc, max_iters=3,
            init_centroids=init_kc, cp_group=self.cp_group,
        )
        # Cache centroids for ALL H heads (balanced A2A redistributes heads)
        self._centroid_cache[layer_idx] = (qcentroids.detach(), kcentroids.detach())

        # Dynamic map + per-head stats from global centroids
        qc_v = qc_sizes.view(B, H, self.num_qc)
        kc_v = kc_sizes.view(B, H, self.num_kc)
        qcent_v = qcentroids.view(B, H, self.num_qc, D)
        kcent_v = kcentroids.view(B, H, self.num_kc, D)
        dynamic_map = identify_map_fn(qcent_v, kcent_v, qc_v, kc_v, self.top_p, self.min_kc_ratio)

        if query.is_cuda:
            torch.cuda.synchronize()
        kmeans_ms = (time.time() - t0) * 1000.0

        # ② Per-head stats → all-gather within ulysses group → allocation
        t_stats = time.time()
        local_density, local_blocks, local_tile = _compute_per_head_burden(
            dynamic_map, qc_v, kc_v, Br=self.tile_br, Bc=self.tile_bc,
        )
        # Slice to uniform share: each rank in the ulysses group contributes
        # stats for its H/R heads to the all-gather.
        start_h = r_rank * heads_per_rank
        end_h = (r_rank + 1) * heads_per_rank
        local_ids_t = torch.tensor(list(range(start_h, end_h)), device=query.device)

        global_density = _all_gather_stats(local_density[start_h:end_h], local_ids_t, H, ulysses_g)
        global_blocks = _all_gather_stats(local_blocks[start_h:end_h], local_ids_t, H, ulysses_g)
        global_tile = _all_gather_stats(local_tile[start_h:end_h], local_ids_t, H, ulysses_g)

        if self.alloc_metric == "sparsity":
            use_burden = (1.0 - global_density).tolist()
        elif self.alloc_metric == "tile_adjusted":
            use_burden = global_tile.tolist()
        else:
            use_burden = global_blocks.tolist()

        # Allocation across R ranks in the ulysses group
        idx_list, num_list = _solve_head_allocation(use_burden, R)
        src_num_list = [heads_per_rank] * R

        if query.is_cuda:
            torch.cuda.synchronize()
        stats_ms = (time.time() - t_stats) * 1000.0

        # ③ Balanced A2A within ulysses group: seq→head
        t2 = time.time()

        q_b = _balanced_a2a_seq_to_head(q_shard, ulysses_g, idx_list, num_list)
        k_b = _balanced_a2a_seq_to_head(k_shard, ulysses_g, idx_list, num_list)
        v_b = _balanced_a2a_seq_to_head(v_shard, ulysses_g, idx_list, num_list)

        H_local = q_b.shape[1]  # = num_list[r_rank]
        S_local_u = q_b.shape[2]  # = S_full / U

        # Redistribute K-Means labels (needed for block_sparse; computed regardless)
        qlabels_v = qlabels.reshape(B, H, S_local)
        klabels_v = klabels.reshape(B, H, S_local)
        qlabels_b = _balanced_a2a_seq_to_head(
            qlabels_v.unsqueeze(-1).to(q_shard.dtype), ulysses_g, idx_list, num_list,
        ).squeeze(-1).long()
        klabels_b = _balanced_a2a_seq_to_head(
            klabels_v.unsqueeze(-1).to(q_shard.dtype), ulysses_g, idx_list, num_list,
        ).squeeze(-1).long()

        # Slice dynamic_map / centroids for this rank's new head set
        my_start = sum(num_list[:r_rank])
        my_heads = idx_list[my_start:my_start + H_local]
        dynmap_local = dynamic_map[:, my_heads, :, :]
        qc_local = qc_v[:, my_heads, :]
        kc_local = kc_v[:, my_heads, :]
        qcent_local = qcent_v[:, my_heads, :, :]
        kcent_local = kcent_v[:, my_heads, :, :]

        if query.is_cuda:
            torch.cuda.synchronize()
        a2a_fwd_ms = (time.time() - t2) * 1000.0

        # ④ Ring attention within ring group
        t3 = time.time()

        if self.attention_mode == "ring_full":
            is_sparse = "sparse" in self.ring_method
            attn_out = ring_full_attention(q_b, k_b, v_b, ring_g,
                                           ring_method=self.ring_method,
                                           qlabels=qlabels_b.reshape(B * H_local, S_local_u) if is_sparse else None,
                                           klabels=klabels_b.reshape(B * H_local, S_local_u) if is_sparse else None,
                                           dynamic_map=dynmap_local if is_sparse else None)
        else:
            # Block-sparse attention (EAR or standard)
            qlabels_flat = qlabels_b.reshape(B * H_local, S_local_u).contiguous().long()
            klabels_flat = klabels_b.reshape(B * H_local, S_local_u).contiguous().long()
            q_perm, q_sorted = permute_fn(q_b, qlabels_flat, dim=2)
            k_perm, k_sorted = permute_fn(k_b, klabels_flat, dim=2)
            v_perm, _ = permute_fn(v_b, klabels_flat, dim=2, sorted_indices=k_sorted)

            if is_ear:
                from svg.kmeans_utils import identify_dynamic_map_estimated
                vcentroids = scatter_mean_fn(
                    v_perm.view(B, H_local, S_local_u, D), kc_local,
                )
                estimate_map = identify_dynamic_map_estimated(
                    q_perm, k_perm, v_perm, qc_local, kc_local,
                    qcent_local, kcent_local,
                    vcentroids.view(B, H_local, self.num_kc, D),
                    top_p=self.top_p, gamma=1, min_kc_ratio=0.05,
                ).contiguous()
                attn_perm = block_sparse_fn(
                    q_perm, k_perm, v_perm, kcent_local, vcentroids,
                    estimate_map, qc_local, kc_local, is_cpu=False,
                )
            else:
                attn_perm = block_sparse_fn(
                    q_perm, k_perm, v_perm,
                    dynmap_local, qc_local, kc_local, is_cpu=False,
                )
            attn_out = inv_permute_fn(attn_perm, q_sorted, dim=2)

        if query.is_cuda:
            torch.cuda.synchronize()
        compute_ms = (time.time() - t3) * 1000.0

        # ⑤ Reverse balanced A2A: head→seq
        t4 = time.time()
        output_shard = _balanced_a2a_head_to_seq(attn_out, ulysses_g, idx_list, num_list, H)
        # Now: [B, H, S/U, D] — all heads, partial sequence

        # ⑥ All-gather within full cp_group → reconstruct full sequence
        if self.cp_group is not None:
            gathered = [torch.empty_like(output_shard) for _ in range(P)]
            dist.all_gather(gathered, output_shard.contiguous(), group=self.cp_group)
            output = torch.cat(gathered, dim=2)  # [B, H, S_full, D]
        else:
            output = output_shard
        if query.is_cuda:
            torch.cuda.synchronize()
        a2a_rev_ms = (time.time() - t4) * 1000.0

        # Per-head stats for logging (after allocation, on local heads)
        _, logging_blocks, _ = _compute_per_head_burden(
            dynmap_local, qc_local, kc_local, Br=self.tile_br, Bc=self.tile_bc,
        )

        timing = {
            'rank': self.rank, 'step': self.step_count, 'layer': layer_idx,
            'mode': 'hybrid_balanced',
            'kmeans_ms': kmeans_ms, 'stats_ms': stats_ms,
            'a2a_fwd_ms': a2a_fwd_ms, 'compute_ms': compute_ms,
            'a2a_rev_ms': a2a_rev_ms,
            'total_ms': kmeans_ms + stats_ms + a2a_fwd_ms + compute_ms + a2a_rev_ms,
            'local_heads': H_local,
            'avg_density': local_density[start_h:end_h].mean().item(),
            'total_blocks': int(logging_blocks.sum().item()),
            'head_density': local_density[start_h:end_h].detach().cpu().tolist(),
            'head_blocks': logging_blocks.detach().cpu().tolist(),
            'ulysses_size': U, 'ring_size': R,
        }
        self.timing_records.append(timing)
        self._log_timing(timing)

        if self.rank == 0 and self.step_count % 10 == 0:
            print(
                f"[SU-v3 hybrid_bal] step={self.step_count:3d} L={layer_idx:2d} "
                f"U={U} R={R} heads={H_local:2d} kms={kmeans_ms:6.2f} "
                f"stats={stats_ms:6.2f} a2af={a2a_fwd_ms:6.2f} "
                f"comp={compute_ms:7.2f} a2ar={a2a_rev_ms:6.2f} (ms)",
                flush=True,
            )

        return output, timing

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _log_timing(self, record: Dict):
        """Write a timing record to the logging file (if configured)."""
        if self.logging_file is not None:
            import json, os
            log_path = os.path.abspath(self.logging_file)
            log_dir = os.path.dirname(log_path)
            if log_dir:
                os.makedirs(log_dir, exist_ok=True)
            try:
                line = json.dumps(record, default=str)
            except (TypeError, ValueError) as e:
                # Fallback: convert non-serializable values to strings
                import copy
                safe = {}
                for k, v in record.items():
                    try:
                        json.dumps({k: v})
                        safe[k] = v
                    except (TypeError, ValueError):
                        safe[k] = str(v)
                line = json.dumps(safe, default=str)
            with open(log_path, "a") as f:
                f.write(line + "\n")
                f.flush()

    def get_balanced_loads(self) -> Optional[Dict]:
        """Return per-rank compute-time distribution for the latest step."""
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
        """Print timing summary across all steps."""
        import numpy as np
        recs = self.timing_records
        if not recs:
            print("[SU-v3] no timing records.")
            return

        # Group by mode
        for mode in ["ulysses_standard", "ulysses_balanced", "ring", "hybrid"]:
            mode_recs = [r for r in recs if r.get('mode') == mode]
            if not mode_recs:
                continue
            comps = [r['compute_ms'] for r in mode_recs]
            totals = [r['total_ms'] for r in mode_recs]
            print(f"\n  [{mode}] {len(mode_recs)} steps | "
                  f"compute: mean={np.mean(comps):.2f} max={np.max(comps):.2f} min={np.min(comps):.2f} ms | "
                  f"total: mean={np.mean(totals):.2f} max={np.max(totals):.2f} ms")

        loads = self.get_balanced_loads()
        if loads:
            print(f"\n  Last step (#{loads['step']}) per-rank compute:")
            for r, t in sorted(loads['per_rank_compute_ms'].items()):
                bar = '█' * int(t / (loads['max_ms'] + 1e-8) * 30)
                print(f"    Rank {r}: {t:8.2f}ms {bar}")
            print(f"  Imbalance: {loads['imbalance_ratio']:.3f}x  std: {loads['std_ms']:.2f}ms")

    def clear_cache(self):
        """Release centroid cache and timing records."""
        self._centroid_cache.clear()
        self.timing_records.clear()
        self._per_head_records.clear()
        self.step_count = 0

    def print_per_head_summary(self):
        """Print per-head attention timing summary across all recorded steps/layers.

        Handles variable-length per_head_ms (balanced mode may assign different
        head counts per step).
        """
        import numpy as np
        recs = self._per_head_records
        if not recs:
            print("[SU-v3] No per-head timing records (use --su_v3_per_head_timing).")
            return

        # Collect all per_head_ms, tracking local-head-position stats
        all_vals = []           # flat list of all per-head measurements
        max_heads = 0
        for r in recs:
            if 'per_head_ms' in r:
                ph = r['per_head_ms']
                all_vals.extend(ph)
                max_heads = max(max_heads, len(ph))
        if not all_vals:
            print("[SU-v3] No per-head data in timing records.")
            return

        N_recs = len(recs)
        all_arr = np.array(all_vals)

        # Group by local head position (index within the rank's assignment)
        # In balanced mode, the same local index h may map to different global
        # heads across steps, but the local distribution still matters.
        by_local_head = [[] for _ in range(max_heads)]
        for r in recs:
            if 'per_head_ms' in r:
                for h, ms in enumerate(r['per_head_ms']):
                    by_local_head[h].append(ms)

        print(f"\n{'='*80}")
        print(f"  V3 Per-Head Attention Timing Summary")
        print(f"  Records: {N_recs}  Max local heads: {max_heads}  "
              f"Total measurements: {len(all_vals)}")
        print(f"{'='*80}")

        head_mean = np.array([np.mean(v) for v in by_local_head if v])
        head_median = np.array([np.median(v) for v in by_local_head if v])
        head_std = np.array([np.std(v) for v in by_local_head if v])
        head_min = np.array([np.min(v) for v in by_local_head if v])
        head_max = np.array([np.max(v) for v in by_local_head if v])
        head_cv = head_std / np.maximum(head_mean, 1e-8) * 100
        head_counts = np.array([len(v) for v in by_local_head if v])

        H_loc = len(head_mean)
        slowest = int(head_mean.argmax())
        fastest = int(head_mean.argmin())

        print(f"\n  {'Slot':>5s} {'N':>6s} | {'Mean':>10s} {'Median':>9s} "
              f"{'Min':>9s} {'Max':>9s} {'Std':>7s} {'CV':>6s} | {'Bar (mean)':>30s}")
        print("  " + "-" * 100)

        bar_max = head_mean.max()
        for h in range(H_loc):
            bar_len = int(head_mean[h] / max(bar_max, 1e-8) * 30)
            bar = '█' * bar_len
            tag = ""
            if h == slowest: tag = " <-- SLOWEST"
            elif h == fastest: tag = " <-- FASTEST"
            n_ms = head_counts[h]
            print(f"  H{h:03d} | {n_ms:5d} | {head_mean[h]:10.3f} {head_median[h]:9.3f} "
                  f"{head_min[h]:9.3f} {head_max[h]:9.3f} "
                  f"{head_std[h]:6.3f} {head_cv[h]:5.1f}% | {bar}{tag}")

        print(f"\n  All records aggregated ({len(all_vals)} points):")
        print(f"    Mean ± std:   {all_arr.mean():.3f} ± {all_arr.std():.3f} ms")
        print(f"    Median:        {np.median(all_arr):.3f} ms")
        print(f"    Min / Max:     {all_arr.min():.3f} / {all_arr.max():.3f} ms")
        print(f"    P5 / P95:      {np.percentile(all_arr,5):.3f} / {np.percentile(all_arr,95):.3f} ms")
        if H_loc > 0:
            print(f"    Head imbalance: {head_mean.max()/max(head_mean.min(),1e-8):.2f}x "
                  f"(max/mean_min, by local slot)")
        print()


# ═══════════════════════════════════════════════════════════════════════════════
# Factory function
# ═══════════════════════════════════════════════════════════════════════════════


def create_sparse_ulysses_v3_attention(
    cp_group,
    num_heads: int,
    head_dim: int,
    mode: str = "ulysses_balanced",
    ulysses_size: int = None,
    ring_size: int = None,
    num_q_centroids: int = 50,
    num_k_centroids: int = 200,
    top_p: float = 0.9,
    min_kc_ratio: float = 0.0,
    alloc_metric: str = "active_blocks",
    attention_mode: str = "block_sparse",
    ring_method: str = "p2p_seq",
    tile_br: int = 64,
    tile_bc: int = 128,
    logging_file: str = None,
    per_head_timing: bool = False,
) -> SparseUlyssesV3Attention:
    """Create a SparseUlyssesV3Attention instance.

    Args:
        cp_group: NCCL process group (None for P=1 / single-GPU).
        num_heads: Total number of attention heads.
        head_dim: Dimension per head.
        mode: One of ``"ulysses_standard"``, ``"ulysses_balanced"``, ``"ring"``, ``"hybrid"``.
        ulysses_size: Ulysses group size (only for hybrid mode).
        ring_size: Ring group size (only for hybrid mode).
        num_q_centroids: Number of Q clusters for K-Means.
        num_k_centroids: Number of K clusters for K-Means.
        top_p: Top-p threshold for dynamic block selection.
        min_kc_ratio: Minimum fraction of key clusters to always retain.
        alloc_metric: ``"active_blocks"`` | ``"sparsity"`` | ``"tile_adjusted"``.
        attention_mode: ``"block_sparse"`` | ``"ring_full"``.
        tile_br, tile_bc: FA2 tile sizes for burden estimation.
        logging_file: Path to JSONL log file for timing records.

    Returns:
        Configured SparseUlyssesV3Attention instance.
    """
    return SparseUlyssesV3Attention(
        cp_group=cp_group,
        num_heads=num_heads,
        head_dim=head_dim,
        mode=mode,
        ulysses_size=ulysses_size,
        ring_size=ring_size,
        num_q_centroids=num_q_centroids,
        num_k_centroids=num_k_centroids,
        top_p=top_p,
        min_kc_ratio=min_kc_ratio,
        alloc_metric=alloc_metric,
        attention_mode=attention_mode,
        ring_method=ring_method,
        tile_br=tile_br,
        tile_bc=tile_bc,
        logging_file=logging_file,
        per_head_timing=per_head_timing,
    )
