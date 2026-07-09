"""
Ring Sparse Context Parallel Attention — Ring KV Passing with SPARSE Payload.

Variant of ring_cp_attention.py. The ONLY difference is the communication payload:

    ring_cp_attention.py        →  rotates the FULL local KV block every step
                                    (dense: [B, H, local_seq_len, D])

    ring_sparse_cp_attention.py  →  rotates only the SPARSE "key" KV — the union of
                                    tokens that any (rank, b, h) activates in that
                                    block. Payload shrinks with sparsity.

Sparse ring gather:
    Each device keeps Q local. Instead of sending its whole KV block, an owner
    device sends only the *activated union* of its block. This union is determined
    by OR-reducing all ranks' demand masks via PURE point-to-point ring (no
    all_reduce / all_gather).

Interface (identical to RingCPAttention / SparseCPAttention):
    ring_attn = RingSparseCPAttention(layer_id, comm_manager)
    output    = ring_attn(q, k, v, activated_indices, scale=scale)
"""

import torch
import torch.distributed as dist
import torch.nn as nn

try:
    from torch.profiler import record_function
except ImportError:
    from contextlib import nullcontext as record_function

from .comm_group import CommGroupManager
from .ring_cp_attention import (
    _ring_neighbors,
    _within_block_offsets,
    _block_attention_flashinfer,
)
from ..timer import time_logging_decorator


# ═══════════════════════════════════════════════════════════════════════════════
# Ring sparse communication helpers
# ═══════════════════════════════════════════════════════════════════════════════


def _ring_exchange_sized(send_tensors, recv_shapes, send_to, recv_from, group):
    """Send tensors to send_to, receive tensors of recv_shapes from recv_from.

    Pure point-to-point (isend/irecv) — no collective. recv_shapes are the
    already-known receive sizes (learned during the mask ring).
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


def _ring_build_union(local_mask, world_size, my_rank, send_to, recv_from, group):
    """Compute the GLOBAL activation union [B, H, S] (OR of every rank's demand mask)
    using ONLY point-to-point communication — no all_reduce / all_gather.

    Returns:
        union_mask: [B, H, S] bool — global demand (identical on every rank).
    """
    if world_size == 1:
        return local_mask.clone()

    acc = local_mask.to(torch.uint8).contiguous()
    cur = acc.clone()
    for _ in range(world_size - 1):
        recv = torch.empty_like(cur)
        ops = [
            dist.P2POp(dist.isend, cur.contiguous(), send_to, group),
            dist.P2POp(dist.irecv, recv, recv_from, group),
        ]
        for req in dist.batch_isend_irecv(ops):
            req.wait()
        cur = recv
        acc |= cur
    return acc.bool()


def _block_packet_meta(union_block_mask, B, H, local_seq_len, device):
    """Metadata for one block's sparse union packet.

    Returns:
        slot: [B, H, local_seq_len] int64 — packet-row index (-1 if not in union)
        rows: int — total union rows in this block
        sb, sh, ss: the where() triples (bh non-decreasing)
    """
    sb, sh, ss = torch.where(union_block_mask)
    bh = sb * H + sh
    within = _within_block_offsets(bh)
    counts = torch.bincount(bh, minlength=B * H)
    group_start = torch.zeros(B * H, dtype=torch.int64, device=device)
    if B * H > 1:
        group_start[1:] = torch.cumsum(counts, 0)[:-1]
    packet_row = group_start[bh] + within
    rows = int(bh.numel())
    slot = torch.full((B, H, local_seq_len), -1, dtype=torch.int64, device=device)
    if rows > 0:
        slot[sb, sh, ss] = packet_row
    return slot, rows, sb, sh, ss


# ═══════════════════════════════════════════════════════════════════════════════
# Ring SPARSE KV gather (autograd Function)
# ═══════════════════════════════════════════════════════════════════════════════


class RingSparseKVGatherFunction(torch.autograd.Function):
    """Gather activated KV via ring passing of a SPARSE payload.

    Forward:
        1. OR-reduce activated_indices → union_mask (global demand)
        2. Pack local block into sparse packet = union rows
        3. Rotate sparse packet around the ring, extracting needed rows

    Backward:
        Scatter d(gathered) to global KV → ring-sum gradient → unpack to local
    """

    @staticmethod
    def forward(ctx, k, v, activated_indices, group):
        B, H, local_seq_len, D = k.shape
        device = k.device

        world_size = 1 if group is None else dist.get_world_size(group)
        my_rank = 0 if group is None else dist.get_rank(group)
        if world_size > 1:
            send_to, recv_from = _ring_neighbors(group)

        # ── Global demand union (OR across ranks, PURE point-to-point) ──
        if world_size > 1:
            union_mask = _ring_build_union(
                activated_indices, world_size, my_rank, send_to, recv_from, group,
            )
        else:
            union_mask = activated_indices

        num_activated = activated_indices.sum(dim=-1)  # [B, H]
        M = int(num_activated.max().item()) if num_activated.numel() else 0

        gathered_k = torch.zeros(B, H, M, D, dtype=k.dtype, device=device)
        gathered_v = torch.zeros_like(gathered_k)

        def _union_block(src):
            lo, hi = src * local_seq_len, (src + 1) * local_seq_len
            return union_mask[:, :, lo:hi]

        def _pack_block(src, kk, vv):
            m = _union_block(src)
            sb, sh, ss = torch.where(m)
            bh = sb * H + sh
            within = _within_block_offsets(bh)
            counts = torch.bincount(bh, minlength=B * H)
            group_start = torch.zeros(B * H, dtype=torch.int64, device=device)
            if B * H > 1:
                group_start[1:] = torch.cumsum(counts, 0)[:-1]
            packet_row = group_start[bh] + within
            rows = int(bh.numel())

            slot = torch.full((B, H, local_seq_len), -1, dtype=torch.int64, device=device)
            if rows > 0:
                slot[sb, sh, ss] = packet_row

            if kk is None:
                return None, None, slot, rows
            block_flat = bh * local_seq_len + ss
            pk = kk.reshape(-1, D)[block_flat].contiguous()
            pv = vv.reshape(-1, D)[block_flat].contiguous()
            return pk, pv, slot, rows

        # ── Initialise with own block ──
        cur_k, cur_v, _own_slot, _own_rows = _pack_block(my_rank, k, v)

        counters = torch.zeros(B * H, dtype=torch.int64, device=device)

        for step in range(world_size):
            src = (my_rank - step) % world_size
            _pk, _pv, slot, _rows = _pack_block(src, None, None)

            # Extract rows THIS rank activates from the union packet
            my_mask = activated_indices[
                :, :, src * local_seq_len : (src + 1) * local_seq_len
            ]
            mb, mh, ms = torch.where(my_mask)
            if mb.numel() > 0:
                my_bh = mb * H + mh
                my_within = _within_block_offsets(my_bh)
                dst = counters[my_bh] + my_within
                lin = my_bh * M + dst
                lin_src = slot[mb, mh, ms]

                gathered_k.view(-1, D)[lin] = cur_k[lin_src]
                gathered_v.view(-1, D)[lin] = cur_v[lin_src]

                counters += torch.bincount(my_bh, minlength=B * H)

            # Rotate sparse packet
            if world_size > 1 and step < world_size - 1:
                nxt = (my_rank - (step + 1)) % world_size
                nxt_rows = int(_union_block(nxt).sum().item())
                cur_k, cur_v = _ring_exchange_sized(
                    [cur_k, cur_v],
                    [(nxt_rows, D), (nxt_rows, D)],
                    send_to, recv_from, group,
                )

        ctx.k_shape = (B, H, local_seq_len, D)
        ctx.M = M
        ctx.group = group
        ctx.dtype = k.dtype
        ctx.activated_indices = activated_indices
        ctx.union_mask = union_mask
        return gathered_k, gathered_v

    @staticmethod
    def backward(ctx, grad_gathered_k, grad_gathered_v):
        B, H, local_seq_len, D = ctx.k_shape
        group = ctx.group
        device = grad_gathered_k.device
        M = ctx.M
        activated_indices = ctx.activated_indices
        union_mask = ctx.union_mask

        world_size = 1 if group is None else dist.get_world_size(group)
        my_rank = 0 if group is None else dist.get_rank(group)
        if world_size > 1:
            send_to, recv_from = _ring_neighbors(group)

        def _union_block(src):
            lo, hi = src * local_seq_len, (src + 1) * local_seq_len
            return union_mask[:, :, lo:hi]

        counters = torch.zeros(B * H, dtype=torch.int64, device=device)

        # Initialise grad packet for own block
        own_slot, own_rows, _ob, _oh, _os = _block_packet_meta(
            _union_block(my_rank), B, H, local_seq_len, device,
        )
        cur_dk = torch.zeros(own_rows, D, dtype=ctx.dtype, device=device)
        cur_dv = torch.zeros_like(cur_dk)

        for step in range(world_size):
            src = (my_rank - step) % world_size
            slot, rows, sb, sh, ss = _block_packet_meta(
                _union_block(src), B, H, local_seq_len, device,
            )

            my_mask = activated_indices[
                :, :, src * local_seq_len : (src + 1) * local_seq_len
            ]
            mb, mh, msp = torch.where(my_mask)
            if mb.numel() > 0:
                my_bh = mb * H + mh
                my_within = _within_block_offsets(my_bh)
                gathered_lin = my_bh * M + (counters[my_bh] + my_within)
                packet_row = slot[mb, mh, msp]
                cur_dk.index_add_(0, packet_row, grad_gathered_k.view(-1, D)[gathered_lin])
                cur_dv.index_add_(0, packet_row, grad_gathered_v.view(-1, D)[gathered_lin])
                counters += torch.bincount(my_bh, minlength=B * H)

            if world_size > 1 and step < world_size - 1:
                nxt = (my_rank - (step + 1)) % world_size
                nxt_rows = int(_union_block(nxt).sum().item())
                recv_dk, recv_dv = _ring_exchange_sized(
                    [cur_dk, cur_dv],
                    [(nxt_rows, D), (nxt_rows, D)],
                    send_to, recv_from, group,
                )
                cur_dk, cur_dv = recv_dk, recv_dv

        # One final rotation returns accumulated packet to owner → unpack to local grad
        if world_size > 1:
            own_rows_now = int(_union_block(my_rank).sum().item())
            cur_dk, cur_dv = _ring_exchange_sized(
                [cur_dk, cur_dv],
                [(own_rows_now, D), (own_rows_now, D)],
                send_to, recv_from, group,
            )

        grad_k = torch.zeros(B, H, local_seq_len, D, dtype=ctx.dtype, device=device)
        grad_v = torch.zeros_like(grad_k)

        own_slot2, own_rows2, ob, oh, os_ = _block_packet_meta(
            _union_block(my_rank), B, H, local_seq_len, device,
        )
        if own_rows2 > 0:
            rowsidx = own_slot2[ob, oh, os_]
            local_lin = (ob * H + oh) * local_seq_len + os_
            grad_k.view(-1, D)[local_lin] = cur_dk[rowsidx]
            grad_v.view(-1, D)[local_lin] = cur_dv[rowsidx]

        return grad_k, grad_v, None, None


# ═══════════════════════════════════════════════════════════════════════════════
# Module
# ═══════════════════════════════════════════════════════════════════════════════


class RingSparseCPAttention(nn.Module):
    """Ring Sparse Context-Parallel Attention.

    Collects activated KV via ring passing of a SPARSE payload (owner sends only
    the union of tokens any query needs from its block). Uses SVG's flashinfer for
    the dense attention over gathered KV.
    """

    def __init__(self, layer_id: int, comm_manager: CommGroupManager = None):
        super().__init__()
        self.layer_id = layer_id
        self.comm_manager = comm_manager

    @property
    def comm_group(self):
        if self.comm_manager is None:
            return None
        return self.comm_manager.get_comm_group(self.layer_id)

    @time_logging_decorator("Level 2 - ring sparse cp attention")
    def forward(self, q, k, v, activated_indices, scale=None):
        B, H, local_seq_len, D = q.shape

        if scale is None:
            scale = D ** -0.5

        # ── Step 1: Ring sparse KV gather ────────────────────────────────
        with record_function("ring_sparse_cp__kv_gather"):
            gathered_k, gathered_v = RingSparseKVGatherFunction.apply(
                k, v, activated_indices, self.comm_group,
            )

        M = gathered_k.shape[2]
        num_activated = activated_indices.sum(dim=-1)

        # ── Step 2: Dense flashinfer attention over gathered KV ──────────
        with record_function("ring_sparse_cp__dense_attn"):
            output, _ = _block_attention_flashinfer(
                q, gathered_k, gathered_v, num_activated, scale, local_seq_len,
            )

        return output

    def clear_cache(self):
        pass
