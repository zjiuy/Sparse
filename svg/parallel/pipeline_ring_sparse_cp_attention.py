"""
Pipelined Ring Sparse Context Parallel Attention — Comm/Compute Overlapped.

Builds on ring_sparse_cp_attention.py. Adds communication/computation overlap:

    For each ring step s (block src = (my_rank - s) % world_size):
        • issue the async P2P send/recv of the NEXT block's sparse KV packet
        • WHILE that is in flight, run block-local flashinfer attention on the
          CURRENT block, producing partial output o_s and log-sum-exp lse_s
        • merge (o_s, lse_s) into running (o, lse) with online softmax
        • wait on the P2P, swap buffers, advance

Uses SVG's flashinfer for block-local attention.

Interface:
    attn = PipelineRingSparseCPAttention(layer_id, comm_manager)
    output = attn(q, k, v, activated_indices, scale=scale)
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
    _merge_online,
    _block_attention_flashinfer,
    _STREAM_ALIGN,
)
from .ring_sparse_cp_attention import (
    _ring_build_union,
    _ring_exchange_sized,
    _block_packet_meta,
)
from ..timer import time_logging_decorator


# ═══════════════════════════════════════════════════════════════════════════════
# Pipeline Ring Sparse Attention (autograd Function)
# ═══════════════════════════════════════════════════════════════════════════════


class PipelineRingSparseAttnFunction(torch.autograd.Function):
    """Streaming ring sparse attention with comm/compute overlap.

    For each ring step:
      1. Issue async P2P send/recv of NEXT block's sparse KV packet
      2. While in flight, compute flashinfer attention on CURRENT block
      3. Merge partial output with online softmax
      4. Wait on P2P, swap buffers
    """

    @staticmethod
    def forward(ctx, q, k, v, activated_indices, group, scale):
        B, H, local_seq_len, D = q.shape
        device = q.device
        world_size = 1 if group is None else dist.get_world_size(group)
        my_rank = 0 if group is None else dist.get_rank(group)
        send_to = recv_from = None
        if world_size > 1:
            send_to, recv_from = _ring_neighbors(group)

        # ── Pad Q ───────────────────────────────────────────────────────
        padded_seq_len = (
            (local_seq_len + _STREAM_ALIGN - 1) // _STREAM_ALIGN
        ) * _STREAM_ALIGN
        pad_len = padded_seq_len - local_seq_len
        q_padded = q if pad_len == 0 else torch.nn.functional.pad(q, (0, 0, 0, pad_len))

        # ── Online-softmax state ────────────────────────────────────────
        acc = torch.zeros(B, H, padded_seq_len, D, dtype=torch.float32, device=device)
        m_run = torch.full(
            (B, H, padded_seq_len), float("-inf"), dtype=torch.float32, device=device
        )
        l_run = torch.zeros((B, H, padded_seq_len), dtype=torch.float32, device=device)

        # ── Global demand union ─────────────────────────────────────────
        if world_size > 1:
            union_mask = _ring_build_union(
                activated_indices, world_size, my_rank, send_to, recv_from, group,
            )
        else:
            union_mask = activated_indices

        def _union_block(src):
            lo, hi = src * local_seq_len, (src + 1) * local_seq_len
            return union_mask[:, :, lo:hi]

        # ── Build sparse packets for all blocks ─────────────────────────
        def _build_packet(src):
            """Pack union rows of block `src` into sparse packet [rows, D]."""
            blk_mask = _union_block(src)
            slot, rows, sb, sh, ss = _block_packet_meta(
                blk_mask, B, H, local_seq_len, device,
            )
            if rows == 0:
                return (
                    torch.empty(0, D, dtype=k.dtype, device=device),
                    torch.empty(0, D, dtype=v.dtype, device=device),
                    slot, rows,
                )
            bh = sb * H + sh
            block_flat = bh * local_seq_len + ss
            pk = k.reshape(-1, D)[block_flat].contiguous()
            pv = v.reshape(-1, D)[block_flat].contiguous()
            return pk, pv, slot, rows

        packets = [_build_packet(r) for r in range(world_size)]

        # ── Current = own block ─────────────────────────────────────────
        cur_k, cur_v, cur_slot, cur_rows = packets[my_rank]

        for step in range(world_size):
            src = (my_rank - step) % world_size

            # Kick off NEXT block's transfer BEFORE compute (prefetch)
            reqs = None
            recv_k = recv_v = None
            if world_size > 1 and step < world_size - 1:
                nxt = (my_rank - (step + 1)) % world_size
                nxt_k, nxt_v, nxt_slot, nxt_rows = packets[nxt]
                recv_k = torch.empty(nxt_rows, D, dtype=k.dtype, device=device)
                recv_v = torch.empty(nxt_rows, D, dtype=v.dtype, device=device)
                ops = [
                    dist.P2POp(dist.isend, cur_k.contiguous(), send_to, group),
                    dist.P2POp(dist.isend, cur_v.contiguous(), send_to, group),
                    dist.P2POp(dist.irecv, recv_k, recv_from, group),
                    dist.P2POp(dist.irecv, recv_v, recv_from, group),
                ]
                reqs = dist.batch_isend_irecv(ops)

            # ── Compute attention on current block ──────────────────────
            if cur_rows > 0:
                my_mask = activated_indices[
                    :, :, src * local_seq_len : (src + 1) * local_seq_len
                ]
                mb, mh, ms = torch.where(my_mask)
                n_act = my_mask.sum(dim=-1)

                if mb.numel() > 0 and int(n_act.max().item()) > 0:
                    M_blk = int(n_act.max().item())
                    my_packet_rows = cur_slot[mb, mh, ms]  # packet-row per activated pos

                    # Build [B, H, M_blk, D] from sparse packet rows
                    blk_k = torch.zeros(B, H, M_blk, D, dtype=k.dtype, device=device)
                    blk_v = torch.zeros_like(blk_k)

                    my_bh = mb * H + mh
                    # Fill positions using cumcount per (b,h)
                    fill_pos = torch.zeros(B * H, dtype=torch.int64, device=device)
                    for i in range(len(mb)):
                        bh_idx = int(my_bh[i])
                        pos = int(fill_pos[bh_idx])
                        blk_k[mb[i], mh[i], pos, :] = cur_k[my_packet_rows[i]]
                        blk_v[mb[i], mh[i], pos, :] = cur_v[my_packet_rows[i]]
                        fill_pos[bh_idx] = pos + 1

                    o_s, lse_s = _block_attention_flashinfer(
                        q_padded, blk_k, blk_v, n_act, scale, padded_seq_len,
                    )
                    empty = (n_act.sum(dim=-1) == 0).unsqueeze(-1).expand(B, H, padded_seq_len)
                    lse_s = torch.where(
                        empty, torch.full_like(lse_s, float("-inf")), lse_s
                    )
                    o_s = torch.where(
                        empty.unsqueeze(-1), torch.zeros_like(o_s), o_s
                    )
                else:
                    o_s = torch.zeros(
                        B, H, padded_seq_len, D, dtype=torch.float32, device=device
                    )
                    lse_s = torch.full(
                        (B, H, padded_seq_len), float("-inf"),
                        dtype=torch.float32, device=device,
                    )
            else:
                o_s = torch.zeros(
                    B, H, padded_seq_len, D, dtype=torch.float32, device=device
                )
                lse_s = torch.full(
                    (B, H, padded_seq_len), float("-inf"),
                    dtype=torch.float32, device=device,
                )

            # ── Merge ──────────────────────────────────────────────────
            acc, m_run, l_run = _merge_online(acc, m_run, l_run, o_s, lse_s)

            # ── Wait for prefetch ───────────────────────────────────────
            if reqs is not None:
                for req in reqs:
                    req.wait()
                cur_k, cur_v = recv_k, recv_v
                cur_slot = packets[nxt][2]
                cur_rows = packets[nxt][3]

        # ── Finalise ────────────────────────────────────────────────────
        l_safe = torch.where(l_run == 0.0, torch.ones_like(l_run), l_run)
        output = (acc / l_safe.unsqueeze(-1)).to(q.dtype)
        if pad_len > 0:
            output = output[:, :, :local_seq_len, :]

        ctx.save_for_backward(q, k, v, activated_indices)
        ctx.group = group
        ctx.scale = scale
        return output

    @staticmethod
    def backward(ctx, grad_output):
        q, k, v, activated_indices = ctx.saved_tensors
        group = ctx.group
        scale = ctx.scale
        B, H, local_seq_len, D = q.shape

        q_ = q.detach().requires_grad_(True)
        k_ = k.detach().requires_grad_(True)
        v_ = v.detach().requires_grad_(True)

        with torch.enable_grad():
            # Use RingSparseKVGather + dense flashinfer for backward
            from .ring_sparse_cp_attention import RingSparseKVGatherFunction

            gathered_k, gathered_v = RingSparseKVGatherFunction.apply(
                k_, v_, activated_indices, group
            )
            n_act = activated_indices.sum(dim=-1)
            padded_seq_len = (
                (local_seq_len + _STREAM_ALIGN - 1) // _STREAM_ALIGN
            ) * _STREAM_ALIGN
            pad_len = padded_seq_len - local_seq_len
            q_padded = (
                q_ if pad_len == 0
                else torch.nn.functional.pad(q_, (0, 0, 0, pad_len))
            )
            out, _ = _block_attention_flashinfer(
                q_padded, gathered_k, gathered_v, n_act, scale, padded_seq_len,
            )
            if pad_len > 0:
                out = out[:, :, :local_seq_len, :]

        torch.autograd.backward(out, grad_output)
        return q_.grad, k_.grad, v_.grad, None, None, None


# ═══════════════════════════════════════════════════════════════════════════════
# Module
# ═══════════════════════════════════════════════════════════════════════════════


class PipelineRingSparseCPAttention(nn.Module):
    """Pipeline Ring Sparse Context-Parallel Attention.

    Comm/compute overlapped ring attention with sparse KV payload.
    Uses SVG's flashinfer for block-local attention.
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

    @time_logging_decorator("Level 2 - pipeline ring sparse cp attention")
    def forward(self, q, k, v, activated_indices, scale=None):
        if scale is None:
            scale = q.shape[-1] ** -0.5
        group = self.comm_group
        with record_function("pipeline_ring_sparse_cp__attn"):
            output = PipelineRingSparseAttnFunction.apply(
                q, k, v, activated_indices, group, scale,
            )
        return output

    def clear_cache(self):
        pass
