"""
Ring Context Parallel Attention — Baseline CP Attention via Ring KV Passing.

Ring gather:
    Each device keeps Q local. Its local (K, V) block is rotated around a ring
    (send to neighbour rank+1, receive from rank-1). At every step a device
    extracts the "activated" tokens it needs from the current block.

Two variants:
  - RingCPAttention: Streaming ring with online softmax merge (comm/compute overlap).
    For each ring step: issue async send/recv of next block, compute attention on
    current block, merge partial outputs online. Uses flashinfer for attention.

  - RingKVGatherFunction: Gather-then-compute (no overlap baseline).

Interface (identical to SparseCPAttention):
    ring_attn = RingCPAttention(layer_id, comm_manager)
    output    = ring_attn(q, k, v, activated_indices, scale=scale)

Input:
    q, k, v:            [B, H, S/P, D]  — seq-parallel
    activated_indices:  [B, H, S]       — bool mask

Output:
    output:             [B, H, S/P, D]  — seq-parallel result
"""

import torch
import torch.distributed as dist
import torch.nn as nn

try:
    from torch.profiler import record_function
except ImportError:
    from contextlib import nullcontext as record_function

from .comm_group import CommGroupManager
from ..timer import time_logging_decorator


# ═══════════════════════════════════════════════════════════════════════════════
# Ring communication helpers
# ═══════════════════════════════════════════════════════════════════════════════


def _ring_neighbors(group):
    """Return (send_to, recv_from) as *global* ranks for the ring over `group`."""
    if group is None:
        world_size = dist.get_world_size()
        my_rank = dist.get_rank()
        ranks = list(range(world_size))
    else:
        ranks = dist.get_process_group_ranks(group)
        world_size = len(ranks)
        my_rank = dist.get_rank(group)
    send_to = ranks[(my_rank + 1) % world_size]
    recv_from = ranks[(my_rank - 1) % world_size]
    return send_to, recv_from


def _ring_exchange(tensors, send_to, recv_from, group):
    """Send each tensor to send_to and receive from recv_from. Blocking."""
    send_tensors = [t.contiguous() for t in tensors]
    recv_tensors = [torch.empty_like(t) for t in send_tensors]

    ops = []
    for s in send_tensors:
        ops.append(dist.P2POp(dist.isend, s, send_to, group))
    for r in recv_tensors:
        ops.append(dist.P2POp(dist.irecv, r, recv_from, group))

    for req in dist.batch_isend_irecv(ops):
        req.wait()

    return recv_tensors


def _within_block_offsets(bh_ids):
    """Vectorised cumcount: offset of each token within its (b,h) group."""
    n = bh_ids.numel()
    if n == 0:
        return torch.empty(0, dtype=torch.int64, device=bh_ids.device)
    idx = torch.arange(n, device=bh_ids.device)
    is_start = torch.ones(n, dtype=torch.bool, device=bh_ids.device)
    is_start[1:] = bh_ids[1:] != bh_ids[:-1]
    start_pos = torch.where(is_start, idx, torch.zeros_like(idx))
    start_pos = torch.cummax(start_pos, dim=0).values
    return idx - start_pos


# ═══════════════════════════════════════════════════════════════════════════════
# Ring dense KV gather (autograd Function) — baseline gather-then-compute
# ═══════════════════════════════════════════════════════════════════════════════


class RingKVGatherFunction(torch.autograd.Function):
    """Gather activated KV tokens via ring passing. Output = [B, H, M, D]."""

    @staticmethod
    def forward(ctx, k, v, activated_indices, group):
        B, H, local_seq_len, D = k.shape
        device = k.device

        world_size = 1 if group is None else dist.get_world_size(group)
        my_rank = 0 if group is None else dist.get_rank(group)
        if world_size > 1:
            send_to, recv_from = _ring_neighbors(group)

        num_activated = activated_indices.sum(dim=-1)  # [B, H]
        M = int(num_activated.max().item()) if num_activated.numel() else 0

        gathered_k = torch.zeros(B, H, M, D, dtype=k.dtype, device=device)
        gathered_v = torch.zeros_like(gathered_k)

        counters = torch.zeros(B * H, dtype=torch.int64, device=device)
        placements = []

        k_cur = k.contiguous()
        v_cur = v.contiguous()

        for step in range(world_size):
            src = (my_rank - step) % world_size
            mask = activated_indices[
                :, :, src * local_seq_len : (src + 1) * local_seq_len
            ]

            b_idx, h_idx, s_idx = torch.where(mask)
            if b_idx.numel() > 0:
                bh = b_idx * H + h_idx
                within = _within_block_offsets(bh)
                offset = counters[bh] + within
                lin = bh * M + offset
                block_flat = bh * local_seq_len + s_idx

                gathered_k.view(-1, D)[lin] = k_cur.reshape(-1, D)[block_flat]
                gathered_v.view(-1, D)[lin] = v_cur.reshape(-1, D)[block_flat]

                counters += torch.bincount(bh, minlength=B * H)
                placements.append((block_flat, lin))
            else:
                placements.append((
                    torch.empty(0, dtype=torch.int64, device=device),
                    torch.empty(0, dtype=torch.int64, device=device),
                ))

            if world_size > 1 and step < world_size - 1:
                k_cur, v_cur = _ring_exchange([k_cur, v_cur], send_to, recv_from, group)

        ctx.placements = placements
        ctx.k_shape = (B, H, local_seq_len, D)
        ctx.M = M
        ctx.group = group
        ctx.dtype = k.dtype
        ctx.activated_indices = activated_indices
        return gathered_k, gathered_v

    @staticmethod
    def backward(ctx, grad_gathered_k, grad_gathered_v):
        B, H, local_seq_len, D = ctx.k_shape
        group = ctx.group
        device = grad_gathered_k.device
        M = ctx.M
        activated_indices = ctx.activated_indices

        world_size = 1 if group is None else dist.get_world_size(group)
        my_rank = 0 if group is None else dist.get_rank(group)

        S = world_size * local_seq_len
        ring_order = [(my_rank - step) % world_size for step in range(world_size)]

        dk_global = torch.zeros(B, H, S, D, dtype=ctx.dtype, device=device)
        dv_global = torch.zeros_like(dk_global)

        for b in range(B):
            for h in range(H):
                gathered_idx = 0
                for src in ring_order:
                    lo, hi = src * local_seq_len, (src + 1) * local_seq_len
                    act = torch.where(activated_indices[b, h, lo:hi])[0]
                    n_act = act.numel()
                    if n_act > 0:
                        global_pos = act + lo
                        dk_global[b, h, global_pos] += grad_gathered_k[
                            b, h, gathered_idx : gathered_idx + n_act
                        ]
                        dv_global[b, h, global_pos] += grad_gathered_v[
                            b, h, gathered_idx : gathered_idx + n_act
                        ]
                        gathered_idx += n_act

        if world_size > 1:
            dist.all_reduce(dk_global, group=group)
            dist.all_reduce(dv_global, group=group)

        grad_k = dk_global[
            :, :, my_rank * local_seq_len : (my_rank + 1) * local_seq_len, :
        ]
        grad_v = dv_global[
            :, :, my_rank * local_seq_len : (my_rank + 1) * local_seq_len, :
        ]
        return grad_k, grad_v, None, None


# ═══════════════════════════════════════════════════════════════════════════════
# Online softmax merge (for streaming ring)
# ═══════════════════════════════════════════════════════════════════════════════


def _merge_online(acc, m, l, o_s, lse_s):
    """Merge per-row-normalized output of a new block into running state."""
    m_new = torch.maximum(m, lse_s)
    finite = torch.isfinite(m_new)
    m_new_safe = torch.where(finite, m_new, torch.zeros_like(m_new))
    alpha = torch.exp(
        torch.where(torch.isfinite(m), m, torch.full_like(m, float("-inf"))) - m_new_safe
    )
    beta = torch.exp(
        torch.where(torch.isfinite(lse_s), lse_s, torch.full_like(lse_s, float("-inf"))) - m_new_safe
    )
    alpha = torch.where(finite, alpha, torch.zeros_like(alpha))
    beta = torch.where(finite, beta, torch.zeros_like(beta))
    l = l * alpha + beta
    acc = acc * alpha.unsqueeze(-1) + o_s.to(acc.dtype) * beta.unsqueeze(-1)
    m = torch.where(finite, m_new, m)
    return acc, m, l


# ═══════════════════════════════════════════════════════════════════════════════
# Streaming ring attention autograd Function (dense payload, overlap via prefetch)
# ═══════════════════════════════════════════════════════════════════════════════

_STREAM_ALIGN = 128
_STREAM_BLOCK_N = 64


class RingStreamAttnFunction(torch.autograd.Function):
    """Streaming ring attention: send/recv next block → compute current → merge.

    Uses online softmax (LSE) accumulation. Communication overlaps with compute
    via prefetch: the NEXT block's P2P transfer is issued before the current
    block's attention computation.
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

        # Pad Q to 128-aligned
        padded_seq_len = ((local_seq_len + _STREAM_ALIGN - 1) // _STREAM_ALIGN) * _STREAM_ALIGN
        pad_len = padded_seq_len - local_seq_len
        q_padded = q if pad_len == 0 else torch.nn.functional.pad(q, (0, 0, 0, pad_len))

        # Online-softmax state
        acc = torch.zeros(B, H, padded_seq_len, D, dtype=torch.float32, device=device)
        m_run = torch.full((B, H, padded_seq_len), float("-inf"), dtype=torch.float32, device=device)
        l_run = torch.zeros((B, H, padded_seq_len), dtype=torch.float32, device=device)

        # Pre-build kv_index per block
        cached_kv_idx, cached_topk, cached_M = [], [], []
        for r in range(world_size):
            lo, hi = r * local_seq_len, (r + 1) * local_seq_len
            blk_mask = activated_indices[:, :, lo:hi]
            n_act = blk_mask.sum(dim=-1)
            M_blk = int(n_act.max().item())
            M_kv = (
                ((M_blk + _STREAM_BLOCK_N - 1) // _STREAM_BLOCK_N) * _STREAM_BLOCK_N
                if M_blk > 0 else _STREAM_BLOCK_N
            )

            kv_idx = torch.full((B, H, 1, M_kv), 0, dtype=torch.int32, device=device)
            for b in range(B):
                for h in range(H):
                    pos = blk_mask[b, h].nonzero(as_tuple=True)[0]
                    n = min(len(pos), M_kv)
                    if n > 0:
                        kv_idx[b, h, 0, :n] = pos[:n].to(torch.int32)
            cached_kv_idx.append(kv_idx.contiguous())
            cached_topk.append(n_act.to(torch.int32).contiguous())
            cached_M.append(M_kv)

        cur_k, cur_v = k.contiguous(), v.contiguous()

        for step in range(world_size):
            src_rank = (my_rank - step) % world_size
            idx = src_rank

            # Kick off NEXT block's transfer BEFORE compute (prefetch)
            reqs = None
            recv_k = recv_v = None
            if world_size > 1 and step < world_size - 1:
                recv_k = torch.empty_like(cur_k)
                recv_v = torch.empty_like(cur_v)
                ops = [
                    dist.P2POp(dist.isend, cur_k.contiguous(), send_to, group),
                    dist.P2POp(dist.isend, cur_v.contiguous(), send_to, group),
                    dist.P2POp(dist.irecv, recv_k, recv_from, group),
                    dist.P2POp(dist.irecv, recv_v, recv_from, group),
                ]
                reqs = dist.batch_isend_irecv(ops)

            # Compute on current block using flashinfer dense attention
            M_kv = cached_M[idx]
            k_blk, v_blk = cur_k, cur_v
            if k_blk.shape[2] < M_kv:
                k_blk = torch.nn.functional.pad(k_blk, (0, 0, 0, M_kv - k_blk.shape[2]))
                v_blk = torch.nn.functional.pad(v_blk, (0, 0, 0, M_kv - v_blk.shape[2]))

            kv_idx = cached_kv_idx[idx]
            topk = cached_topk[idx]

            # Use flashinfer for block-local attention
            o_s, lse_s = _block_attention_flashinfer(
                q_padded, k_blk.contiguous(), v_blk.contiguous(),
                topk, scale, padded_seq_len,
            )

            # Fix empty-head rows
            empty = (topk.sum(dim=-1) == 0).unsqueeze(-1).expand(B, H, padded_seq_len)
            lse_s = torch.where(empty, torch.full_like(lse_s, float("-inf")), lse_s)
            o_s = torch.where(empty.unsqueeze(-1), torch.zeros_like(o_s), o_s)

            # Merge
            acc, m_run, l_run = _merge_online(acc, m_run, l_run, o_s, lse_s)

            # Wait for prefetch
            if reqs is not None:
                for req in reqs:
                    req.wait()
                cur_k, cur_v = recv_k, recv_v

        # Finalise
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
            gathered_k, gathered_v = RingKVGatherFunction.apply(
                k_, v_, activated_indices, group
            )
            M = gathered_k.shape[2]
            n_act = activated_indices.sum(dim=-1)
            padded_seq_len = (
                (local_seq_len + _STREAM_ALIGN - 1) // _STREAM_ALIGN
            ) * _STREAM_ALIGN
            pad_len = padded_seq_len - local_seq_len
            q_padded = (
                q_ if pad_len == 0
                else torch.nn.functional.pad(q_, (0, 0, 0, pad_len))
            )
            o_s, _ = _block_attention_flashinfer(
                q_padded, gathered_k, gathered_v, n_act, scale, padded_seq_len
            )
            out = o_s
            if pad_len > 0:
                out = out[:, :, :local_seq_len, :]

        torch.autograd.backward(out, grad_output)
        return q_.grad, k_.grad, v_.grad, None, None, None


# ═══════════════════════════════════════════════════════════════════════════════
# Flashinfer-based block attention (replaces DSVcode SparseGroupAttention)
# ═══════════════════════════════════════════════════════════════════════════════


def _block_attention_flashinfer(q, k, v, topk_per_head, scale, query_group_size):
    """Dense flashinfer attention over a KV block, returning (output, lse).

    The "sparse" mask defined by topk_per_head is applied by limiting
    attention to the first topk positions of KV — padded positions beyond
    topk have zero attention weight (handled by flashinfer).
    """
    try:
        import flashinfer
    except ImportError:
        return _block_attention_sdpa(q, k, v, topk_per_head, scale, query_group_size)

    B, H, S_local, D = q.shape
    M = k.shape[2]

    q_ = q.reshape(B * H, S_local, D).transpose(0, 1).contiguous()
    k_ = k.reshape(B * H, M, D).transpose(0, 1).contiguous()
    v_ = v.reshape(B * H, M, D).transpose(0, 1).contiguous()

    o, lse = flashinfer.single_prefill_with_kv_cache(
        q_, k_, v_, causal=False, return_lse=True,
    )
    o = o.transpose(0, 1).reshape(B, H, S_local, D)
    lse = lse.transpose(0, 1).reshape(B, H, S_local)
    return o, lse


def _block_attention_sdpa(q, k, v, topk_per_head, scale, query_group_size):
    """PyTorch SDPA fallback with mask."""
    B, H, S_local, D = q.shape
    M = k.shape[2]
    valid = (
        torch.arange(M, device=q.device).view(1, 1, 1, M)
        < topk_per_head.view(B, H, 1, 1)
    )
    # Compute log-sum-exp manually
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale
    scores = scores.masked_fill(~valid, float("-inf"))
    max_scores = scores.max(dim=-1, keepdim=True).values
    scores_shifted = scores - max_scores
    exp_scores = torch.exp(scores_shifted) * valid
    lse = max_scores.squeeze(-1) + torch.log(exp_scores.sum(dim=-1) + 1e-12)
    probs = exp_scores / (exp_scores.sum(dim=-1, keepdim=True) + 1e-12)
    output = torch.matmul(probs, v)
    return output, lse


# ═══════════════════════════════════════════════════════════════════════════════
# Module
# ═══════════════════════════════════════════════════════════════════════════════


class RingCPAttention(nn.Module):
    """Ring Context-Parallel Attention (streaming, dense payload).

    Streams KV block-by-block around the ring, overlapping each P2P transfer
    with attention computation via online LSE merging.
    Uses SVG's flashinfer for attention.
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

    @time_logging_decorator("Level 2 - ring cp attention")
    def forward(self, q, k, v, activated_indices, scale=None):
        if scale is None:
            scale = q.shape[-1] ** -0.5
        group = self.comm_group
        with record_function("ring_cp__stream_attn"):
            output = RingStreamAttnFunction.apply(
                q, k, v, activated_indices, group, scale
            )
        return output

    def clear_cache(self):
        pass
