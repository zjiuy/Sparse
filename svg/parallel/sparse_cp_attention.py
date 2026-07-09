"""
Sparse Context Parallel Attention — Complete CP Attention via Sparse KV Gathering.

Instead of full all-to-all Q/K/V redistribution (dense CP), this module:
  1. Keeps Q local in seq-parallel format
  2. Uses SparseKVGather to exchange only "activated" KV tokens across GPUs
  3. Uses flashinfer dense attention over the gathered KV (sparsity is in
     communication, not computation)
  4. Output stays in seq-parallel format — no output all-to-all needed

Architecture:
  SparseKVGatherFunction (autograd) — 4x all-to-all forward, 2x all-to-all backward
  Dense flashinfer attention over gathered KV — following SVG's existing pattern

Input:
    q, k, v:              [B, H, S/P, D]  — seq-parallel (all heads, partial seq)
    activated_indices:     [B, H, S]       — bool mask of global KV positions to gather

Output:
    output:                [B, H, S/P, D]  — seq-parallel attention result
"""

import torch
import torch.distributed as dist
import torch.nn as nn

try:
    from torch.profiler import record_function
except ImportError:
    from contextlib import nullcontext as record_function

from .sparse_kv_gather import SparseKVGather
from .comm_group import CommGroupManager

# Import SVG's timer pattern
from ..timer import time_logging_decorator


# ═══════════════════════════════════════════════════════════════════════════════
# SparseKVGather as a proper autograd Function
# ═══════════════════════════════════════════════════════════════════════════════


class SparseKVGatherFunction(torch.autograd.Function):
    """Autograd wrapper for SparseKVGather.forward / backward_kv_gradients.

    Internal flow:
      Forward:  sparse_kv_gather.forward(k, v, mask)  → gathered_k, gathered_v
      Backward: sparse_kv_gather.backward_kv_gradients(grad_k, grad_v) → grad_k, grad_v
    """

    @staticmethod
    def forward(
        ctx,
        k: torch.Tensor,
        v: torch.Tensor,
        activated_indices: torch.Tensor,
        sparse_kv_gather: SparseKVGather,
        comm_group,
    ):
        gathered_k, gathered_v = sparse_kv_gather.forward(
            k, v, activated_indices, comm_group=comm_group,
        )
        ctx.sparse_kv_gather = sparse_kv_gather
        return gathered_k, gathered_v

    @staticmethod
    def backward(ctx, grad_gathered_k: torch.Tensor, grad_gathered_v: torch.Tensor):
        grad_k, grad_v = ctx.sparse_kv_gather.backward_kv_gradients(
            grad_gathered_k, grad_gathered_v, if_accumulate=True,
        )
        return grad_k, grad_v, None, None, None


# ═══════════════════════════════════════════════════════════════════════════════
# Dense attention over gathered KV (flashinfer / PyTorch SDPA)
# ═══════════════════════════════════════════════════════════════════════════════


def _dense_attention_flashinfer(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_activated: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Dense attention over gathered KV using flashinfer.

    Follows SVG's existing pattern in WanAttn_SAPAttn_Processor.flashinfer_attention()
    (svg/models/wan/attention.py, lines 481-498).

    Args:
        q: [B, H, S_local, D] — local query
        k: [B, H, M, D] — gathered key (M = max_activated, padded)
        v: [B, H, M, D] — gathered value
        num_activated: [B, H] — actual number of valid KV per head
        scale: attention scale

    Returns:
        output: [B, H, S_local, D]
    """
    try:
        import flashinfer
    except ImportError:
        return _dense_attention_sdpa(q, k, v, num_activated, scale)

    B, H, S_local, D = q.shape
    M = k.shape[2]

    # Reshape to flashinfer format: [seq, heads, dim]
    q_ = q.reshape(B * H, S_local, D).transpose(0, 1).contiguous()
    k_ = k.reshape(B * H, M, D).transpose(0, 1).contiguous()
    v_ = v.reshape(B * H, M, D).transpose(0, 1).contiguous()

    o, lse = flashinfer.single_prefill_with_kv_cache(
        q_, k_, v_, causal=False, return_lse=True,
    )

    output = o.transpose(0, 1).reshape(B, H, S_local, D)
    return output


def _dense_attention_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_activated: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Dense attention over gathered KV using PyTorch SDPA (fallback).

    For heads with fewer gathered KV than M, we create an additive mask
    to ignore the padded positions.
    """
    B, H, S_local, D = q.shape
    M = k.shape[2]

    # Build attention mask: [B, 1, 1, M] — True = attend, False = mask out
    valid = (
        torch.arange(M, device=q.device).view(1, 1, 1, M)
        < num_activated.view(B, H, 1, 1)
    )  # [B, H, 1, M]

    output = torch.nn.functional.scaled_dot_product_attention(
        q, k, v,
        attn_mask=valid,
        dropout_p=0.0,
        is_causal=False,
        scale=scale,
    )
    return output


# ═══════════════════════════════════════════════════════════════════════════════
# Module
# ═══════════════════════════════════════════════════════════════════════════════


class SparseCPAttention(nn.Module):
    """Sparse Context-Parallel Attention.

    Chains SparseKVGather (communication) + dense flashinfer attention (computation)
    through PyTorch autograd so both forward and backward are fully automatic.

    The "sparse" refers to the KV gathering step — only activated KV tokens are
    exchanged across GPUs. After gathering, attention is dense over the gathered set.

    Usage:
        sparse_attn = SparseCPAttention(layer_id, comm_manager)
        output = sparse_attn(q, k, v, activated_indices, scale=scale)
    """

    def __init__(self, layer_id: int, comm_manager: CommGroupManager = None):
        super().__init__()
        self.layer_id = layer_id
        self.comm_manager = comm_manager
        self._sparse_kv_gather = SparseKVGather(layer_id, comm_manager)

    @property
    def comm_group(self):
        if self.comm_manager is None:
            return None
        return self.comm_manager.get_comm_group(self.layer_id)

    @time_logging_decorator("Level 2 - sparse cp attention")
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        activated_indices: torch.Tensor,
        scale: float = None,
    ) -> torch.Tensor:
        """
        Args:
            q: [B, H, S/P, D] — local query (seq-parallel, all heads)
            k: [B, H, S/P, D] — local key
            v: [B, H, S/P, D] — local value
            activated_indices: [B, H, S] — bool, True = gather this global position
            scale: attention scale (default: 1/√D)

        Returns:
            output: [B, H, S/P, D] — sparse attention result (seq-parallel)
        """
        B, H, local_seq_len, D = q.shape

        if scale is None:
            scale = D ** -0.5

        # ── Step 1: Sparse KV gather (autograd-tracked) ──────────────────
        with record_function("sparse_cp__kv_gather"):
            gathered_k, gathered_v = SparseKVGatherFunction.apply(
                k, v, activated_indices, self._sparse_kv_gather, self.comm_group,
            )
        # gathered_k/v: [B, H, M, D] where M = max_activated

        M = gathered_k.shape[2]
        num_activated = activated_indices.sum(dim=-1)  # [B, H]

        # ── Step 2: Dense attention over gathered KV ──────────────────────
        # No padding needed beyond what SparseKVGather already provides
        # (padded to max_activated). Use SVG's flashinfer pattern.
        with record_function("sparse_cp__dense_attn"):
            output = _dense_attention_flashinfer(
                q, gathered_k, gathered_v, num_activated, scale,
            )

        return output

    def clear_cache(self):
        """Clear the internal SparseKVGather's forward cache."""
        self._sparse_kv_gather.clear_cache()


# ═══════════════════════════════════════════════════════════════════════════════
# Helper: build activated_indices from top-k indices
# ═══════════════════════════════════════════════════════════════════════════════


def build_activated_indices_from_topk(
    topk_indices: torch.Tensor,
    top_k_per_head: torch.Tensor,
    total_global_seq_len: int,
) -> torch.Tensor:
    """Convert per-head top-k token indices into a boolean activated_indices mask.

    Args:
        topk_indices: [B, H, G, max_top_k] — top-k token indices per head per group.
        top_k_per_head: [H] — actual k value used per head.
        total_global_seq_len: Total sequence length S across all GPUs.

    Returns:
        activated_indices: [B, H, total_global_seq_len] — boolean mask.
    """
    B, H, G, max_top_k = topk_indices.shape
    device = topk_indices.device

    rank_mask = (
        torch.arange(max_top_k, device=device).view(1, 1, 1, max_top_k)
        < top_k_per_head.view(1, H, 1, 1)
    )
    valid_indices = topk_indices[rank_mask.expand(B, H, G, max_top_k)].view(B, H, -1)

    activated = torch.zeros(B, H, total_global_seq_len, dtype=torch.bool, device=device)
    activated.scatter_(2, valid_indices.long(), True)
    return activated
