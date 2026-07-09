"""
Uniform All-to-All communication primitives for Context Parallelism.

Provides SeqAllToAll4D for uniform (equal head count per rank) all-to-all
redistribution between sequence-parallel and head-parallel layouts.
"""

from typing import Any, Tuple

import torch
import torch.distributed as dist
from torch import Tensor


def all_to_all_4D(
    input: Tensor,
    scatter_idx: int = 2,
    gather_idx: int = 1,
    group=None,
    use_sync: bool = False,
) -> Tensor:
    """
    All-to-all for QKV tensor redistribution.

    Args:
        input: 4D tensor sharded along the scatter dimension.
        scatter_idx: Dimension to scatter (default 2).
        gather_idx: Dimension to gather (default 1).
        group: torch process group.
        use_sync: Whether to synchronize after all-to-all.

    Returns:
        Resharded tensor.
    """
    assert input.dim() == 4, (
        f"input must be 4D tensor, got {input.dim()} and shape {input.shape}"
    )

    seq_world_size = dist.get_world_size(group)

    if scatter_idx == 2 and gather_idx == 1:
        # input: (bs, seqlen/P, hc, hs) -> output: (bs, seqlen, hc/P, hs)
        bs, shard_seqlen, hc, hs = input.shape
        seqlen = shard_seqlen * seq_world_size
        shard_hc = hc // seq_world_size

        # (bs, seqlen/P, hc, hs) -> (P, seq_len/P, bs, hc/P, hs)
        input_t = (
            input.reshape(bs, shard_seqlen, seq_world_size, shard_hc, hs)
            .transpose(0, 2)
            .contiguous()
        )

        output = torch.empty_like(input_t)

        if seq_world_size > 1:
            dist.all_to_all_single(output, input_t, group=group)
            if use_sync:
                torch.cuda.synchronize()
        else:
            output = input_t

        output = output.reshape(seqlen, bs, shard_hc, hs)
        output = output.transpose(0, 1).contiguous().reshape(bs, seqlen, shard_hc, hs)
        return output

    elif scatter_idx == 1 and gather_idx == 2:
        # input: (bs, seqlen, hc/P, hs) -> output: (bs, seqlen/P, hc, hs)
        bs, seqlen, shard_hc, hs = input.shape
        hc = shard_hc * seq_world_size
        shard_seqlen = seqlen // seq_world_size
        seq_world_size = dist.get_world_size(group)

        # (bs, seqlen, hc/P, hs) -> (P, hc/P, seqlen/P, bs, hs)
        input_t = (
            input.reshape(bs, seq_world_size, shard_seqlen, shard_hc, hs)
            .transpose(0, 3)
            .transpose(0, 1)
            .contiguous()
            .reshape(seq_world_size, shard_hc, shard_seqlen, bs, hs)
        )

        output = torch.empty_like(input_t)

        if seq_world_size > 1:
            dist.all_to_all_single(output, input_t, group=group)
            if use_sync:
                torch.cuda.synchronize()
        else:
            output = input_t

        output = output.reshape(hc, shard_seqlen, bs, hs)
        output = output.transpose(0, 2).contiguous().reshape(bs, shard_seqlen, hc, hs)
        return output
    else:
        raise RuntimeError(
            "scatter_idx must be 1 or 2 and gather_idx must be 1 or 2"
        )


class SeqAllToAll4D(torch.autograd.Function):
    """Autograd Function for uniform all-to-all 4D redistribution.

    Forward: seq-parallel <-> head-parallel via all_to_all_4D.
    Backward: swaps scatter/gather indices (reverse operation).
    """

    @staticmethod
    def forward(
        ctx: Any,
        group: dist.ProcessGroup,
        input: Tensor,
        scatter_idx: int,
        gather_idx: int,
        use_sync: bool = False,
    ) -> Tensor:
        ctx.group = group
        ctx.scatter_idx = scatter_idx
        ctx.gather_idx = gather_idx
        ctx.use_sync = use_sync

        return all_to_all_4D(
            input, scatter_idx, gather_idx, group=group, use_sync=use_sync
        )

    @staticmethod
    def backward(ctx: Any, *grad_output: Tensor) -> Tuple:
        return (
            None,
            SeqAllToAll4D.apply(
                ctx.group, *grad_output, ctx.gather_idx, ctx.scatter_idx, ctx.use_sync
            ),
            None,
            None,
            None,
        )
