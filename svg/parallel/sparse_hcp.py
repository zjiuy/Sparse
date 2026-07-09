"""
Hybrid Context Parallel: Balanced All-to-All with uneven head distribution.

Provides SeqAllToAllBalanced4D for load-balanced all-to-all redistribution
and solve_optimal_head_allocation for computing head-to-rank assignments.
"""

import heapq
from typing import Any, List, Tuple

import torch
import torch.distributed as dist
from torch import Tensor


def solve_optimal_head_allocation(
    burden_or_sparsity: list, world_size: int, exact_for_2: bool = True
) -> Tuple[List[int], List[int]]:
    """Adaptive load-balanced head allocation.

    Algorithm:
    - world_size == 2: 0/1 knapsack DP for exact optimal (minimize imbalance).
    - world_size > 2: LPT (Largest Processing Time) greedy with min-heap.

    Args:
        burden_or_sparsity: Per-head sparsity (0~1) or burden values.
        world_size: Number of parallel ranks.
        exact_for_2: Whether to use exact DP for 2-GPU case.

    Returns:
        reallocated_head_idx_list: Reordered head indices (concatenated per rank).
        reallocated_head_num_list: Number of heads per rank.
    """
    head_num = len(burden_or_sparsity)
    if head_num == 0:
        return [], [0] * world_size

    # Convert sparsity to burden if all values are in [0, 1]
    if all(0.0 <= v <= 1.0 for v in burden_or_sparsity):
        burden = [1.0 - v for v in burden_or_sparsity]
    else:
        burden = list(burden_or_sparsity)

    # Edge case: more ranks than heads
    if world_size >= head_num:
        idx_list = list(range(head_num))
        num_list = [1] * head_num + [0] * (world_size - head_num)
        return idx_list, num_list

    # Case A: Exact DP for 2 GPUs (partition problem)
    if world_size == 2 and exact_for_2:
        scale = 1000000
        int_burden = [int(round(x * scale)) for x in burden]
        total_sum = sum(int_burden)
        target = total_sum // 2

        # dp[s] = last element index that achieves sum s
        dp = {0: -1}
        for i, val in enumerate(int_burden):
            new_states = {}
            for s in dp:
                ns = s + val
                if ns <= target and ns not in dp:
                    new_states[ns] = i
            dp.update(new_states)

        best_s = max(dp.keys())

        # Backtrack to find group 0 indices
        group0_indices = set()
        curr = best_s
        while curr > 0:
            idx = dp[curr]
            group0_indices.add(idx)
            curr -= int_burden[idx]

        group_heads = [[], []]
        for i in range(head_num):
            group_heads[0 if i in group0_indices else 1].append(i)

    # Case B: LPT greedy for >2 GPUs
    else:
        indexed_burden = sorted(enumerate(burden), key=lambda x: x[1], reverse=True)

        load_heap = [(0.0, i) for i in range(world_size)]
        heapq.heapify(load_heap)

        group_heads = [[] for _ in range(world_size)]

        for head_idx, b in indexed_burden:
            current_load, rank = heapq.heappop(load_heap)
            group_heads[rank].append(head_idx)
            heapq.heappush(load_heap, (current_load + b, rank))

    # Assemble results
    reallocated_head_idx_list = []
    reallocated_head_num_list = []
    for g in group_heads:
        reallocated_head_idx_list.extend(g)
        reallocated_head_num_list.append(len(g))

    return reallocated_head_idx_list, reallocated_head_num_list


def all_to_all_balanced_4D(
    input: Tensor,
    scatter_idx: int = 2,
    gather_idx: int = 1,
    group=None,
    use_sync: bool = False,
    reallocated_head_idx_list: List[int] = None,
    reallocated_head_num_list: List[int] = None,
) -> Tensor:
    """All-to-all communication with uneven head distribution.

    Args:
        input: 4D tensor.
        scatter_idx: Dimension to scatter (2 for seq->head, 1 for head->seq).
        gather_idx: Dimension to gather.
        group: Process group.
        use_sync: Whether to synchronize after communication.
        reallocated_head_idx_list: Global head reordering indices.
        reallocated_head_num_list: Head count per rank.

    Returns:
        Redistributed tensor.
    """
    assert input.dim() == 4, f"Input must be 4D tensor, got {input.dim()}D"

    seq_world_size = dist.get_world_size(group)
    group_rank = dist.get_rank(group)

    if scatter_idx == 2 and gather_idx == 1:
        # seq parallel -> head parallel: (bs, seqlen/P, total_heads, hs) -> (bs, seqlen, local_heads, hs)
        bs, shard_seqlen, hc, hs = input.shape
        local_head_count = reallocated_head_num_list[group_rank]

        # Reorder and transpose
        input_t = input[:, :, reallocated_head_idx_list, :].transpose(0, 2).contiguous()

        # Split sizes for uneven distribution
        input_split_sizes = [
            head_count * shard_seqlen * bs * hs
            for head_count in reallocated_head_num_list
        ]
        output_split_sizes = [
            local_head_count * shard_seqlen * bs * hs
        ] * seq_world_size

        input_flat = input_t.view(-1)
        output_flat = torch.empty(
            sum(output_split_sizes), device=input.device, dtype=input.dtype
        )

        if seq_world_size > 1:
            dist.all_to_all_single(
                output_flat, input_flat,
                output_split_sizes=output_split_sizes,
                input_split_sizes=input_split_sizes,
                group=group,
            )
            if use_sync:
                torch.cuda.synchronize()
        else:
            output_flat = input_flat

        # Reassemble: (local_heads, seqlen, bs, hs) -> (bs, seqlen, local_heads, hs)
        chunks = []
        offset = 0
        for src_rank in range(seq_world_size):
            chunk_size = local_head_count * shard_seqlen * bs * hs
            chunk_data = output_flat[offset : offset + chunk_size]
            chunk_reshaped = chunk_data.reshape(local_head_count, shard_seqlen, bs, hs)
            chunks.append(chunk_reshaped)
            offset += chunk_size

        output_concat = torch.cat(chunks, dim=1)
        output = output_concat.permute(2, 1, 0, 3).contiguous()
        return output

    elif scatter_idx == 1 and gather_idx == 2:
        # head parallel -> seq parallel: (bs, seqlen, local_heads, hs) -> (bs, seqlen/P, total_heads, hs)
        world_size = dist.get_world_size(group)
        bs, seqlen, local_head_count, hs = input.shape
        shard_seqlen = seqlen // world_size
        total_head_count = sum(reallocated_head_num_list)

        input_t = input.permute(2, 1, 0, 3).contiguous()  # (local_heads, seqlen, bs, hs)
        input_t = input_t.reshape(local_head_count, world_size, shard_seqlen, bs, hs)
        input_t = input_t.permute(1, 0, 2, 3, 4).contiguous()
        input_flat = input_t.view(-1)

        input_split_sizes = [local_head_count * shard_seqlen * bs * hs] * world_size
        output_split_sizes = [
            head_num * shard_seqlen * bs * hs for head_num in reallocated_head_num_list
        ]

        output_flat = torch.empty(
            sum(output_split_sizes), device=input.device, dtype=input.dtype
        )

        if world_size > 1:
            dist.all_to_all_single(
                output_flat, input_flat,
                output_split_sizes=output_split_sizes,
                input_split_sizes=input_split_sizes,
                group=group,
            )
            if use_sync:
                torch.cuda.synchronize()
        else:
            output_flat = input_flat

        # Reassemble and restore original head order
        chunks = []
        offset = 0
        for rank_idx in range(world_size):
            head_num = reallocated_head_num_list[rank_idx]
            chunk_size = head_num * shard_seqlen * bs * hs
            chunk = output_flat[offset : offset + chunk_size]
            chunk = chunk.reshape(head_num, shard_seqlen, bs, hs)
            chunks.append(chunk)
            offset += chunk_size

        output_concat = torch.cat(chunks, dim=0)  # (total_heads, shard_seqlen, bs, hs)
        output = output_concat.permute(2, 1, 0, 3)  # (bs, shard_seqlen, total_heads, hs)

        original_head_idx_list = torch.argsort(
            torch.tensor(reallocated_head_idx_list, device=input.device)
        )
        output = output[:, :, original_head_idx_list, :]
        return output

    else:
        raise ValueError(
            f"Invalid scatter_idx={scatter_idx}, gather_idx={gather_idx}. "
            f"Must be (2,1) or (1,2)."
        )


class SeqAllToAllBalanced4D(torch.autograd.Function):
    """Autograd Function for load-balanced (uneven) all-to-all redistribution.

    Forward: seq-parallel <-> head-parallel with per-rank head counts.
    Backward: swaps scatter/gather indices (reverse operation), reuses allocation.
    """

    @staticmethod
    def forward(
        ctx: Any,
        group: dist.ProcessGroup,
        input: Tensor,
        scatter_idx: int,
        gather_idx: int,
        use_sync: bool = False,
        reallocated_head_idx_list: List[int] = None,
        reallocated_head_num_list: List[int] = None,
    ) -> Tensor:
        ctx.group = group
        ctx.scatter_idx = scatter_idx
        ctx.gather_idx = gather_idx
        ctx.use_sync = use_sync
        ctx.reallocated_head_idx_list = reallocated_head_idx_list
        ctx.reallocated_head_num_list = reallocated_head_num_list

        return all_to_all_balanced_4D(
            input, scatter_idx, gather_idx,
            group=group, use_sync=use_sync,
            reallocated_head_idx_list=reallocated_head_idx_list,
            reallocated_head_num_list=reallocated_head_num_list,
        )

    @staticmethod
    def backward(ctx: Any, *grad_output: Tensor) -> Tuple:
        grad_input = SeqAllToAllBalanced4D.apply(
            ctx.group, grad_output[0],
            ctx.gather_idx, ctx.scatter_idx, ctx.use_sync,
            ctx.reallocated_head_idx_list, ctx.reallocated_head_num_list,
        )
        return (None, grad_input, None, None, None, None, None)
