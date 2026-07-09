"""
SP (Sequence Parallel) head-dimension load balancing utilities.

Provides head burden estimation, global burden assembly, and allocation
resolution for load-balanced CP/SP attention paths.

The original DSVcode version depended on global_variable module and Triton
build_block_mask. This SVG port uses a local module-level cache instead of
global_variable, and uses topk_per_head directly as burden (since we use
dense flashinfer rather than block-sparse attention).
"""

from typing import List, Tuple

import torch
import torch.distributed as dist

from .sparse_hcp import solve_optimal_head_allocation

# ── Module-level allocation cache (replaces DSVcode global_variable) ────

# Per-layer cached allocations
_SP_ALLOC_CACHE: dict = {}
_SP_ALLOC_LAST_STEP: dict = {}
_SP_HEAD_BURDEN: dict = {}
_SP_HEAD_SPARSITY_BURDEN: dict = {}
_SP_HEAD_TOTAL_BLOCKS: dict = {}
_SP_LOAD_BALANCE_ENABLE: bool = False
_SP_ALLOC_METRIC: str = "active_blocks"
_SP_ALLOC_RECOMPUTE_INTERVAL: int = 200
_CURRENT_STEP: int = 0
_RANK: int = -1


def set_sp_config(
    load_balance_enable: bool = False,
    alloc_metric: str = "active_blocks",
    recompute_interval: int = 200,
    rank: int = -1,
):
    """Configure SP load balancing parameters."""
    global _SP_LOAD_BALANCE_ENABLE, _SP_ALLOC_METRIC
    global _SP_ALLOC_RECOMPUTE_INTERVAL, _RANK
    _SP_LOAD_BALANCE_ENABLE = load_balance_enable
    _SP_ALLOC_METRIC = alloc_metric
    _SP_ALLOC_RECOMPUTE_INTERVAL = recompute_interval
    _RANK = rank


def set_current_step(step: int):
    """Update the global step counter."""
    global _CURRENT_STEP
    _CURRENT_STEP = step


def set_layer_burden(layer_idx: int, burden: torch.Tensor, metric: str = "active_blocks"):
    """Store per-head burden for a layer.

    Args:
        layer_idx: Layer identifier.
        burden: [H] tensor of per-head burden values.
        metric: "active_blocks" or "sparsity".
    """
    if metric == "sparsity":
        _SP_HEAD_SPARSITY_BURDEN[layer_idx] = burden
    else:
        _SP_HEAD_BURDEN[layer_idx] = burden


def clear_allocation_cache():
    """Clear the allocation cache (call on config change)."""
    _SP_ALLOC_CACHE.clear()
    _SP_ALLOC_LAST_STEP.clear()


def active_block_burden(kv_index, topk_per_head, N_CTX, BLOCK_N=64):
    """Compute per-head active token count as computational burden.

    In the original DSVcode, this used build_block_mask to compute
    block-level burden matching the block-sparse kernel. Since SVG uses
    dense flashinfer over gathered KV, we use topk_per_head directly:
    burden = sum of topk across batch and group dimensions.

    Args:
        kv_index: [B, H, G, Kpad] — KV index (unused, kept for API compat).
        topk_per_head: [B, H] — number of valid KV per head.
        N_CTX: Context length (unused, kept for API compat).
        BLOCK_N: Block size (unused, kept for API compat).

    Returns:
        LongTensor [H] — per-head burden (total gathered KV count).
    """
    # Use topk_per_head directly: heads with more gathered KV = more compute
    return topk_per_head.long().sum(dim=0)  # [H]


def assemble_global_burden(
    local_burden, local_global_head_ids, num_heads, group
):
    """Gather per-head burden from all SP ranks into a global [H] vector.

    Args:
        local_burden: [h_local] per-head burden values.
        local_global_head_ids: [h_local] global head indices.
        num_heads: Total number of heads H.
        group: SP/CP process group.

    Returns:
        LongTensor [H] — global per-head burden.
    """
    device = local_burden.device
    world_size = dist.get_world_size(group) if group is not None else 1

    if world_size == 1:
        out = torch.zeros(num_heads, dtype=torch.long, device=device)
        out[local_global_head_ids.long()] = local_burden.long()
        return out

    # Gather head counts (may differ per rank)
    h_local = torch.tensor([local_burden.numel()], device=device, dtype=torch.long)
    h_counts = [torch.zeros_like(h_local) for _ in range(world_size)]
    dist.all_gather(h_counts, h_local, group=group)
    max_h = int(torch.stack(h_counts).max().item())

    # Pad and all_gather
    pad_ids = torch.full((max_h,), -1, dtype=torch.long, device=device)
    pad_bur = torch.zeros((max_h,), dtype=torch.long, device=device)
    pad_ids[: local_burden.numel()] = local_global_head_ids.long()
    pad_bur[: local_burden.numel()] = local_burden.long()

    buf_ids = [torch.zeros_like(pad_ids) for _ in range(world_size)]
    buf_bur = [torch.zeros_like(pad_bur) for _ in range(world_size)]
    dist.all_gather(buf_ids, pad_ids, group=group)
    dist.all_gather(buf_bur, pad_bur, group=group)

    out = torch.zeros(num_heads, dtype=torch.long, device=device)
    all_ids = torch.cat(buf_ids)
    all_bur = torch.cat(buf_bur)
    valid = all_ids >= 0
    out[all_ids[valid]] = all_bur[valid]
    return out


def uniform_allocation(num_heads: int, world_size: int):
    """Uniform head allocation (equivalent to SeqAllToAll4D behavior).

    Returns (idx_list, num_list).
    """
    assert num_heads % world_size == 0, (
        f"Uniform allocation requires H({num_heads}) divisible by world_size({world_size})"
    )
    per = num_heads // world_size
    idx_list = list(range(num_heads))
    num_list = [per] * world_size
    return idx_list, num_list


def local_head_ids_from_alloc(
    reallocated_head_idx_list, reallocated_head_num_list, rank
):
    """Get the global head ids assigned to the given rank."""
    start = sum(reallocated_head_num_list[:rank])
    end = start + reallocated_head_num_list[rank]
    return list(reallocated_head_idx_list[start:end])


def resolve_sp_allocation(layer_idx: int, num_heads: int, world_size: int):
    """Return (idx_list, num_list) for the current layer, with caching.

    Decision logic (all ranks must get identical results):
      - load_balance disabled / no burden / zero burden → uniform
      - Otherwise: recalculate every SP_ALLOC_RECOMPUTE_INTERVAL steps
    """
    if world_size <= 1:
        return list(range(num_heads)), [num_heads]

    if not _SP_LOAD_BALANCE_ENABLE:
        return uniform_allocation(num_heads, world_size)

    metric = _SP_ALLOC_METRIC
    burden = _SP_HEAD_BURDEN.get(layer_idx, None)
    if metric == "sparsity":
        burden = _SP_HEAD_SPARSITY_BURDEN.get(layer_idx, burden)
    if burden is None or float(burden.sum().item()) == 0.0:
        return uniform_allocation(num_heads, world_size)

    step = _CURRENT_STEP
    last = _SP_ALLOC_LAST_STEP.get(layer_idx, None)
    interval = _SP_ALLOC_RECOMPUTE_INTERVAL
    need_recompute = (
        layer_idx not in _SP_ALLOC_CACHE
        or last is None
        or (step - last) >= interval
    )

    if need_recompute:
        burden_list = [float(x) for x in burden.tolist()]
        idx_list, num_list = solve_optimal_head_allocation(burden_list, world_size)
        _SP_ALLOC_CACHE[layer_idx] = (idx_list, num_list)
        _SP_ALLOC_LAST_STEP[layer_idx] = step

        if _RANK in (-1, 0):
            chunks = []
            start = 0
            for n in num_list:
                heads = idx_list[start : start + n]
                load = sum(burden_list[h] for h in heads)
                chunks.append({"heads": heads, "burden": load})
                start += n
            print(
                f"[SP-balance][alloc] step={step} layer={layer_idx} "
                f"metric={metric} num_list={num_list} chunks={chunks}",
                flush=True,
            )

    return _SP_ALLOC_CACHE[layer_idx]
