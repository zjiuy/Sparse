"""
Sparse Ulysses for SVG SAP/EAR Attention
=========================================

Integrates sequence parallelism with load-balanced head allocation
for block-sparse attention in Wan video DiT inference.

Architecture (per step):
  1. Save original Q/K/V (seq-parallel).
  2. Uniform All-to-All → K-Means → per-head stats (sparsity & active blocks).
  3. All-Gather stats → solve_optimal_head_allocation (compare both metrics).
  4. If balanced: exchange centroids for moved heads, then Balanced All-to-All
     on ORIGINAL Q/K/V → K-Means step → Block-Sparse Attention → timing.
  5. Reverse All-to-All back to seq-parallel.

Key insight: K-Means is strictly per-head (no cross-head interaction),
so heads can be freely redistributed across GPUs without affecting correctness.

Tensor format: [B, H, S, D] throughout (matching SVG convention).
"""

import heapq
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist


# ═══════════════════════════════════════════════════════════════════════════════
# Head Allocation Solver (adapted from DSV sparse_hcp.py)
# ═══════════════════════════════════════════════════════════════════════════════


def solve_optimal_head_allocation(
    burden_or_sparsity: List[float],
    world_size: int,
    exact_for_2: bool = True,
) -> Tuple[List[int], List[int]]:
    """
    Adaptive load-balancing head allocation.

    Algorithm:
      - world_size == 2: 0/1 knapsack DP for exact optimal two-way partition.
      - world_size > 2:  LPT (Largest Processing Time) greedy with min-heap.

    Args:
        burden_or_sparsity: Per-head values. If all in [0,1], treated as
            sparsity and converted to burden = 1 - sparsity.
            Otherwise used directly as burden (e.g., active block counts).
        world_size: Number of GPUs (ranks).
        exact_for_2: Use exact DP for 2-rank case.

    Returns:
        reallocated_head_idx_list: Permuted head indices (length H) —
            heads are listed in destination-rank order.
        reallocated_head_num_list: Head count per rank (length P).
    """
    head_num = len(burden_or_sparsity)
    if head_num == 0:
        return [], [0] * world_size

    # Normalize: sparsity in [0,1] → burden = 1 - sparsity (density)
    if all(0.0 <= v <= 1.0 for v in burden_or_sparsity):
        burden = [1.0 - v for v in burden_or_sparsity]
    else:
        burden = list(burden_or_sparsity)

    # Edge case: more ranks than heads
    if world_size >= head_num:
        idx_list = list(range(head_num))
        num_list = [1] * head_num + [0] * (world_size - head_num)
        return idx_list, num_list

    # --- world_size == 2: exact partition via DP (subset sum) ---
    if world_size == 2 and exact_for_2:
        scale = 1000000
        int_burden = [int(round(x * scale)) for x in burden]
        target = sum(int_burden) // 2

        # dp[s] = last head index added to reach sum s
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

    # --- world_size > 2: LPT greedy ---
    else:
        indexed = sorted(enumerate(burden), key=lambda x: x[1], reverse=True)

        load_heap = [(0.0, i) for i in range(world_size)]
        heapq.heapify(load_heap)

        group_heads = [[] for _ in range(world_size)]
        for head_idx, b in indexed:
            cur_load, rank = heapq.heappop(load_heap)
            group_heads[rank].append(head_idx)
            heapq.heappush(load_heap, (cur_load + b, rank))

    # Assemble: idx_list = all heads in destination-rank order
    idx_list = []
    num_list = []
    for g in group_heads:
        idx_list.extend(g)
        num_list.append(len(g))

    return idx_list, num_list


# ═══════════════════════════════════════════════════════════════════════════════
# All-to-All Communication Primitives
#   All work on [B, H, S, D] tensors (SVG format).
# ═══════════════════════════════════════════════════════════════════════════════


def _uniform_a2a_seq_to_head(
    x: torch.Tensor, cp_group: dist.ProcessGroup
) -> torch.Tensor:
    """
    Uniform Ulysses: seq-parallel → head-parallel.

    Input:  [B, H,      S/P, D]
    Output: [B, H/P,    S,   D]
    """
    B, H, S_local, D = x.shape
    P = dist.get_world_size(cp_group)
    assert H % P == 0, f"H ({H}) must be divisible by world_size ({P})"
    heads_per_rank = H // P

    # [B, H, S/P, D] → [B, P, H/P, S/P, D]
    x_r = x.reshape(B, P, heads_per_rank, S_local, D)
    # → [P, B, H/P, S/P, D]
    x_t = x_r.permute(1, 0, 2, 3, 4).contiguous()

    send_size = B * heads_per_rank * S_local * D

    if P > 1:
        # Flatten to 1-D: all_to_all_single requires 1D tensors with split sizes.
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

    # [P, B, H/P, S/P, D] → [B, H/P, P, S/P, D] → [B, H/P, S, D]
    output = output.permute(1, 2, 0, 3, 4).contiguous()
    output = output.reshape(B, heads_per_rank, P * S_local, D)
    return output


def _uniform_a2a_head_to_seq(
    x: torch.Tensor, cp_group: dist.ProcessGroup
) -> torch.Tensor:
    """
    Uniform Ulysses reverse: head-parallel → seq-parallel.

    Input:  [B, H/P,    S,   D]
    Output: [B, H,      S/P, D]
    """
    B, heads_per_rank, S, D = x.shape
    P = dist.get_world_size(cp_group)
    S_local = S // P
    H = heads_per_rank * P

    # [B, H/P, S, D] → [B, H/P, P, S/P, D] → [P, B, H/P, S/P, D]
    x_r = x.reshape(B, heads_per_rank, P, S_local, D)
    x_t = x_r.permute(2, 0, 1, 3, 4).contiguous()

    send_size = B * heads_per_rank * S_local * D

    if P > 1:
        # Flatten to 1-D: all_to_all_single requires 1D tensors with split sizes.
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

    # [P, B, H/P, S/P, D] → [B, P, H/P, S/P, D] → [B, H, S/P, D]
    output = output.permute(1, 0, 2, 3, 4).contiguous()
    output = output.reshape(B, H, S_local, D)
    return output


def _balanced_a2a_seq_to_head(
    x: torch.Tensor,
    cp_group: dist.ProcessGroup,
    idx_list: List[int],
    num_list: List[int],
) -> torch.Tensor:
    """
    Balanced Ulysses: seq-parallel → head-parallel with uneven head counts.

    Input:  [B, H,       S/P, D]
    Output: [B, H_local,  S,   D]

    idx_list: head permutation (length H), heads listed in dest-rank order.
    num_list: head count per rank (length P).
    """
    B, H, S_local, D = x.shape
    P = dist.get_world_size(cp_group)
    rank = dist.get_rank(cp_group)
    local_heads = num_list[rank]
    assert sum(num_list) == H

    # Reorder heads: rank-0's heads first, then rank-1's, etc.
    x_reorder = x[:, idx_list, :, :].contiguous()  # [B, H, S_local, D]

    x_flat = x_reorder.reshape(-1)

    # Send to rank i: B * num_list[i] * S_local * D elements
    input_split_sizes = [B * n * S_local * D for n in num_list]
    # Receive from each rank: B * local_heads * S_local * D elements
    output_split_sizes = [B * local_heads * S_local * D] * P

    total_recv = sum(output_split_sizes)
    output_flat = torch.empty(total_recv, device=x.device, dtype=x.dtype)

    if P > 1:
        dist.all_to_all_single(
            output_flat, x_flat,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=cp_group,
        )
    else:
        output_flat = x_flat

    # output_flat: [from_r0, from_r1, ..., from_r{P-1}]
    # Each from_ri: B * local_heads * S_local * D
    # → [P, B, local_heads, S_local, D] → [B, local_heads, P*S_local, D]
    output = output_flat.reshape(P, B, local_heads, S_local, D)
    output = output.permute(1, 2, 0, 3, 4).contiguous()
    output = output.reshape(B, local_heads, P * S_local, D)
    return output


def _balanced_a2a_head_to_seq(
    x: torch.Tensor,
    cp_group: dist.ProcessGroup,
    idx_list: List[int],
    num_list: List[int],
    num_heads: int,
) -> torch.Tensor:
    """
    Balanced Ulysses reverse: head-parallel → seq-parallel with uneven head counts.

    Input:  [B, H_local,  S,   D]
    Output: [B, H,        S/P, D]  (heads restored to original order)
    """
    B, local_heads, S, D = x.shape
    P = dist.get_world_size(cp_group)
    S_local = S // P
    H = num_heads

    # [B, local_heads, S, D] → [B, local_heads, P, S_local, D] → [P, B, local_heads, S_local, D]
    x_r = x.reshape(B, local_heads, P, S_local, D)
    x_t = x_r.permute(2, 0, 1, 3, 4).contiguous()

    send_per_dest = B * local_heads * S_local * D
    input_split_sizes = [send_per_dest] * P
    output_split_sizes = [B * n * S_local * D for n in num_list]

    x_flat = x_t.reshape(-1)
    total_recv = sum(output_split_sizes)
    output_flat = torch.empty(total_recv, device=x.device, dtype=x.dtype)

    if P > 1:
        dist.all_to_all_single(
            output_flat, x_flat,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=cp_group,
        )
    else:
        output_flat = x_flat

    # Reassemble heads from source ranks
    chunks = []
    offset = 0
    for src_r in range(P):
        sz = B * num_list[src_r] * S_local * D
        chunk = output_flat[offset:offset + sz].reshape(B, num_list[src_r], S_local, D)
        chunks.append(chunk)
        offset += sz

    output = torch.cat(chunks, dim=1)  # [B, H, S_local, D] in idx_list order

    # Restore original head order
    inv_perm = torch.argsort(torch.tensor(idx_list, device=x.device))
    output = output[:, inv_perm, :, :].contiguous()
    return output


# ═══════════════════════════════════════════════════════════════════════════════
# Centroid Exchange (lightweight: only centroids, not labels/dynamic_map)
# ═══════════════════════════════════════════════════════════════════════════════


def _exchange_centroids(
    q_centroids: Dict[int, torch.Tensor],  # global_head_id → [1, qc, D]
    k_centroids: Dict[int, torch.Tensor],  # global_head_id → [1, kc, D]
    old_head_ids: List[int],
    new_head_ids: List[int],
    cp_group: dist.ProcessGroup,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    """
    Exchange K-Means centroids when heads move between GPUs after re-allocation.

    Uses all_gather (not P2P) for reliability across PyTorch/NCCL versions.
    Centroids are small ([1, qc/kc, D] per head, ~KB) so the bandwidth waste of
    broadcasting all centroids is negligible compared to the QKV all-to-all.
    """
    P = dist.get_world_size(cp_group)
    rank = dist.get_rank(cp_group)
    device = next(iter(q_centroids.values())).device if q_centroids else torch.device(f'cuda:{rank}')

    old_set = set(old_head_ids)
    new_set = set(new_head_ids)

    if set(new_head_ids) == set(old_head_ids):
        return q_centroids, k_centroids

    ref_q = next(iter(q_centroids.values()))
    ref_k = next(iter(k_centroids.values()))

    # --- Pack local centroids (sorted by head id for determinism) ---
    sorted_old = sorted(old_head_ids)
    q_local = torch.cat([q_centroids[h] for h in sorted_old], dim=0)   # [H_loc, qc, D]
    k_local = torch.cat([k_centroids[h] for h in sorted_old], dim=0)   # [H_loc, kc, D]
    ids_t = torch.tensor(sorted_old, dtype=torch.long, device=device)   # [H_loc]

    # --- Pad to max local head count across ranks, then all_gather ---
    max_len_t = torch.tensor([ids_t.numel()], device=device)
    max_len_list = [torch.zeros_like(max_len_t) for _ in range(P)]
    dist.all_gather(max_len_list, max_len_t, group=cp_group)
    max_len = int(torch.stack(max_len_list).max().item())

    def pad(t, fill_val=0):
        out = torch.zeros(max_len, *t.shape[1:], dtype=t.dtype, device=device)
        out[:t.shape[0]] = t
        return out

    pad_ids = torch.full((max_len,), -1, dtype=torch.long, device=device)
    pad_ids[:ids_t.numel()] = ids_t

    all_ids = [torch.zeros_like(pad_ids) for _ in range(P)]
    all_q   = [torch.zeros_like(pad(q_local)) for _ in range(P)]
    all_k   = [torch.zeros_like(pad(k_local)) for _ in range(P)]

    dist.all_gather(all_ids, pad_ids, group=cp_group)
    dist.all_gather(all_q, pad(q_local), group=cp_group)
    dist.all_gather(all_k, pad(k_local), group=cp_group)

    # --- Rebuild global centroid map ---
    global_q: Dict[int, torch.Tensor] = {}
    global_k: Dict[int, torch.Tensor] = {}
    for src_r in range(P):
        for i, h in enumerate(all_ids[src_r].tolist()):
            if h >= 0:
                global_q[h] = all_q[src_r][i:i + 1]   # [1, qc, D]
                global_k[h] = all_k[src_r][i:i + 1]   # [1, kc, D]

    # --- Build new dicts for this rank's new heads ---
    new_q = {h: global_q[h].clone() for h in new_head_ids}
    new_k = {h: global_k[h].clone() for h in new_head_ids}

    return new_q, new_k


# ═══════════════════════════════════════════════════════════════════════════════
# Stats Collection & Allocation
# ═══════════════════════════════════════════════════════════════════════════════


def compute_per_head_burden(
    dynamic_map: torch.Tensor,       # [B, H_local, qc, kc]
    q_cluster_sizes: torch.Tensor,   # [B, H_local, qc]
    k_cluster_sizes: torch.Tensor,   # [B, H_local, kc]
    return_tile_burden: bool = False,
    Br: int = 64,
    Bc: int = 128,
):
    """
    Compute per-head burden from K-Means results.

    Returns:
        density:       [H_local]  token-weighted density (0~1, lower = sparser)
        active_blocks: [H_local]  number of selected QxK blocks (unweighted)
        tile_burden:   [H_local]  (only if return_tile_burden=True)
                       sum of ceil(qc_sz/Br)*ceil(kc_sz/Bc) over active blocks.
                       Directly proportional to Tensor Core tile count.

    Br, Bc: FA2 kernel Q-tile and KV-tile sizes (default 64, 128 for Ampere).
    """
    import math

    clustered_block_size = q_cluster_sizes[:, :, :, None] * k_cluster_sizes[:, :, None, :]
    masked_block_size = clustered_block_size * dynamic_map.float()
    density = masked_block_size.sum(dim=(2, 3)) / clustered_block_size.sum(dim=(2, 3)).clamp(min=1)
    density = density.mean(dim=0)  # [H_local]

    active_blocks = dynamic_map.sum(dim=(2, 3)).float().mean(dim=0)  # [H_local]

    if return_tile_burden:
        # Tile-adjusted burden: ceil(qc_sz/Br) * ceil(kc_sz/Bc) per active block.
        q_tiles = (q_cluster_sizes.float() + Br - 1) // Br   # ceil division
        k_tiles = (k_cluster_sizes.float() + Bc - 1) // Bc   # ceil division
        tile_cost = q_tiles[:, :, :, None] * k_tiles[:, :, None, :]
        tile_burden = (tile_cost * dynamic_map.float()).sum(dim=(2, 3)).mean(dim=0)
        return density, active_blocks, tile_burden

    return density, active_blocks


def all_gather_head_stats(
    local_stats: torch.Tensor,       # [H_local]
    local_head_ids: torch.Tensor,    # [H_local]  global indices
    num_heads: int,
    cp_group: dist.ProcessGroup,
) -> torch.Tensor:
    """
    All-gather per-head stats into a full [H] vector.

    Each rank holds stats for its local heads only.
    """
    P = dist.get_world_size(cp_group)
    device = local_stats.device

    if P == 1:
        out = torch.zeros(num_heads, dtype=local_stats.dtype, device=device)
        out[local_head_ids.long()] = local_stats
        return out

    h_local = torch.tensor([local_stats.numel()], device=device, dtype=torch.long)
    h_counts = [torch.zeros_like(h_local) for _ in range(P)]
    dist.all_gather(h_counts, h_local, group=cp_group)
    max_h = int(torch.stack(h_counts).max().item())

    pad_ids = torch.full((max_h,), -1, dtype=torch.long, device=device)
    pad_stats = torch.zeros((max_h,), dtype=local_stats.dtype, device=device)
    pad_ids[:local_stats.numel()] = local_head_ids.long()
    pad_stats[:local_stats.numel()] = local_stats.float()

    buf_ids = [torch.zeros_like(pad_ids) for _ in range(P)]
    buf_stats = [torch.zeros_like(pad_stats) for _ in range(P)]
    dist.all_gather(buf_ids, pad_ids, group=cp_group)
    dist.all_gather(buf_stats, pad_stats, group=cp_group)

    out = torch.zeros(num_heads, dtype=local_stats.dtype, device=device)
    all_ids = torch.cat(buf_ids)
    all_stats = torch.cat(buf_stats)
    valid = all_ids >= 0
    out[all_ids[valid]] = all_stats[valid].to(local_stats.dtype)
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Main Sparse Ulysses SAP Attention
# ═══════════════════════════════════════════════════════════════════════════════


class SparseUlyssesSAPAttention:
    """
    Sparse Ulysses attention integrated into SVG SAP/EAR pipeline.

    Manages:
      - Stats collection (per-head density & active block count)
      - Head allocation comparison (sparsity-based vs block-count-based)
      - Centroid caching per-head across timesteps
      - Balanced all-to-all communication
      - Per-rank compute timing for load-balance evaluation
    """

    def __init__(
        self,
        cp_group: dist.ProcessGroup,
        num_heads: int,
        head_dim: int,
        num_q_centroids: int,
        num_k_centroids: int,
        top_p: float = 0.9,
        min_kc_ratio: float = 0.0,
        warmup_steps: int = 5,
        alloc_recompute_interval: int = 50,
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

        self.warmup_steps = warmup_steps
        self.alloc_recompute_interval = alloc_recompute_interval
        self.alloc_metric = alloc_metric
        self.tile_br = tile_br
        self.tile_bc = tile_bc

        # State
        self.step_count = 0
        self.cached_allocation: Optional[Tuple[List[int], List[int]]] = None
        self.old_local_head_ids: List[int] = []  # for centroid exchange

        # Per-head centroid cache by global head id
        self.q_centroids: Dict[int, torch.Tensor] = {}  # h → [1, qc, D]
        self.k_centroids: Dict[int, torch.Tensor] = {}  # h → [1, kc, D]

        # Timing records
        self.timing_records: List[Dict] = []

        # ── Per-iteration attention kernel profiling ──
        # Accumulates block-sparse attention compute time across layers
        # within one diffusion timestep, then prints per-rank comparison.
        self.profile_attn_kernel: bool = True
        self._iter_attn_ms: float = 0.0   # accumulated attn kernel time for current iter
        self._last_ts_val = None          # detect timestep changes (iteration boundary)
        self._iter_idx: int = -1          # current iteration index
        self._all_iter_records: List[Dict] = []  # per-iteration per-rank timing

    # ------------------------------------------------------------------
    # Main forward entry point
    # ------------------------------------------------------------------

    def forward(
        self,
        query: torch.Tensor,            # [B, H, S/P, D]  seq-parallel
        key: torch.Tensor,
        value: torch.Tensor,
        layer_idx: int,
        timestep: torch.Tensor,
        # K-Means function: (q_full, k_full, layer_idx, is_init, centroids) → (qlabels, qcentroids, qc_sizes, klabels, kcentroids, kc_sizes)
        kmeans_step_fn,
        # Dynamic map: (qcentroids_v, kcentroids_v, qc_sizes_v, kc_sizes_v, p, min_kc) → dynamic_map
        identify_map_fn,
        # Block-sparse attention: (q_perm, k_perm, v_perm, dyn_map, qc_sz, kc_sz, ...) → output_perm
        block_sparse_fn,
        # Permute: (tensor, labels, dim, **kw) → (permuted, sorted_indices)
        permute_fn,
        # Inverse permute: (tensor, sorted_indices, dim) → restored
        inv_permute_fn,
        # (optional) scatter_mean for EAR
        scatter_mean_fn=None,
        is_ear: bool = False,
        is_full_attention: bool = False,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Single-step sparse Ulysses forward.

        Returns: (output [B, H, S/P, D], timing_info dict)
        """
        B, H, S_local, D = query.shape
        P = self.world_size
        assert H == self.H
        heads_per_rank = H // P

        timing = {}
        use_balanced = (self.cached_allocation is not None and
                        self.step_count >= self.warmup_steps)

        # Determine local head IDs for current layout
        if use_balanced:
            idx_list, num_list = self.cached_allocation
            start_h = sum(num_list[:self.rank])
            new_local_ids = idx_list[start_h:start_h + num_list[self.rank]]
        else:
            new_local_ids = list(range(self.rank * heads_per_rank, (self.rank + 1) * heads_per_rank))

        # ================================================================
        # Phase 1: All-to-All seq→head
        # ================================================================
        t0 = time.time()

        if use_balanced:
            q_full = _balanced_a2a_seq_to_head(query, self.cp_group, idx_list, num_list)
            k_full = _balanced_a2a_seq_to_head(key,   self.cp_group, idx_list, num_list)
            v_full = _balanced_a2a_seq_to_head(value,  self.cp_group, idx_list, num_list)
        else:
            q_full = _uniform_a2a_seq_to_head(query, self.cp_group)
            k_full = _uniform_a2a_seq_to_head(key,   self.cp_group)
            v_full = _uniform_a2a_seq_to_head(value,  self.cp_group)

        torch.cuda.synchronize()
        a2a_fwd_ms = (time.time() - t0) * 1000.0

        H_local = q_full.shape[1]  # may differ from heads_per_rank
        S = q_full.shape[2]

        # ================================================================
        # Phase 2: Centroid Exchange (if heads moved)
        # ================================================================
        if use_balanced and self.old_local_head_ids and \
           set(new_local_ids) != set(self.old_local_head_ids):
            self.q_centroids, self.k_centroids = _exchange_centroids(
                self.q_centroids, self.k_centroids,
                self.old_local_head_ids, new_local_ids,
                self.cp_group,
            )

        # ================================================================
        # Phase 3: K-Means + Dynamic Map
        # ================================================================
        t1 = time.time()

        # Build init centroids for local heads (if available)
        init_qc = None
        init_kc = None
        if self.q_centroids:
            # Collect centroids for our heads in order
            qc_list = [self.q_centroids[h] for h in new_local_ids if h in self.q_centroids]
            kc_list = [self.k_centroids[h] for h in new_local_ids if h in self.k_centroids]
            if len(qc_list) == H_local:
                init_qc = torch.cat(qc_list, dim=0)  # [H_local, qc, D]
                init_kc = torch.cat(kc_list, dim=0)  # [H_local, kc, D]
                # Flatten batch dim: [H_local, qc, D] (cfg=1 in SAP)

        if is_ear:
            qlabels, qcentroids, qc_sizes, _, klabels, kcentroids, kc_sizes, _ = \
                kmeans_step_fn(q_full, k_full, layer_idx, init_centroids=(init_qc, init_kc))

            q_perm, q_sorted_indices = permute_fn(q_full, qlabels, dim=2)
            k_perm, k_sorted_indices = permute_fn(k_full, klabels, dim=2)
            v_perm, _ = permute_fn(v_full, klabels, dim=2, sorted_indices=k_sorted_indices)

            vcentroids = scatter_mean_fn(
                v_perm.view(B, H_local, S, D),
                kc_sizes.view(B, H_local, self.num_kc),
            )

            qc_sizes_v = qc_sizes.view(B, H_local, self.num_qc)
            kc_sizes_v = kc_sizes.view(B, H_local, self.num_kc)
            qcentroids_v = qcentroids.view(B, H_local, self.num_qc, D)
            kcentroids_v = kcentroids.view(B, H_local, self.num_kc, D)
            vcentroids_v = vcentroids.view(B, H_local, self.num_kc, D)

            # Placeholder (EAR computes estimate_map later)
            dynamic_map = torch.zeros(
                B, H_local, self.num_qc, self.num_kc,
                dtype=torch.bool, device=query.device,
            )
        else:
            qlabels, qcentroids, qc_sizes, _, klabels, kcentroids, kc_sizes, _ = \
                kmeans_step_fn(q_full, k_full, layer_idx, init_centroids=(init_qc, init_kc))

            qcentroids_v = qcentroids.view(B, H_local, self.num_qc, D)
            kcentroids_v = kcentroids.view(B, H_local, self.num_kc, D)
            qc_sizes_v = qc_sizes.view(B, H_local, self.num_qc)
            kc_sizes_v = kc_sizes.view(B, H_local, self.num_kc)

            dynamic_map = identify_map_fn(
                qcentroids_v, kcentroids_v, qc_sizes_v, kc_sizes_v,
                self.top_p, self.min_kc_ratio,
            )

            q_perm, q_sorted_indices = permute_fn(q_full, qlabels, dim=2)
            k_perm, k_sorted_indices = permute_fn(k_full, klabels, dim=2)
            v_perm, _ = permute_fn(v_full, klabels, dim=2, sorted_indices=k_sorted_indices)

        torch.cuda.synchronize()
        kmeans_ms = (time.time() - t1) * 1000.0

        # Update centroid cache
        for i, h in enumerate(new_local_ids):
            self.q_centroids[h] = qcentroids[i:i+1].detach()  # [1, qc, D]
            self.k_centroids[h] = kcentroids[i:i+1].detach()  # [1, kc, D]

        # ================================================================
        # Phase 4: Per-head stats & allocation
        # ================================================================
        local_density, local_active_blocks, local_tile_burden = compute_per_head_burden(
            dynamic_map, qc_sizes_v, kc_sizes_v,
            return_tile_burden=True, Br=self.tile_br, Bc=self.tile_bc,
        )
        local_ids_t = torch.tensor(new_local_ids, device=query.device)

        global_density = all_gather_head_stats(local_density, local_ids_t, H, self.cp_group)
        global_blocks = all_gather_head_stats(local_active_blocks, local_ids_t, H, self.cp_group)
        global_tile = all_gather_head_stats(local_tile_burden, local_ids_t, H, self.cp_group)

        # Decide if we should (re)compute allocation
        need_alloc = False
        if self.step_count == self.warmup_steps - 1:
            need_alloc = True  # end of warmup
        elif use_balanced and \
             (self.step_count - self.warmup_steps) % self.alloc_recompute_interval == 0:
            need_alloc = True

        if need_alloc:
            burden_sp = (1.0 - global_density.float()).tolist()
            burden_blk = global_blocks.float().tolist()
            burden_tile = global_tile.float().tolist()

            alloc_sp, num_sp = solve_optimal_head_allocation(burden_sp, P)
            alloc_blk, num_blk = solve_optimal_head_allocation(burden_blk, P)
            alloc_tile, num_tile = solve_optimal_head_allocation(burden_tile, P)

            # Evaluate all three allocations using tile_burden as ground truth.
            sp_loads = self._eval_loads(alloc_sp, num_sp, burden_tile)
            blk_loads = self._eval_loads(alloc_blk, num_blk, burden_tile)
            tile_loads = self._eval_loads(alloc_tile, num_tile, burden_tile)

            if self.rank == 0:
                sp_imb = max(sp_loads) / (min(sp_loads) + 1e-8)
                blk_imb = max(blk_loads) / (min(blk_loads) + 1e-8)
                print(f"\n{'='*60}")
                print(f"[Sparse-Ulysses] Step {self.step_count} Layer {layer_idx}")
                print(f"  Per-head density:    {[f'{d:.4f}' for d in global_density.tolist()]}")
                print(f"  Per-head blocks:     {[f'{b:.0f}' for b in global_blocks.tolist()]}")
                print(f"  Per-head tile_burden: {[f'{t:.1f}' for t in global_tile.tolist()]}")
                print(f"  --- Allocation Comparison (evaluated by tile_burden) ---")
                print(f"  Sparsity-based: loads={[f'{x:.1f}' for x in sp_loads]} "
                      f"imbalance={sp_imb:.3f}x  num_list={num_sp}")
                print(f"  Block-based:    loads={[f'{x:.1f}' for x in blk_loads]} "
                      f"imbalance={blk_imb:.3f}x  num_list={num_blk}")
                print(f"  Tile-adjusted:  loads={[f'{x:.1f}' for x in tile_loads]} "
                      f"imbalance={tile_imb:.3f}x  num_list={num_tile}")
                chosen = num_tile if self.alloc_metric == 'tile_adjusted' else (num_blk if self.alloc_metric == 'active_blocks' else num_sp)
                print(f"  Chosen: {self.alloc_metric} -> num_list={chosen}")
                print(f"{'='*60}\n")

            if self.alloc_metric == "sparsity":
                self.cached_allocation = (alloc_sp, num_sp)
            elif self.alloc_metric == "tile_adjusted":
                self.cached_allocation = (alloc_tile, num_tile)
            else:
                self.cached_allocation = (alloc_blk, num_blk)

        # ================================================================
        # Phase 5: Block-Sparse Attention (timed)
        # ================================================================
        t2 = time.time()

        if is_ear:
            from svg.kmeans_utils import identify_dynamic_map_estimated
            estimate_map = identify_dynamic_map_estimated(
                q_perm, k_perm, v_perm, qc_sizes_v, kc_sizes_v,
                qcentroids_v, kcentroids_v, vcentroids_v,
                top_p=self.top_p, gamma=1, min_kc_ratio=0.05,
            ).contiguous()
            output_perm = block_sparse_fn(
                q_perm, k_perm, v_perm, kcentroids_v, vcentroids_v,
                estimate_map, qc_sizes_v, kc_sizes_v, is_cpu=False,
            )
        else:
            output_perm = block_sparse_fn(
                q_perm, k_perm, v_perm, dynamic_map, qc_sizes_v, kc_sizes_v, is_cpu=False,
            )

        torch.cuda.synchronize()
        compute_ms = (time.time() - t2) * 1000.0

        # ── Per-iteration profiling: accumulate attn kernel time ──
        self._iter_attn_ms += compute_ms

        # ================================================================
        # Phase 6: Inverse Permute
        # ================================================================
        attn_output = inv_permute_fn(output_perm, q_sorted_indices, dim=2)

        # ================================================================
        # Phase 7: Reverse All-to-All head→seq
        # ================================================================
        t3 = time.time()

        if use_balanced:
            output = _balanced_a2a_head_to_seq(
                attn_output, self.cp_group, idx_list, num_list, H,
            )
        else:
            output = _uniform_a2a_head_to_seq(attn_output, self.cp_group)

        torch.cuda.synchronize()
        a2a_rev_ms = (time.time() - t3) * 1000.0

        # ================================================================
        # Record
        # ================================================================
        timing = {
            'rank': self.rank,
            'step': self.step_count,
            'layer': layer_idx,
            'mode': 'balanced' if use_balanced else 'uniform',
            'a2a_fwd_ms': a2a_fwd_ms,
            'kmeans_ms': kmeans_ms,
            'compute_ms': compute_ms,
            'a2a_rev_ms': a2a_rev_ms,
            'total_ms': a2a_fwd_ms + kmeans_ms + compute_ms + a2a_rev_ms,
            'local_heads': H_local,
            'avg_density': local_density.mean().item(),
            'total_blocks': int(local_active_blocks.sum().item()),
        }
        self.timing_records.append(timing)

        if self.rank == 0 and self.step_count % 10 == 0:
            print(
                f"[SU] step={self.step_count:3d} L={layer_idx:2d} "
                f"mode={timing['mode']:8s} heads={H_local:2d} "
                f"a2a={a2a_fwd_ms:6.2f}ms kms={kmeans_ms:6.2f}ms "
                f"comp={compute_ms:7.2f}ms rev={a2a_rev_ms:6.2f}ms "
                f"dens={timing['avg_density']:.3f}"
            )

        self.step_count += 1
        self.old_local_head_ids = new_local_ids

        # ── Per-iteration profiling: detect timestep boundary ──
        ts_val = float(timestep.item() if hasattr(timestep, 'item') else timestep)
        if self._last_ts_val is not None and ts_val != self._last_ts_val:
            self._finish_iteration()
        self._last_ts_val = ts_val

        # Ensure output is on the same device as the input query
        if output.device != query.device:
            output = output.to(query.device)

        return output, timing

    # ------------------------------------------------------------------
    # Per-iteration profiling
    # ------------------------------------------------------------------

    def _finish_iteration(self):
        """All-gather per-rank attention kernel timing and print comparison."""
        self._iter_idx += 1
        P = self.world_size
        saved_ms = self._iter_attn_ms

        if P <= 1:
            record = {
                'iter': self._iter_idx,
                'rank_times': [saved_ms],
                'total_ms': saved_ms,
                'max_ms': saved_ms,
                'min_ms': saved_ms,
                'imbalance': 1.0,
            }
            self._all_iter_records.append(record)
            print(f"[Iter {self._iter_idx:3d}] Attn kernel: {saved_ms:.2f} ms (single GPU)")
            self._iter_attn_ms = 0.0
            return

        device = torch.device(f'cuda:{self.rank}')
        local_t = torch.tensor([saved_ms], device=device, dtype=torch.float32)
        all_t = [torch.zeros(1, device=device, dtype=torch.float32) for _ in range(P)]
        dist.all_gather(all_t, local_t, group=self.cp_group)

        times = [t.item() for t in all_t]
        total_ms = sum(times)
        max_t = max(times)
        min_t = min(times)
        imb = max_t / (min_t + 1e-8)

        record = {
            'iter': self._iter_idx,
            'rank_times': times,
            'total_ms': total_ms,
            'max_ms': max_t,
            'min_ms': min_t,
            'imbalance': imb,
        }
        self._all_iter_records.append(record)

        if self.rank == 0:
            print(f"\n{'='*65}")
            print(f"[Iter {self._iter_idx:3d}] Attention Kernel Timing (sparse compute)")
            for r, t in enumerate(times):
                bar = '█' * int(t / max_t * 40) if max_t > 0 else ''
                print(f"  Rank {r}: {t:8.2f} ms  {bar}")
            print(f"  Total:     {total_ms:8.2f} ms")
            print(f"  Imbalance: {imb:.3f}x  (max/min)")
            print(f"{'='*65}")

        self._iter_attn_ms = 0.0  # reset for next iteration

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _eval_loads(self, idx_list, num_list, burden):
        """Compute per-rank total burden under a given allocation."""
        loads = []
        start = 0
        for n in num_list:
            heads = idx_list[start:start + n]
            loads.append(sum(burden[h] for h in heads))
            start += n
        return loads

    def get_balanced_loads(self) -> Optional[Dict]:
        """Return load metrics for the most recent balanced step, per rank."""
        balanced = [r for r in self.timing_records if r['mode'] == 'balanced']
        if not balanced:
            return None

        # Group by step to see per-rank distribution
        import numpy as np
        by_step = {}
        for r in balanced:
            s = r['step']
            by_step.setdefault(s, {})[r['rank']] = r['compute_ms']

        # Latest step
        latest_step = max(by_step.keys())
        per_rank = by_step[latest_step]
        times = list(per_rank.values())

        return {
            'step': latest_step,
            'per_rank_compute_ms': per_rank,
            'max_ms': max(times),
            'min_ms': min(times),
            'mean_ms': np.mean(times),
            'imbalance_ratio': max(times) / (min(times) + 1e-8),
            'std_ms': np.std(times),
        }

    def print_summary(self):
        """Print timing summary across all steps."""
        import numpy as np

        # ── Finalize last iteration (not yet printed) ──
        if self._iter_attn_ms > 0 and self._last_ts_val is not None:
            self._finish_iteration()

        uniform = [r for r in self.timing_records if r['mode'] == 'uniform']
        balanced = [r for r in self.timing_records if r['mode'] == 'balanced']

        print(f"\n{'='*60}")
        print(f"[Sparse-Ulysses] Timing Summary")
        print(f"  Uniform steps:  {len(uniform)}")
        print(f"  Balanced steps: {len(balanced)}")

        if uniform:
            comps = [r['compute_ms'] for r in uniform]
            print(f"  Uniform   compute: mean={np.mean(comps):.2f}ms  max={np.max(comps):.2f}ms  min={np.min(comps):.2f}ms")
        if balanced:
            comps = [r['compute_ms'] for r in balanced]
            print(f"  Balanced  compute: mean={np.mean(comps):.2f}ms  max={np.max(comps):.2f}ms  min={np.min(comps):.2f}ms")

        # Per-rank breakdown for the last balanced step
        loads = self.get_balanced_loads()
        if loads:
            print(f"\n  Last balanced step (#{loads['step']}) per-rank compute:")
            for r, t in sorted(loads['per_rank_compute_ms'].items()):
                bar = '█' * int(t / loads['max_ms'] * 40)
                print(f"    Rank {r}: {t:8.2f}ms {bar}")
            print(f"  Imbalance: {loads['imbalance_ratio']:.3f}x  std: {loads['std_ms']:.2f}ms")

        # ── Per-iteration attention kernel summary ──
        if self._all_iter_records:
            recs = self._all_iter_records
            imb_vals = [r['imbalance'] for r in recs]
            total_vals = [r['total_ms'] for r in recs]
            rank0_vals = [r['rank_times'][0] for r in recs]
            rank1_vals = [r['rank_times'][1] for r in recs if len(r['rank_times']) > 1]

            print(f"\n  ── Per-Iteration Attention Kernel Summary ({len(recs)} iterations) ──")
            print(f"  Total attn time / iter:  mean={np.mean(total_vals):.2f}ms  "
                  f"min={np.min(total_vals):.2f}ms  max={np.max(total_vals):.2f}ms")
            print(f"  Rank-0 attn / iter:      mean={np.mean(rank0_vals):.2f}ms  "
                  f"min={np.min(rank0_vals):.2f}ms  max={np.max(rank0_vals):.2f}ms")
            if rank1_vals:
                print(f"  Rank-1 attn / iter:      mean={np.mean(rank1_vals):.2f}ms  "
                      f"min={np.min(rank1_vals):.2f}ms  max={np.max(rank1_vals):.2f}ms")
            print(f"  Imbalance ratio:         mean={np.mean(imb_vals):.3f}x  "
                  f"min={np.min(imb_vals):.3f}x  max={np.max(imb_vals):.3f}x")

            # Overall balance assessment
            mean_imb = np.mean(imb_vals)
            if mean_imb < 1.05:
                status = "EXCELLENT — near-perfect load balance"
            elif mean_imb < 1.15:
                status = "GOOD — minor imbalance, within acceptable range"
            elif mean_imb < 1.30:
                status = "FAIR — moderate imbalance, load balancing helps"
            else:
                status = "POOR — significant imbalance, load balancing recommended"
            print(f"  Assessment: {status}")

            # Per-iteration table (first 10 + last 5)
            print(f"\n  {'Iter':>5} | {'Rank0 ms':>10} {'Rank1 ms':>10} | {'Total ms':>10} | {'Imbalance':>10}")
            print(f"  {'─'*5}─┼─{'─'*10}─{'─'*10}─┼─{'─'*10}─┼─{'─'*10}")
            show_recs = recs[:10] + recs[-5:] if len(recs) > 15 else recs
            skipped = len(recs) - 15 if len(recs) > 15 else 0
            for rec in show_recs:
                r0 = rec['rank_times'][0]
                r1 = rec['rank_times'][1] if len(rec['rank_times']) > 1 else 0
                print(f"  {rec['iter']:5d} | {r0:10.2f} {r1:10.2f} | {rec['total_ms']:10.2f} | {rec['imbalance']:10.3f}x")
            if skipped > 0:
                print(f"  {'':5}   ... {skipped} iterations omitted ...")

        print(f"{'='*60}\n")


# ═══════════════════════════════════════════════════════════════════════════════
# Convenience factory
# ═══════════════════════════════════════════════════════════════════════════════


def create_sparse_ulysses_attention(
    cp_group: dist.ProcessGroup,
    num_heads: int,
    head_dim: int,
    num_q_centroids: int = 300,
    num_k_centroids: int = 800,
    top_p: float = 0.9,
    min_kc_ratio: float = 0.0,
    warmup_steps: int = 5,
    alloc_metric: str = "active_blocks",
    tile_br: int = 64,
    tile_bc: int = 128,
) -> SparseUlyssesSAPAttention:
    """Factory for SparseUlyssesSAPAttention."""
    return SparseUlyssesSAPAttention(
        cp_group=cp_group,
        num_heads=num_heads,
        head_dim=head_dim,
        num_q_centroids=num_q_centroids,
        num_k_centroids=num_k_centroids,
        top_p=top_p,
        min_kc_ratio=min_kc_ratio,
        warmup_steps=warmup_steps,
        alloc_metric=alloc_metric,
        tile_br=tile_br,
        tile_bc=tile_bc,
    )
