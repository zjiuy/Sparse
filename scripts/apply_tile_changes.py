#!/usr/bin/env python3
"""Apply all tile-adjusted burden changes to sparse_ulysses_v2.py in one pass."""
import sys

with open('svg/models/wan/sparse_ulysses_v2.py', 'r', encoding='utf-8') as f:
    content = f.read()

print(f'Read {len(content)} chars, {content.count(chr(10))} lines')

# ============================================================
# CHANGE 1: compute_per_head_burden - add tile_burden support
# ============================================================
old_fn = '''def compute_per_head_burden(
    dynamic_map: torch.Tensor,       # [B, H_local, qc, kc]
    q_cluster_sizes: torch.Tensor,   # [B, H_local, qc]
    k_cluster_sizes: torch.Tensor,   # [B, H_local, kc]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-head (density, active_blocks) from K-Means results.

    density:       token-weighted block density (0~1, lower = sparser)
    active_blocks: number of selected Q×K blocks (MMA proxy)
    """
    clustered_block_size = q_cluster_sizes[:, :, :, None].float() * k_cluster_sizes[:, :, None, :].float()
    masked_block_size = clustered_block_size * dynamic_map.float()
    density = masked_block_size.sum(dim=(2, 3)) / clustered_block_size.sum(dim=(2, 3)).clamp(min=1)
    density = density.mean(dim=0)  # [H_local]

    active_blocks = dynamic_map.sum(dim=(2, 3)).float().mean(dim=0)  # [H_local]
    return density, active_blocks'''

new_fn = '''def compute_per_head_burden(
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

    return density, active_blocks'''

assert old_fn in content, 'CHANGE 1: old_fn not found!'
content = content.replace(old_fn, new_fn, 1)
print('CHANGE 1: compute_per_head_burden updated')

# ============================================================
# CHANGE 2: all_gather_head_stats_fused - add local_tile param
# ============================================================
old_fn2 = '''def all_gather_head_stats_fused(
    local_density: torch.Tensor,       # [H_local]
    local_blocks: torch.Tensor,        # [H_local]
    local_head_ids: torch.Tensor,      # [H_local] global ids
    num_heads: int,
    cp_group,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused all-gather for density+blocks: 2 all_gather calls (was 6).

    Optimization over calling all_gather_head_stats() twice:
      - Removes the h_counts probe (uniform layout → fixed H/P per rank).
      - Packs density+blocks into [H_local, 2] so one all_gather handles both.

    Returns: (global_density[H], global_blocks[H]) as float tensors.
    """
    P = dist.get_world_size(cp_group) if cp_group is not None else 1
    device = local_density.device

    if P == 1:
        out_d = torch.zeros(num_heads, dtype=torch.float, device=device)
        out_b = torch.zeros(num_heads, dtype=torch.float, device=device)
        ids = local_head_ids.long()
        out_d[ids] = local_density.float()
        out_b[ids] = local_blocks.float()
        return out_d, out_b

    H_per_rank = num_heads // P
    H_local = local_density.numel()

    # Pack density + blocks into [H_local, 2].
    local_packed = torch.stack(
        [local_density.float(), local_blocks.float()], dim=-1
    )  # [H_local, 2]

    pad_ids = torch.full((H_per_rank,), -1, dtype=torch.long, device=device)
    pad_stats = torch.zeros((H_per_rank, 2), dtype=torch.float, device=device)
    pad_ids[:H_local] = local_head_ids.long()
    pad_stats[:H_local] = local_packed

    buf_ids = [torch.zeros_like(pad_ids) for _ in range(P)]
    buf_stats = [torch.zeros_like(pad_stats) for _ in range(P)]
    dist.all_gather(buf_ids, pad_ids, group=cp_group)     # call 1 of 2
    dist.all_gather(buf_stats, pad_stats, group=cp_group)  # call 2 of 2

    all_ids = torch.cat(buf_ids)
    all_stats = torch.cat(buf_stats)  # [P * H_per_rank, 2]
    valid = all_ids >= 0

    out_d = torch.zeros(num_heads, dtype=torch.float, device=device)
    out_b = torch.zeros(num_heads, dtype=torch.float, device=device)
    valid_ids = all_ids[valid]
    out_d[valid_ids] = all_stats[valid, 0]
    out_b[valid_ids] = all_stats[valid, 1]
    return out_d, out_b'''

new_fn2 = '''def all_gather_head_stats_fused(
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
    return out_d, out_b'''

assert old_fn2 in content, 'CHANGE 2: old_fn2 not found!'
content = content.replace(old_fn2, new_fn2, 1)
print('CHANGE 2: all_gather_head_stats_fused updated')

# ============================================================
# CHANGE 3: SparseUlyssesV2Attention.__init__ - add tile_br, tile_bc
# ============================================================
old_init = '''        alloc_metric: str = "active_blocks",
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
        self.alloc_metric = alloc_metric'''

new_init = '''        alloc_metric: str = "active_blocks",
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
        self.tile_bc = tile_bc'''

assert old_init in content, 'CHANGE 3: old_init not found!'
content = content.replace(old_init, new_init, 1)
print('CHANGE 3: SparseUlyssesV2Attention.__init__ updated')

# ============================================================
# CHANGE 4: forward - allocation logic with tile_adjusted
# ============================================================
old_burden = '''        local_density, local_blocks = compute_per_head_burden(
            dynamic_map, qc_sizes_v, kc_sizes_v
        )
        local_ids_t = torch.tensor(uniform_local_ids, device=query.device)
        if _V2_FUSION:
            global_density, global_blocks = all_gather_head_stats_fused(
                local_density, local_blocks, local_ids_t, H, self.cp_group
            )
        else:
            global_density = all_gather_head_stats(local_density, local_ids_t, H, self.cp_group)
            global_blocks = all_gather_head_stats(local_blocks, local_ids_t, H, self.cp_group)

        burden_sp = (1.0 - global_density).tolist()
        burden_blk = global_blocks.tolist()
        alloc_sp, num_sp = solve_head_allocation(burden_sp, P)
        alloc_blk, num_blk = solve_head_allocation(burden_blk, P)

        # Compare the two metrics using block count as the "true" burden.
        sp_loads = self._eval_loads(alloc_sp, num_sp, burden_blk)
        blk_loads = self._eval_loads(alloc_blk, num_blk, burden_blk)

        if self.alloc_metric == "sparsity":
            idx_list, num_list = alloc_sp, num_sp
        else:
            idx_list, num_list = alloc_blk, num_blk

        if self.rank == 0 and self.step_count % 10 == 0:
            sp_imb = max(sp_loads) / (min(sp_loads) + 1e-8)
            blk_imb = max(blk_loads) / (min(blk_loads) + 1e-8)
            print(
                f"[SU-v2][alloc] step={self.step_count} L={layer_idx} "
                f"metric={self.alloc_metric} | "
                f"sparsity: num={num_sp} imb={sp_imb:.3f}x | "
                f"blocks: num={num_blk} imb={blk_imb:.3f}x",
                flush=True,
            )'''

new_burden = '''        local_density, local_blocks, local_tile_burden = compute_per_head_burden(
            dynamic_map, qc_sizes_v, kc_sizes_v,
            return_tile_burden=True, Br=self.tile_br, Bc=self.tile_bc,
        )
        local_ids_t = torch.tensor(uniform_local_ids, device=query.device)
        if _V2_FUSION:
            global_density, global_blocks, global_tile = all_gather_head_stats_fused(
                local_density, local_blocks, local_ids_t, H, self.cp_group,
                local_tile=local_tile_burden,
            )
        else:
            global_density = all_gather_head_stats(local_density, local_ids_t, H, self.cp_group)
            global_blocks = all_gather_head_stats(local_blocks, local_ids_t, H, self.cp_group)
            global_tile = all_gather_head_stats(local_tile_burden, local_ids_t, H, self.cp_group)

        burden_sp = (1.0 - global_density).tolist()
        burden_blk = global_blocks.tolist()
        burden_tile = global_tile.tolist()
        alloc_sp, num_sp = solve_head_allocation(burden_sp, P)
        alloc_blk, num_blk = solve_head_allocation(burden_blk, P)
        alloc_tile, num_tile = solve_head_allocation(burden_tile, P)

        # Compare all three metrics using tile_burden as ground truth
        # (most accurate proxy for actual Tensor Core MMA count).
        sp_loads = self._eval_loads(alloc_sp, num_sp, burden_tile)
        blk_loads = self._eval_loads(alloc_blk, num_blk, burden_tile)
        tile_loads = self._eval_loads(alloc_tile, num_tile, burden_tile)

        if self.alloc_metric == "sparsity":
            idx_list, num_list = alloc_sp, num_sp
        elif self.alloc_metric == "tile_adjusted":
            idx_list, num_list = alloc_tile, num_tile
        else:
            idx_list, num_list = alloc_blk, num_blk

        if self.rank == 0 and self.step_count % 10 == 0:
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
            )'''

assert old_burden in content, 'CHANGE 4: old_burden not found!'
content = content.replace(old_burden, new_burden, 1)
print('CHANGE 4: forward allocation logic updated')

# ============================================================
# Write result
# ============================================================
with open('svg/models/wan/sparse_ulysses_v2.py', 'w', encoding='utf-8') as f:
    f.write(content)

print(f'\nDONE: {len(content)} chars, {content.count(chr(10))} lines written')
