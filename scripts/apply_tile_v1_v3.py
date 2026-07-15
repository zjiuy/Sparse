#!/usr/bin/env python3
"""Apply tile-adjusted burden to V1 sparse_ulysses.py."""
import sys

with open('svg/models/wan/sparse_ulysses.py', 'r', encoding='utf-8') as f:
    original = f.read()

print(f'Read {len(original)} chars')

# ===== CHANGE 1: compute_per_head_burden =====
old1 = """def compute_per_head_burden(
    dynamic_map: torch.Tensor,       # [B, H_local, qc, kc]
    q_cluster_sizes: torch.Tensor,   # [B, H_local, qc]
    k_cluster_sizes: torch.Tensor,   # [B, H_local, kc]
) -> Tuple[torch.Tensor, torch.Tensor]:
    \"\"\"
    Compute per-head burden from K-Means results.

    Returns:
        density:       [H_local]  token-weighted density (0~1, lower = sparser)
        active_blocks: [H_local]  number of selected Q×K blocks
    \"\"\"
    clustered_block_size = q_cluster_sizes[:, :, :, None] * k_cluster_sizes[:, :, None, :]
    masked_block_size = clustered_block_size * dynamic_map.float()
    density = masked_block_size.sum(dim=(2, 3)) / clustered_block_size.sum(dim=(2, 3)).clamp(min=1)
    density = density.mean(dim=0)  # [H_local]

    active_blocks = dynamic_map.sum(dim=(2, 3)).float().mean(dim=0)  # [H_local]
    return density, active_blocks"""

new1 = """def compute_per_head_burden(
    dynamic_map: torch.Tensor,       # [B, H_local, qc, kc]
    q_cluster_sizes: torch.Tensor,   # [B, H_local, qc]
    k_cluster_sizes: torch.Tensor,   # [B, H_local, kc]
    return_tile_burden: bool = False,
    Br: int = 64,
    Bc: int = 128,
):
    \"\"\"
    Compute per-head burden from K-Means results.

    Returns:
        density:       [H_local]  token-weighted density (0~1, lower = sparser)
        active_blocks: [H_local]  number of selected QxK blocks (unweighted)
        tile_burden:   [H_local]  (only if return_tile_burden=True)
                       sum of ceil(qc_sz/Br)*ceil(kc_sz/Bc) over active blocks.
                       Directly proportional to Tensor Core tile count.

    Br, Bc: FA2 kernel Q-tile and KV-tile sizes (default 64, 128 for Ampere).
    \"\"\"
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

    return density, active_blocks"""

assert old1 in original, "old1 not found"
original = original.replace(old1, new1, 1)
print("CHANGE 1 OK")

# ===== CHANGE 2: __init__ params =====
# The alloc_metric line to self.alloc_metric=alloc_metric
old2 = """        alloc_metric: str = "active_blocks",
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
        self.alloc_metric = alloc_metric"""

new2 = """        alloc_metric: str = "active_blocks",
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
        self.tile_bc = tile_bc"""

assert old2 in original, "old2 not found"
original = original.replace(old2, new2, 1)
print("CHANGE 2 OK")

# ===== CHANGE 3: allocation call - just the compute_per_head_burden call =====
old3a = """        local_density, local_active_blocks = compute_per_head_burden(
            dynamic_map, qc_sizes_v, kc_sizes_v
        )"""
new3a = """        local_density, local_active_blocks, local_tile_burden = compute_per_head_burden(
            dynamic_map, qc_sizes_v, kc_sizes_v,
            return_tile_burden=True, Br=self.tile_br, Bc=self.tile_bc,
        )"""
assert old3a in original, "old3a not found"
original = original.replace(old3a, new3a, 1)
print("CHANGE 3a OK")

# ===== CHANGE 3b: add global_tile all_gather =====
old3b = """        global_density = all_gather_head_stats(local_density, local_ids_t, H, self.cp_group)
        global_blocks = all_gather_head_stats(local_active_blocks, local_ids_t, H, self.cp_group)"""
new3b = """        global_density = all_gather_head_stats(local_density, local_ids_t, H, self.cp_group)
        global_blocks = all_gather_head_stats(local_active_blocks, local_ids_t, H, self.cp_group)
        global_tile = all_gather_head_stats(local_tile_burden, local_ids_t, H, self.cp_group)"""
assert old3b in original, "old3b not found"
original = original.replace(old3b, new3b, 1)
print("CHANGE 3b OK")

# ===== CHANGE 3c: add burden_tile + alloc_tile =====
old3c = """            burden_sp = (1.0 - global_density.float()).tolist()
            burden_blk = global_blocks.float().tolist()

            alloc_sp, num_sp = solve_optimal_head_allocation(burden_sp, P)
            alloc_blk, num_blk = solve_optimal_head_allocation(burden_blk, P)

            # Evaluate both allocations
            sp_loads = self._eval_loads(alloc_sp, num_sp, burden_blk)
            blk_loads = self._eval_loads(alloc_blk, num_blk, burden_blk)"""

new3c = """            burden_sp = (1.0 - global_density.float()).tolist()
            burden_blk = global_blocks.float().tolist()
            burden_tile = global_tile.float().tolist()

            alloc_sp, num_sp = solve_optimal_head_allocation(burden_sp, P)
            alloc_blk, num_blk = solve_optimal_head_allocation(burden_blk, P)
            alloc_tile, num_tile = solve_optimal_head_allocation(burden_tile, P)

            # Evaluate all three allocations using tile_burden as ground truth.
            sp_loads = self._eval_loads(alloc_sp, num_sp, burden_tile)
            blk_loads = self._eval_loads(alloc_blk, num_blk, burden_tile)
            tile_loads = self._eval_loads(alloc_tile, num_tile, burden_tile)"""
assert old3c in original, "old3c not found"
original = original.replace(old3c, new3c, 1)
print("CHANGE 3c OK")

# ===== CHANGE 3d: update print to show tile info =====
old3d = """                print(f"  Per-head blocks:     {[f'{b:.0f}' for b in global_blocks.tolist()]}")
                print(f"  --- Allocation Comparison ---")
                print(f"  Sparsity-based:  loads={[f'{x:.1f}' for x in sp_loads]} "
                      f"imbalance={sp_imb:.3f}x  num_list={num_sp}")
                print(f"  Block-based:     loads={[f'{x:.1f}' for x in blk_loads]} "
                      f"imbalance={blk_imb:.3f}x  num_list={num_blk}")
                print(f"  Chosen: {self.alloc_metric} → num_list={num_blk if self.alloc_metric == 'active_blocks' else num_sp}")"""

new3d = """                print(f"  Per-head blocks:     {[f'{b:.0f}' for b in global_blocks.tolist()]}")
                print(f"  Per-head tile_burden: {[f'{t:.1f}' for t in global_tile.tolist()]}")
                print(f"  --- Allocation Comparison (evaluated by tile_burden) ---")
                print(f"  Sparsity-based: loads={[f'{x:.1f}' for x in sp_loads]} "
                      f"imbalance={sp_imb:.3f}x  num_list={num_sp}")
                print(f"  Block-based:    loads={[f'{x:.1f}' for x in blk_loads]} "
                      f"imbalance={blk_imb:.3f}x  num_list={num_blk}")
                print(f"  Tile-adjusted:  loads={[f'{x:.1f}' for x in tile_loads]} "
                      f"imbalance={tile_imb:.3f}x  num_list={num_tile}")
                chosen = num_tile if self.alloc_metric == 'tile_adjusted' else (num_blk if self.alloc_metric == 'active_blocks' else num_sp)
                print(f"  Chosen: {self.alloc_metric} -> num_list={chosen}")"""
assert old3d in original, "old3d not found"
original = original.replace(old3d, new3d, 1)
print("CHANGE 3d OK")

# ===== CHANGE 3e: add tile_adjusted to if/else =====
old3e = """            if self.alloc_metric == "sparsity":
                self.cached_allocation = (alloc_sp, num_sp)
            else:
                self.cached_allocation = (alloc_blk, num_blk)"""

new3e = """            if self.alloc_metric == "sparsity":
                self.cached_allocation = (alloc_sp, num_sp)
            elif self.alloc_metric == "tile_adjusted":
                self.cached_allocation = (alloc_tile, num_tile)
            else:
                self.cached_allocation = (alloc_blk, num_blk)"""
assert old3e in original, "old3e not found"
original = original.replace(old3e, new3e, 1)
print("CHANGE 3e OK")

# Write
with open('svg/models/wan/sparse_ulysses.py', 'w', encoding='utf-8') as f:
    f.write(original)
print(f"\nDONE: {len(original)} chars written")
