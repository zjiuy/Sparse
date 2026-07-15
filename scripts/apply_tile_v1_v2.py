#!/usr/bin/env python3
"""Apply tile-adjusted burden to V1 (sparse_ulysses.py) using line-based replacement."""
import sys

with open('svg/models/wan/sparse_ulysses.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

print(f'Read {len(lines)} lines')

# =====================================================
# Helper: find line range for a function/section
# =====================================================
def find_section(start_marker, end_marker, start_line=0):
    """Find [start_idx, end_idx) for section bounded by start_marker and end_marker."""
    start_idx = None
    for i in range(start_line, len(lines)):
        if start_idx is None and start_marker in lines[i]:
            start_idx = i
        if start_idx is not None and end_marker in lines[i]:
            return start_idx, i + 1
    raise ValueError(f"Section not found: {start_marker} ... {end_marker}")

# =====================================================
# CHANGE 1: compute_per_head_burden
# =====================================================
start_i, end_i = find_section('def compute_per_head_burden(', 'return density, active_blocks')
print(f'CHANGE 1: lines {start_i+1}-{end_i} ({end_i-start_i} lines)')

new_fn = [
    'def compute_per_head_burden(\n',
    '    dynamic_map: torch.Tensor,       # [B, H_local, qc, kc]\n',
    '    q_cluster_sizes: torch.Tensor,   # [B, H_local, qc]\n',
    '    k_cluster_sizes: torch.Tensor,   # [B, H_local, kc]\n',
    '    return_tile_burden: bool = False,\n',
    '    Br: int = 64,\n',
    '    Bc: int = 128,\n',
    '):\n',
    '    """\n',
    '    Compute per-head burden from K-Means results.\n',
    '\n',
    '    Returns:\n',
    '        density:       [H_local]  token-weighted density (0~1, lower = sparser)\n',
    '        active_blocks: [H_local]  number of selected QxK blocks (unweighted)\n',
    '        tile_burden:   [H_local]  (only if return_tile_burden=True)\n',
    '                       sum of ceil(qc_sz/Br)*ceil(kc_sz/Bc) over active blocks.\n',
    '                       Directly proportional to Tensor Core tile count.\n',
    '\n',
    '    Br, Bc: FA2 kernel Q-tile and KV-tile sizes (default 64, 128 for Ampere).\n',
    '    """\n',
    '    import math\n',
    '\n',
    '    clustered_block_size = q_cluster_sizes[:, :, :, None] * k_cluster_sizes[:, :, None, :]\n',
    '    masked_block_size = clustered_block_size * dynamic_map.float()\n',
    '    density = masked_block_size.sum(dim=(2, 3)) / clustered_block_size.sum(dim=(2, 3)).clamp(min=1)\n',
    '    density = density.mean(dim=0)  # [H_local]\n',
    '\n',
    '    active_blocks = dynamic_map.sum(dim=(2, 3)).float().mean(dim=0)  # [H_local]\n',
    '\n',
    '    if return_tile_burden:\n',
    '        # Tile-adjusted burden: ceil(qc_sz/Br) * ceil(kc_sz/Bc) per active block.\n',
    '        q_tiles = (q_cluster_sizes.float() + Br - 1) // Br   # ceil division\n',
    '        k_tiles = (k_cluster_sizes.float() + Bc - 1) // Bc   # ceil division\n',
    '        tile_cost = q_tiles[:, :, :, None] * k_tiles[:, :, None, :]\n',
    '        tile_burden = (tile_cost * dynamic_map.float()).sum(dim=(2, 3)).mean(dim=0)\n',
    '        return density, active_blocks, tile_burden\n',
    '\n',
    '    return density, active_blocks\n',
]

lines = lines[:start_i] + new_fn + lines[end_i:]
print(f'  After CHANGE 1: {len(lines)} lines')

# =====================================================
# CHANGE 2: __init__ params
# =====================================================
# The section from 'alloc_metric: str' to 'self.alloc_metric = alloc_metric'
start_i2 = None
end_i2 = None
for i, line in enumerate(lines):
    if 'alloc_metric: str = "active_blocks"' in line:
        start_i2 = i
    if start_i2 is not None and 'self.alloc_metric = alloc_metric' in line:
        end_i2 = i + 1
        break
print(f'CHANGE 2: lines {start_i2+1}-{end_i2} ({end_i2-start_i2} lines)')

new_init = [
    '        alloc_metric: str = "active_blocks",\n',
    '        tile_br: int = 64,\n',
    '        tile_bc: int = 128,\n',
    '    ):\n',
    '        self.cp_group = cp_group\n',
    '        self.world_size = dist.get_world_size(cp_group) if cp_group is not None else 1\n',
    '        self.rank = dist.get_rank(cp_group) if cp_group is not None else 0\n',
    '\n',
    '        self.H = num_heads\n',
    '        self.D = head_dim\n',
    '        self.num_qc = num_q_centroids\n',
    '        self.num_kc = num_k_centroids\n',
    '        self.top_p = top_p\n',
    '        self.min_kc_ratio = min_kc_ratio\n',
    '\n',
    '        self.warmup_steps = warmup_steps\n',
    '        self.alloc_recompute_interval = alloc_recompute_interval\n',
    '        self.alloc_metric = alloc_metric\n',
    '        self.tile_br = tile_br\n',
    '        self.tile_bc = tile_bc\n',
]

lines = lines[:start_i2] + new_init + lines[end_i2:]
print(f'  After CHANGE 2: {len(lines)} lines')

# =====================================================
# CHANGE 3: allocation logic (lines after forward)
# =====================================================
# Section from 'local_density, local_active_blocks = compute_per_head_burden('
# to the second 'self.cached_allocation = ' (the else branch)
start_i3 = None
end_i3 = None
for i, line in enumerate(lines):
    if start_i3 is None and 'local_density, local_active_blocks = compute_per_head_burden(' in line:
        start_i3 = i
    if start_i3 is not None and 'self.cached_allocation = (alloc_blk, num_blk)' in line:
        end_i3 = i + 1
print(f'CHANGE 3: lines {start_i3+1}-{end_i3} ({end_i3-start_i3} lines)')

new_alloc = [
    '        local_density, local_active_blocks, local_tile_burden = compute_per_head_burden(\n',
    '            dynamic_map, qc_sizes_v, kc_sizes_v,\n',
    '            return_tile_burden=True, Br=self.tile_br, Bc=self.tile_bc,\n',
    '        )\n',
    '        local_ids_t = torch.tensor(new_local_ids, device=query.device)\n',
    '\n',
    '        global_density = all_gather_head_stats(local_density, local_ids_t, H, self.cp_group)\n',
    '        global_blocks = all_gather_head_stats(local_active_blocks, local_ids_t, H, self.cp_group)\n',
    '        global_tile = all_gather_head_stats(local_tile_burden, local_ids_t, H, self.cp_group)\n',
    '\n',
    '        # Decide if we should (re)compute allocation\n',
    '        need_alloc = False\n',
    '        if self.step_count == self.warmup_steps - 1:\n',
    '            need_alloc = True  # end of warmup\n',
    '        elif use_balanced and \\\n',
    '             (self.step_count - self.warmup_steps) % self.alloc_recompute_interval == 0:\n',
    '            need_alloc = True\n',
    '\n',
    '        if need_alloc:\n',
    '            burden_sp = (1.0 - global_density.float()).tolist()\n',
    '            burden_blk = global_blocks.float().tolist()\n',
    '            burden_tile = global_tile.float().tolist()\n',
    '\n',
    '            alloc_sp, num_sp = solve_optimal_head_allocation(burden_sp, P)\n',
    '            alloc_blk, num_blk = solve_optimal_head_allocation(burden_blk, P)\n',
    '            alloc_tile, num_tile = solve_optimal_head_allocation(burden_tile, P)\n',
    '\n',
    '            # Evaluate all three allocations using tile_burden as ground truth.\n',
    '            sp_loads = self._eval_loads(alloc_sp, num_sp, burden_tile)\n',
    '            blk_loads = self._eval_loads(alloc_blk, num_blk, burden_tile)\n',
    '            tile_loads = self._eval_loads(alloc_tile, num_tile, burden_tile)\n',
    '\n',
    '            if self.rank == 0:\n',
    '                sp_imb = max(sp_loads) / (min(sp_loads) + 1e-8)\n',
    '                blk_imb = max(blk_loads) / (min(blk_loads) + 1e-8)\n',
    '                tile_imb = max(tile_loads) / (min(tile_loads) + 1e-8)\n',
    '                print(f"\\n{chr(61)*60}")\n',
    '                print(f"[Sparse-Ulysses] Step {self.step_count} Layer {layer_idx}")\n',
    '                print(f"  Per-head density:    {[f{chr(39)}{d:.4f}{chr(39)} for d in global_density.tolist()]}")\n',
    '                print(f"  Per-head blocks:     {[f{chr(39)}{b:.0f}{chr(39)} for b in global_blocks.tolist()]}")\n',
    '                print(f"  Per-head tile_burden: {[f{chr(39)}{t:.1f}{chr(39)} for t in global_tile.tolist()]}")\n',
    '                print(f"  --- Allocation Comparison (evaluated by tile_burden) ---")\n',
    '                print(f"  Sparsity-based: loads={[f{chr(39)}{x:.1f}{chr(39)} for x in sp_loads]} "\n',
    '                      f"imbalance={sp_imb:.3f}x  num_list={num_sp}")\n',
    '                print(f"  Block-based:    loads={[f{chr(39)}{x:.1f}{chr(39)} for x in blk_loads]} "\n',
    '                      f"imbalance={blk_imb:.3f}x  num_list={num_blk}")\n',
    '                print(f"  Tile-adjusted:  loads={[f{chr(39)}{x:.1f}{chr(39)} for x in tile_loads]} "\n',
    '                      f"imbalance={tile_imb:.3f}x  num_list={num_tile}")\n',
    '                chosen = num_tile if self.alloc_metric == chr(39)+"tile_adjusted"+chr(39) else (num_blk if self.alloc_metric == chr(39)+"active_blocks"+chr(39) else num_sp)\n',
    '                print(f"  Chosen: {self.alloc_metric} -> num_list={chosen}")\n',
    '                print(f"{chr(61)*60}\\n")\n',
    '\n',
    '            if self.alloc_metric == "sparsity":\n',
    '                self.cached_allocation = (alloc_sp, num_sp)\n',
    '            elif self.alloc_metric == "tile_adjusted":\n',
    '                self.cached_allocation = (alloc_tile, num_tile)\n',
    '            else:\n',
    '                self.cached_allocation = (alloc_blk, num_blk)\n',
]

lines = lines[:start_i3] + new_alloc + lines[end_i3:]
print(f'  After CHANGE 3: {len(lines)} lines')

# Write
with open('svg/models/wan/sparse_ulysses.py', 'w', encoding='utf-8') as f:
    f.writelines(lines)

print(f'\nDONE: {len(lines)} lines written to sparse_ulysses.py')
