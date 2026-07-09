"""
Communication Group Manager for 2D mesh parallel groups within Context Parallelism.

Manages the creation and lookup of SCP (Sparse Context-Parallel) and HCP
(Hybrid Context-Parallel) sub-groups from a flat CP process group.
"""

import torch
import torch.distributed as dist


class CommGroupManager:
    """Manages 2D mesh parallel groups (SCP x HCP) within a CP group.

    Each layer can have different mesh configurations (scp_size x hcp_size).
    Groups are lazily created on first use and cached.
    """

    def __init__(self, cp_group=None):
        assert cp_group is not None, "cp_group must be provided"

        self.cp_group = cp_group
        self.cp_ranks = None
        self.scp_groups: dict = {}
        self.hcp_groups: dict = {}
        self.mesh_info: dict = {}
        self.current_layer_id = None

    def init_cp_group(self):
        """Cache CP group ranks."""
        self.cp_ranks = dist.get_process_group_ranks(self.cp_group)

    def create_2d_mesh_groups(self, layer_id: int, scp_size: int, hcp_size: int):
        """Create SCP (row) and HCP (column) sub-groups from the CP group.

        Args:
            layer_id: Layer identifier for caching.
            scp_size: Number of SCP partitions (row dimension).
            hcp_size: Number of HCP partitions (column dimension).

        Returns:
            Tuple of (scp_groups, hcp_groups) for this layer.
        """
        assert self.cp_group is not None, "Must call init_cp_group first"

        if layer_id in self.mesh_info:
            old_scp, old_hcp = self.mesh_info[layer_id]
            if old_scp == scp_size and old_hcp == hcp_size:
                return self.scp_groups[layer_id], self.hcp_groups[layer_id]

        cp_size = len(self.cp_ranks)
        assert cp_size == scp_size * hcp_size, (
            f"CP group size ({cp_size}) must equal SCP({scp_size}) * HCP({hcp_size})"
        )

        ranks_2d = torch.tensor(self.cp_ranks).view(hcp_size, scp_size)

        scp_groups = []
        for i in range(hcp_size):
            ranks = ranks_2d[i].tolist()
            group = dist.new_group(ranks=ranks)
            scp_groups.append(group)

        hcp_groups = []
        for j in range(scp_size):
            ranks = ranks_2d[:, j].tolist()
            group = dist.new_group(ranks=ranks)
            hcp_groups.append(group)

        self.scp_groups[layer_id] = scp_groups
        self.hcp_groups[layer_id] = hcp_groups
        self.mesh_info[layer_id] = (scp_size, hcp_size)

        return scp_groups, hcp_groups

    def get_cp_group(self):
        """Return the flat CP process group."""
        return self.cp_group

    def get_cp_ranks(self):
        """Return the list of ranks in the CP group."""
        return self.cp_ranks

    def get_mesh_groups(self, layer_id: int):
        """Return (scp_groups, hcp_groups) for a layer, or (None, None)."""
        if layer_id not in self.mesh_info:
            return None, None
        return self.scp_groups[layer_id], self.hcp_groups[layer_id]

    def get_local_mesh_position(self, rank=None):
        """Return (hcp_idx, scp_idx) for the given rank in the current layer's mesh."""
        if rank is None:
            rank = dist.get_rank()

        if rank not in self.cp_ranks:
            return None, None

        rank_idx = self.cp_ranks.index(rank)
        current_mesh = self.mesh_info.get(self.current_layer_id)
        if current_mesh is None:
            return None, None

        scp_size = current_mesh[0]
        hcp_idx = rank_idx // scp_size
        scp_idx = rank_idx % scp_size
        return hcp_idx, scp_idx

    def cleanup(self):
        """Release all communication groups."""
        self.cp_group = None
        self.cp_ranks = None
        self.scp_groups.clear()
        self.hcp_groups.clear()
        self.mesh_info.clear()

    def set_current_layer(self, layer_id: int):
        """Set the active layer for mesh position queries."""
        self.current_layer_id = layer_id

    def get_comm_group(self, layer_id: int):
        """Return the flat CP group for communication."""
        return self.cp_group
