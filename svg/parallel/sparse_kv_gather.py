"""
SparseKVGather: Multi-GPU Sparse KV Gathering via uneven all-to-all communication.

Core:
    Efficient sparse Key-Value gathering through 4 rounds of all-to-all:
    1. Exchange data length information
    2. Exchange specific index requests
    3. Exchange Key data
    4. Exchange Value data

    Uses vectorized cumcount algorithm for efficient output reconstruction.

Input:
    k: [B, H, S/P, D]  — local Key (all heads, partial sequence)
    v: [B, H, S/P, D]  — local Value
    activated_indices: [B, H, S] (bool) — global sparse activation mask per (batch,head)

Output:
    gathered_k: [B, H, max_activated, D]
    gathered_v: [B, H, max_activated, D]
"""

import torch
import torch.distributed as dist
import torch.nn as nn

try:
    from torch.profiler import record_function
except ImportError:
    # Fallback: no-op context manager
    from contextlib import nullcontext as record_function


class SparseKVGather(nn.Module):
    """Sparse KV gathering via uneven all-to-all communication.

    Each GPU holds Q/K/V in seq-parallel format [B, H, S/P, D].
    Based on per-head sparse activation masks, only the "activated" KV tokens
    are exchanged across GPUs via 4 rounds of all-to-all.

    Supports forward/backward through explicit backward_kv_gradients().
    """

    def __init__(self, layer_id: int, comm_manager=None):
        super().__init__()
        self.layer_id = layer_id
        self.comm_manager = comm_manager
        self._comm_group = None
        self.forward_cache = {}

    @property
    def comm_group(self):
        if self._comm_group is not None:
            return self._comm_group
        if self.comm_manager is None:
            return None
        return self.comm_manager.get_comm_group(self.layer_id)

    @comm_group.setter
    def comm_group(self, value):
        self._comm_group = value

    @property
    def world_size(self):
        if self.comm_group is None:
            return 1
        return dist.get_world_size(self.comm_group)

    @property
    def rank(self):
        if self.comm_group is None:
            return 0
        return dist.get_rank(self.comm_group)

    def get_activated_indices_from_topk_indices(
        self, topk_indices, top_k_per_head, total_global_seq_len
    ):
        """Build activated mask and packed index mapping from top-k indices.

        Args:
            topk_indices: [B, H, G, max_top_k] — top-k token indices per head per group.
            top_k_per_head: [H] — actual k value per head.
            total_global_seq_len: Total global sequence length S.

        Returns:
            activated_mask: [B, H, total_global_seq_len] bool
            topk_index_to_packed_index: [B, H, total_global_seq_len] int32
        """
        B, H, G, max_top_k = topk_indices.shape

        activated_mask = torch.zeros(
            B, H, total_global_seq_len, dtype=torch.bool, device=topk_indices.device
        )
        topk_index_to_packed_index = torch.full(
            (B, H, total_global_seq_len), -1,
            dtype=torch.int32, device=topk_indices.device,
        )

        for h in range(H):
            this_top_k = top_k_per_head[h]
            inds = topk_indices[:, h, :, :this_top_k].reshape(B, 1, -1)
            activated_mask[:, h : h + 1, :].scatter_(2, inds.to(torch.long), True)
            non_zero_index = torch.where(activated_mask[:, h, :])
            seq_idx = non_zero_index[1]
            topk_index_to_packed_index[:, h, seq_idx] = torch.arange(
                len(seq_idx), device=topk_indices.device, dtype=torch.int32
            )

        return activated_mask, topk_index_to_packed_index

    def forward(self, k, v, activated_indices, comm_group=None):
        """Sparse KV gathering forward pass.

        4 rounds of all-to-all:
          1. Exchange data length info
          2. Exchange index requests
          3. Exchange Key data
          4. Exchange Value data

        Args:
            k: [B, H, S/P, D] — local key
            v: [B, H, S/P, D] — local value
            activated_indices: [B, H, S] bool — global KV positions to gather
            comm_group: Override communication group

        Returns:
            gathered_k: [B, H, max_activated, D]
            gathered_v: [B, H, max_activated, D]
        """
        B, H, local_seq_len, D = k.shape
        device = k.device
        world_size = dist.get_world_size(comm_group)

        if comm_group is not None:
            self.comm_group = comm_group

        # ── Round 1: Build receive requests ───────────────────────────
        recv_requests = []
        recv_lengths = torch.zeros(world_size, dtype=torch.int32, device=device)

        for src_rank in range(world_size):
            src_start = src_rank * local_seq_len
            src_end = src_start + local_seq_len
            rank_mask = activated_indices[:, :, src_start:src_end]  # [B, H, S/P]
            indices = torch.where(rank_mask)
            indices = [idx.to(torch.int32) for idx in indices]
            recv_requests.append(torch.stack(indices, dim=0))  # [3, num_indices]
            recv_lengths[src_rank] = len(indices[0])

        # ── Round 2: Exchange lengths ──────────────────────────────────
        send_lengths = torch.empty_like(recv_lengths)
        dist.all_to_all_single(send_lengths, recv_lengths, group=comm_group)

        # ── Round 3: Exchange index requests ───────────────────────────
        recv_requests = torch.cat(recv_requests, dim=1)  # [3, total_indices]
        total_send_indices = send_lengths.sum().item() * 3
        send_indices = torch.empty(
            (total_send_indices,), dtype=torch.int32, device=device
        )

        with record_function("all_to_all_single_indices"):
            dist.all_to_all_single(
                send_indices,
                recv_requests.permute(1, 0).contiguous().view(-1),
                output_split_sizes=(send_lengths * 3).tolist(),
                input_split_sizes=(recv_lengths * 3).tolist(),
                group=comm_group,
            )

        # ── Prepare KV data to send ────────────────────────────────────
        send_indices = send_indices.view(-1, 3).permute(1, 0).contiguous()  # [3, total]

        send_data_k = []
        send_data_v = []

        start_idx = 0
        for rank in range(world_size):
            length = send_lengths[rank]
            if length > 0:
                rank_indices = send_indices[:, start_idx : start_idx + length]
                b_idx = rank_indices[0]
                h_idx = rank_indices[1]
                s_idx = rank_indices[2]  # local index of requester

                local_k = k[b_idx, h_idx, s_idx]  # [length, D]
                local_v = v[b_idx, h_idx, s_idx]
                send_data_k.append(local_k)
                send_data_v.append(local_v)
                start_idx += length

        send_data_k = (
            torch.cat(send_data_k, dim=0)
            if send_data_k
            else torch.empty(0, D, dtype=k.dtype, device=device)
        )
        send_data_v = (
            torch.cat(send_data_v, dim=0)
            if send_data_v
            else torch.empty(0, D, dtype=v.dtype, device=device)
        )

        total_recv_length = recv_lengths.sum().item()
        recv_data_k = torch.empty(total_recv_length, D, dtype=k.dtype, device=device)
        recv_data_v = torch.empty_like(recv_data_k)

        # ── Round 4: Exchange KV data ───────────────────────────────────
        with record_function("all_to_all_single_kv"):
            dist.all_to_all_single(
                recv_data_k, send_data_k,
                output_split_sizes=recv_lengths.tolist(),
                input_split_sizes=send_lengths.tolist(),
                group=comm_group,
            )
            dist.all_to_all_single(
                recv_data_v, send_data_v,
                output_split_sizes=recv_lengths.tolist(),
                input_split_sizes=send_lengths.tolist(),
                group=comm_group,
            )

        # ── Reconstruct gathered tensors via cumcount ──────────────────
        total_activated = activated_indices.sum(dim=-1)  # [B, H]
        max_activated = max(total_activated.max().item(), 1)

        gathered_k = torch.zeros(B, H, max_activated, D, dtype=k.dtype, device=device)
        gathered_v = torch.zeros_like(gathered_k)

        all_indices = recv_requests  # [3, total_indices]
        all_b = all_indices[0]
        all_h = all_indices[1]

        if len(all_b) > 0:
            bh_unique_ids = all_b * H + all_h

            sorted_bh_ids, sort_indices = torch.sort(bh_unique_ids, stable=True)

            group_offsets = torch.zeros_like(sorted_bh_ids, dtype=torch.int32)
            if len(sorted_bh_ids) > 1:
                group_starts = torch.cat([
                    torch.tensor([True], device=device),
                    sorted_bh_ids[1:] != sorted_bh_ids[:-1],
                ])
                cumcount = torch.arange(len(sorted_bh_ids), device=device, dtype=torch.int32)
                group_start_pos = torch.where(group_starts, cumcount, 0)
                group_start_pos = torch.cummax(group_start_pos, dim=0)[0]
                group_offsets = cumcount - group_start_pos

            within_group_offsets = torch.empty_like(bh_unique_ids, dtype=torch.int32)
            within_group_offsets[sort_indices] = group_offsets
        else:
            within_group_offsets = torch.empty(0, dtype=torch.int32, device=device)

        linear_indices = (
            all_b * (H * max_activated) + all_h * max_activated + within_group_offsets
        )

        gathered_k.view(-1, D)[linear_indices] = recv_data_k
        gathered_v.view(-1, D)[linear_indices] = recv_data_v

        # Save forward info for backward
        self.forward_cache = {
            "k_shape": k.shape,
            "v_shape": v.shape,
            "send_indices": send_indices,
            "send_lengths": send_lengths,
            "recv_lengths": recv_lengths,
            "linear_indices": linear_indices,
            "device": device,
            "dtype": k.dtype,
        }

        return gathered_k, gathered_v

    def backward_kv_gradients(
        self, grad_gathered_k, grad_gathered_v, if_accumulate=True
    ):
        """Backward pass: scatter gradients from gathered KV back to original positions.

        Args:
            grad_gathered_k: [B, H, max_activated, D]
            grad_gathered_v: [B, H, max_activated, D]
            if_accumulate: If True, accumulate into local gradients; else return raw.

        Returns:
            grad_k: [B, H, S/P, D] or raw received gradients
            grad_v: [B, H, S/P, D] or raw received gradients
        """
        if not self.forward_cache:
            raise RuntimeError("Must call forward() before backward propagation")

        k_shape = self.forward_cache["k_shape"]
        v_shape = self.forward_cache["v_shape"]
        send_indices = self.forward_cache["send_indices"]
        send_lengths = self.forward_cache["send_lengths"]
        recv_lengths = self.forward_cache["recv_lengths"]
        linear_indices = self.forward_cache["linear_indices"]
        device = self.forward_cache["device"]
        dtype = self.forward_cache["dtype"]

        B, H, local_seq_len, D = k_shape
        world_size = dist.get_world_size(self.comm_group)

        grad_k = torch.zeros(k_shape, dtype=dtype, device=device)
        grad_v = torch.zeros(v_shape, dtype=dtype, device=device)

        # Extract gradients to send back
        send_grad_k = grad_gathered_k.view(-1, D)[linear_indices]
        send_grad_v = grad_gathered_v.view(-1, D)[linear_indices]

        total_send_length = send_lengths.sum().item()
        recv_grad_k = torch.empty(total_send_length, D, dtype=dtype, device=device)
        recv_grad_v = torch.empty_like(recv_grad_k)

        with record_function("backward_all_to_all_kv"):
            # Reverse: swap send/recv split sizes
            dist.all_to_all_single(
                recv_grad_k, send_grad_k,
                output_split_sizes=send_lengths.tolist(),
                input_split_sizes=recv_lengths.tolist(),
                group=self.comm_group,
            )
            dist.all_to_all_single(
                recv_grad_v, send_grad_v,
                output_split_sizes=send_lengths.tolist(),
                input_split_sizes=recv_lengths.tolist(),
                group=self.comm_group,
            )

        if not if_accumulate:
            return recv_grad_k, recv_grad_v

        # Accumulate gradients back to original local positions
        start_idx = 0
        for rank in range(world_size):
            length = send_lengths[rank]
            if length > 0:
                rank_indices = send_indices[:, start_idx : start_idx + length]
                b_idx = rank_indices[0]
                h_idx = rank_indices[1]
                s_idx = rank_indices[2]

                rank_grad_k = recv_grad_k[start_idx : start_idx + length]
                rank_grad_v = recv_grad_v[start_idx : start_idx + length]

                grad_k.view(-1, D).scatter_add_(
                    0,
                    (b_idx * H * local_seq_len + h_idx * local_seq_len + s_idx)
                    .to(torch.int64).unsqueeze(1).expand(-1, D),
                    rank_grad_k,
                )
                grad_v.view(-1, D).scatter_add_(
                    0,
                    (b_idx * H * local_seq_len + h_idx * local_seq_len + s_idx)
                    .to(torch.int64).unsqueeze(1).expand(-1, D),
                    rank_grad_v,
                )

                start_idx += length

        return grad_k, grad_v

    def clear_cache(self):
        """Clear the forward cache."""
        self.forward_cache.clear()

    def __call__(self, k, v, activated_indices, auto_grad=True):
        """Convenience interface. Calls forward().

        Note: auto_grad=True is not fully implemented; use SparseKVGatherFunction
        for automatic gradient tracking.
        """
        if auto_grad and (k.requires_grad or v.requires_grad):
            import warnings
            warnings.warn(
                "auto_grad=True is not available; use SparseKVGatherFunction. "
                "Falling back to forward-only.",
                UserWarning,
            )
            return self.forward(k, v, activated_indices)
        else:
            return self.forward(k, v, activated_indices)
