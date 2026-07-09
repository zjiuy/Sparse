"""
Unified Context Parallel Attention — Mode-Switchable CP.

Drop-in replacement that combines all four CP-attention strategies into a single
module. Switch between them by passing a `mode` string or `CPMode` enum value.

Modes:
    "all_to_all_sparse"     SparseCPAttention              — all-to-all sparse KV gather
    "ring_dense"            RingCPAttention                — ring, FULL KV block per step
    "ring_sparse"           RingSparseCPAttention          — ring, SPARSE (union) payload
    "pipeline_ring_sparse"  PipelineRingSparseCPAttention  — ring-sparse with comm/compute overlap

All modes share the same interface and produce identical results.

Usage:
    from svg.parallel.cp_attention import CPAttention, CPMode

    attn = CPAttention(layer_id, comm_manager, mode="ring_sparse")
    output = attn(q, k, v, activated_indices, scale=scale)
"""

from __future__ import annotations

import enum
from typing import Dict, Optional, Union

import torch
import torch.nn as nn

from .comm_group import CommGroupManager


# ═══════════════════════════════════════════════════════════════════════════════
# Mode enum
# ═══════════════════════════════════════════════════════════════════════════════


class CPMode(enum.Enum):
    """Context Parallel communication strategy."""

    ALL_TO_ALL_SPARSE = "all_to_all_sparse"
    RING_DENSE = "ring_dense"
    RING_SPARSE = "ring_sparse"
    PIPELINE_RING_SPARSE = "pipeline_ring_sparse"

    @classmethod
    def _missing_(cls, value):
        """Case-insensitive string lookup."""
        if isinstance(value, str):
            lower = value.lower()
            for member in cls:
                if member.value == lower:
                    return member
        return None


# Canonical mode strings → enum
_MODE_MAP: Dict[str, CPMode] = {
    "all_to_all_sparse": CPMode.ALL_TO_ALL_SPARSE,
    "ring_dense": CPMode.RING_DENSE,
    "ring_sparse": CPMode.RING_SPARSE,
    "pipeline_ring_sparse": CPMode.PIPELINE_RING_SPARSE,
}


# ═══════════════════════════════════════════════════════════════════════════════
# Unified Module
# ═══════════════════════════════════════════════════════════════════════════════


class CPAttention(nn.Module):
    """Unified Context-Parallel Attention with mode switching.

    Parameters:
        layer_id: Layer index used to look up communication groups.
        comm_manager: Manages process groups for CP communication.
        mode: "all_to_all_sparse" | "ring_dense" | "ring_sparse"
              | "pipeline_ring_sparse". Default: "ring_sparse".
    """

    _backend: nn.Module

    def __init__(
        self,
        layer_id: int,
        comm_manager: CommGroupManager = None,
        mode: Union[str, CPMode] = "ring_sparse",
    ):
        super().__init__()
        self.layer_id = layer_id
        self.comm_manager = comm_manager

        self._mode = CPMode(mode) if not isinstance(mode, CPMode) else mode
        if self._mode is None:
            raise ValueError(
                f"Unknown CP mode: {mode!r}. "
                f"Valid modes: {list(_MODE_MAP.keys())}"
            )

        self._backend = self._build_backend()

    # ── Properties ──────────────────────────────────────────────────────────

    @property
    def mode(self) -> CPMode:
        """The active CP mode (read-only after construction)."""
        return self._mode

    @property
    def comm_group(self):
        if self.comm_manager is None:
            return None
        return self.comm_manager.get_comm_group(self.layer_id)

    # ── Backend construction ─────────────────────────────────────────────────

    def _build_backend(self) -> nn.Module:
        """Instantiate the underlying CP module for the chosen mode."""
        if self._mode == CPMode.ALL_TO_ALL_SPARSE:
            from .sparse_cp_attention import SparseCPAttention
            return SparseCPAttention(self.layer_id, self.comm_manager)
        elif self._mode == CPMode.RING_DENSE:
            from .ring_cp_attention import RingCPAttention
            return RingCPAttention(self.layer_id, self.comm_manager)
        elif self._mode == CPMode.RING_SPARSE:
            from .ring_sparse_cp_attention import RingSparseCPAttention
            return RingSparseCPAttention(self.layer_id, self.comm_manager)
        elif self._mode == CPMode.PIPELINE_RING_SPARSE:
            from .pipeline_ring_sparse_cp_attention import PipelineRingSparseCPAttention
            return PipelineRingSparseCPAttention(self.layer_id, self.comm_manager)
        else:
            raise RuntimeError(f"Unreachable: unknown mode {self._mode}")

    # ── Forward ──────────────────────────────────────────────────────────────

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        activated_indices: torch.Tensor,
        scale: Optional[float] = None,
    ) -> torch.Tensor:
        """Run context-parallel attention.

        Args:
            q, k, v: [B, H, S/P, D] — seq-parallel.
            activated_indices: [B, H, S] — bool mask of global KV positions.
            scale: attention scale (default: 1/sqrt(D)).

        Returns:
            output: [B, H, S/P, D] — seq-parallel attention result.
        """
        return self._backend(q, k, v, activated_indices, scale=scale)

    def clear_cache(self):
        """Clear any internal caches in the backend."""
        if hasattr(self._backend, "clear_cache"):
            self._backend.clear_cache()
