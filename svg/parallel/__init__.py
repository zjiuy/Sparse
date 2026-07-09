"""
SVG Parallel: Distributed Context Parallelism (CP) and Sparse CP (SP) modules.

Ported from DSVcode, adapted to use SVG's kernel infrastructure (flashinfer/Triton/CUDA).

Modes (via CPAttention dispatcher):
    - "all_to_all_sparse"    : SparseCPAttention (all-to-all sparse KV gather)
    - "ring_dense"           : RingCPAttention (ring, dense payload, streaming)
    - "ring_sparse"          : RingSparseCPAttention (ring, sparse union payload)
    - "pipeline_ring_sparse" : PipelineRingSparseCPAttention (sparse + comm/compute overlap)
"""

from .comm_group import CommGroupManager
from .all_to_all import SeqAllToAll4D, all_to_all_4D
from .sparse_hcp import (
    SeqAllToAllBalanced4D,
    all_to_all_balanced_4D,
    solve_optimal_head_allocation,
)
from .sparse_kv_gather import SparseKVGather
from .balance_utils import (
    active_block_burden,
    assemble_global_burden,
    clear_allocation_cache,
    local_head_ids_from_alloc,
    resolve_sp_allocation,
    set_current_step,
    set_layer_burden,
    set_sp_config,
    uniform_allocation,
)
from .cp_ulysses import ulysses_gather_qkv, ulysses_scatter_output
from .sparse_cp_attention import (
    SparseCPAttention,
    SparseKVGatherFunction,
    build_activated_indices_from_topk,
)
from .ring_cp_attention import RingCPAttention, RingKVGatherFunction, RingStreamAttnFunction
from .ring_sparse_cp_attention import RingSparseCPAttention, RingSparseKVGatherFunction
from .pipeline_ring_sparse_cp_attention import (
    PipelineRingSparseCPAttention,
    PipelineRingSparseAttnFunction,
)
from .cp_attention import CPAttention, CPMode

__all__ = [
    # Communication
    "CommGroupManager",
    "SeqAllToAll4D",
    "all_to_all_4D",
    "SeqAllToAllBalanced4D",
    "all_to_all_balanced_4D",
    # All-to-all SP
    "SparseKVGather",
    "SparseKVGatherFunction",
    "SparseCPAttention",
    "build_activated_indices_from_topk",
    # Ring CP (dense payload, streaming)
    "RingCPAttention",
    "RingKVGatherFunction",
    "RingStreamAttnFunction",
    # Ring sparse CP (sparse payload)
    "RingSparseCPAttention",
    "RingSparseKVGatherFunction",
    # Pipeline ring sparse CP
    "PipelineRingSparseCPAttention",
    "PipelineRingSparseAttnFunction",
    # Unified dispatcher
    "CPAttention",
    "CPMode",
    # Ulysses CP
    "ulysses_gather_qkv",
    "ulysses_scatter_output",
    # Load balancing
    "solve_optimal_head_allocation",
    "active_block_burden",
    "assemble_global_burden",
    "resolve_sp_allocation",
    "uniform_allocation",
    "local_head_ids_from_alloc",
    "set_sp_config",
    "set_current_step",
    "set_layer_burden",
    "clear_allocation_cache",
]
