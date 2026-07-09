"""
Ulysses Context-Parallel Attention — processor-level communication glue.

Ulysses CP scatters the sequence across ranks and, per attention layer, does an
all-to-all so each rank ends up with ALL sequence positions but only a subset of
heads (head-parallel), runs local attention, then all-to-all's back to the
original sequence-parallel layout.

This module provides the two processor-level steps:
  - ulysses_gather_qkv:     QKV all-to-all (seq→head parallel) before compute
  - ulysses_scatter_output: output all-to-all (head→seq parallel) after compute
"""

import torch

from .all_to_all import SeqAllToAll4D
from .sparse_hcp import SeqAllToAllBalanced4D


def ulysses_gather_qkv(
    cp_group,
    query,              # [B, S/P, H, D]
    key,
    value,
    use_balanced: bool,
    idx_list,           # head permutation (balanced only)
    num_list,           # per-rank head counts (balanced only)
    timed: bool = False,
):
    """QKV all-to-all: seq-parallel → head-parallel.

    Returns (query, key, value, qkv_a2a_ms). ms is 0.0 when timed is False.
    """
    ev0 = ev1 = None
    if timed:
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()

    if use_balanced:
        query = SeqAllToAllBalanced4D.apply(
            cp_group, query, 2, 1, False, idx_list, num_list
        )
        key = SeqAllToAllBalanced4D.apply(
            cp_group, key, 2, 1, False, idx_list, num_list
        )
        value = SeqAllToAllBalanced4D.apply(
            cp_group, value, 2, 1, False, idx_list, num_list
        )
    else:
        query = SeqAllToAll4D.apply(cp_group, query, 2, 1)
        key = SeqAllToAll4D.apply(cp_group, key, 2, 1)
        value = SeqAllToAll4D.apply(cp_group, value, 2, 1)

    qkv_a2a_ms = 0.0
    if timed:
        ev1.record()
        torch.cuda.synchronize()
        qkv_a2a_ms = ev0.elapsed_time(ev1)

    return query, key, value, qkv_a2a_ms


def ulysses_scatter_output(
    cp_group,
    hidden_states,      # [B, H_local, S, D]
    use_balanced: bool,
    idx_list,
    num_list,
    batch_size: int,
    heads: int,
    head_dim: int,
    timed: bool = False,
):
    """Output all-to-all: head-parallel → seq-parallel, then reshape to [B, S/P, H*D].

    Returns (hidden_states, out_a2a_ms).
    """
    ev0 = ev1 = None
    if timed:
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()

    if use_balanced:
        hidden_states = SeqAllToAllBalanced4D.apply(
            cp_group, hidden_states.transpose(1, 2), 1, 2,
            False, idx_list, num_list,
        )
    else:
        hidden_states = SeqAllToAll4D.apply(
            cp_group, hidden_states.transpose(1, 2), 1, 2,
        )

    out_a2a_ms = 0.0
    if timed:
        ev1.record()
        torch.cuda.synchronize()
        out_a2a_ms = ev0.elapsed_time(ev1)

    # Reshape to [B, S/P, H*D]
    hidden_states = hidden_states.reshape(
        batch_size, -1, heads * head_dim
    )
    return hidden_states, out_a2a_ms
