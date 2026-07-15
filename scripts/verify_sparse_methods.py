"""Quick verification: are sparse_p2p and sparse_all_gather actually different?"""
import torch
import torch.distributed as dist

dist.init_process_group(backend="nccl")

from svg.models.wan.sparse_ulysses_v3 import (
    ring_p2p_sparse_attention as p2p,
    ring_all_gather_sparse_attention as ag,
    ring_p2p_overlap_sparse_attention as p2p_overlap,
)

rank = dist.get_rank()
if rank == 0:
    print(f"p2p is ag:         {p2p is ag}")
    print(f"p2p is p2p_overlap: {p2p is p2p_overlap}")
    print(f"p2p name:           {p2p.__name__}")
    print(f"ag name:            {ag.__name__}")
    print(f"p2p_overlap name:   {p2p_overlap.__name__}")

    # Also check source code line counts (should be different)
    import inspect
    print(f"\np2p source lines:         {len(inspect.getsource(p2p).splitlines())}")
    print(f"ag source lines:          {len(inspect.getsource(ag).splitlines())}")
    print(f"p2p_overlap source lines: {len(inspect.getsource(p2p_overlap).splitlines())}")

    if p2p is ag:
        print("\n*** BUG: p2p and ag are the SAME function! ***")
    else:
        print("\nOK: different functions — results are real, not a code-path bug.")

dist.destroy_process_group()
