"""
Sparse Ulysses Standard — Non-Balanced Baseline
================================================

This is the simplest Ulysses variant for baseline comparison against the
balanced (V1/V2) implementations:

    ① Uniform All-to-All  → head-parallel (H/P heads per rank, full sequence)
    ② Local K-Means       → per-head clustering
    ③ Dynamic map         → select Q×K blocks
    ④ Permute by labels   → group tokens by cluster
    ⑤ Block-sparse attn   → SAP or EAR variant
    ⑥ Inverse permute
    ⑦ Uniform All-to-All  → back to seq-parallel

NO load balancing, NO head redistribution, NO stats gathering.
Every rank always holds exactly H/P heads — pure uniform Ulysses.
Per-layer centroid cache for K-Means warm-start (same as V2).

TWO all-to-all collectives per step (one forward, one reverse).  All-to-all
element counts are uniform (H/P heads per rank), so the communication is
symmetrical.

This module reuses the uniform A2A primitives from sparse_ulysses_v2.py to
avoid code duplication.

Tensor format: [B, H, S, D] throughout (SVG convention).
"""

import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

# Reuse uniform A2A primitives from V2 (identical to V1's copies — no duplication).
from svg.models.wan.sparse_ulysses_v2 import (
    _uniform_a2a_seq_to_head,
    _uniform_a2a_head_to_seq,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Main Standard Ulysses Attention
# ═══════════════════════════════════════════════════════════════════════════════


class StandardUlyssesAttention:
    """Standard (non-balanced) sparse Ulysses — uniform H/P heads per rank.

    This is the communication-only baseline.  Every denoising step:
      - One uniform all-to-all (seq→head)
      - Local K-Means clustering (cold-start every call, no centroid cache)
      - Block-sparse attention (SAP or EAR)
      - One uniform all-to-all (head→seq)

    No load balancing, no head redistribution, no centroid exchange.
    """

    def __init__(
        self,
        cp_group,
        num_heads: int,
        head_dim: int,
        num_q_centroids: int,
        num_k_centroids: int,
        top_p: float = 0.9,
        min_kc_ratio: float = 0.0,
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

        self.step_count = 0
        self.timing_records: List[Dict] = []
        # Per-layer centroid cache for K-Means warm-start (same as V2).
        self._centroid_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        # Per-denoising-step aggregation state.
        self._cur_timestep = None
        self._step_acc: Dict[str, float] = {}
        self.step_log_file: Optional[str] = None  # set to a path to also save STEP logs

    # ------------------------------------------------------------------
    # Main forward entry point  (same signature as SparseUlyssesV2Attention)
    # ------------------------------------------------------------------

    def forward(
        self,
        query: torch.Tensor,   # [B, H, S, D] FULL sequence (NOT pre-sharded)
        key: torch.Tensor,
        value: torch.Tensor,
        layer_idx: int,
        timestep: torch.Tensor,
        kmeans_step_fn,
        identify_map_fn,
        block_sparse_fn,
        permute_fn,
        inv_permute_fn,
        scatter_mean_fn=None,
        is_ear: bool = False,
        is_full_attention: bool = False,
    ) -> Tuple[torch.Tensor, Dict]:
        B, H, S_full, D = query.shape
        P = self.world_size
        assert H == self.H
        assert S_full % P == 0, \
            f"Sequence length {S_full} not divisible by world_size {P}."
        S_local = S_full // P
        heads_per_rank = H // P

        # ================================================================
        # ⓪ Seq scatter: each rank keeps S/P of the sequence.
        #    The pipeline runs FULL sequence on every rank, so we shard
        #    before the Ulysses A2A and all_gather at the end.
        # ================================================================
        q_shard = query[:, :, self.rank * S_local:(self.rank + 1) * S_local, :].contiguous()
        k_shard = key[:,   :, self.rank * S_local:(self.rank + 1) * S_local, :].contiguous()
        v_shard = value[:, :, self.rank * S_local:(self.rank + 1) * S_local, :].contiguous()

        # ================================================================
        # ① Uniform All-to-All: seq-parallel → head-parallel
        #    Each rank gets H/P heads with the FULL sequence.
        # ================================================================
        t0 = time.time()
        q_u = _uniform_a2a_seq_to_head(q_shard, self.cp_group)
        k_u = _uniform_a2a_seq_to_head(k_shard, self.cp_group)
        v_u = _uniform_a2a_seq_to_head(v_shard, self.cp_group)
        if query.is_cuda:
            torch.cuda.synchronize()
        a2a_fwd_ms = (time.time() - t0) * 1000.0

        H_u = q_u.shape[1]   # = heads_per_rank
        S = q_u.shape[2]     # full sequence

        # ================================================================
        # ② Local K-Means (warm-start from per-layer centroid cache)
        # ================================================================
        t1 = time.time()
        init_centroids = self._centroid_cache.get(layer_idx, None)
        qlabels, qcentroids, qc_sizes, _, klabels, kcentroids, kc_sizes, _ = \
            kmeans_step_fn(q_u, k_u, layer_idx, init_centroids=init_centroids)
        # Cache centroids for next call (same layer, future step).
        self._centroid_cache[layer_idx] = (qcentroids.detach(), kcentroids.detach())

        qc_sizes_v = qc_sizes.view(B, H_u, self.num_qc)
        kc_sizes_v = kc_sizes.view(B, H_u, self.num_kc)
        qcentroids_v = qcentroids.view(B, H_u, self.num_qc, D)
        kcentroids_v = kcentroids.view(B, H_u, self.num_kc, D)

        # ================================================================
        # ③ Dynamic map identification
        # ================================================================
        if is_ear:
            # EAR: placeholder map for stats; real estimate_map computed after permute.
            dynamic_map = identify_map_fn(
                qcentroids_v, kcentroids_v, qc_sizes_v, kc_sizes_v,
                self.top_p, self.min_kc_ratio,
            )
        else:
            dynamic_map = identify_map_fn(
                qcentroids_v, kcentroids_v, qc_sizes_v, kc_sizes_v,
                self.top_p, self.min_kc_ratio,
            )
        if query.is_cuda:
            torch.cuda.synchronize()
        kmeans_ms = (time.time() - t1) * 1000.0

        # ================================================================
        # ④ Permute by cluster labels
        # ================================================================
        qlabels_flat = qlabels.view(B * H_u, S)
        klabels_flat = klabels.view(B * H_u, S)

        q_perm, q_sorted_idx = permute_fn(q_u, qlabels_flat, dim=2)
        k_perm, k_sorted_idx = permute_fn(k_u, klabels_flat, dim=2)
        v_perm, _ = permute_fn(v_u, klabels_flat, dim=2, sorted_indices=k_sorted_idx)

        # ================================================================
        # ⑤ Block-sparse attention (SAP or EAR variant) — TIMED
        # ================================================================
        t2 = time.time()
        if is_ear:
            # EAR: compute v centroids, then error-aware routing
            vcentroids = scatter_mean_fn(
                v_perm.view(B, H_u, S, D),
                kc_sizes_v,
            ).view(B, H_u, self.num_kc, D)

            from svg.kmeans_utils import identify_dynamic_map_estimated
            estimate_map = identify_dynamic_map_estimated(
                q_perm, k_perm, v_perm, qc_sizes_v, kc_sizes_v,
                qcentroids_v, kcentroids_v, vcentroids,
                top_p=self.top_p, gamma=1, min_kc_ratio=0.05,
            ).contiguous()
            output_perm = block_sparse_fn(
                q_perm, k_perm, v_perm, kcentroids_v, vcentroids,
                estimate_map, qc_sizes_v, kc_sizes_v, is_cpu=False,
            )
        else:
            output_perm = block_sparse_fn(
                q_perm, k_perm, v_perm,
                dynamic_map.view(B, H_u, self.num_qc, self.num_kc),
                qc_sizes_v, kc_sizes_v, is_cpu=False,
            )
        if query.is_cuda:
            torch.cuda.synchronize()
        compute_ms = (time.time() - t2) * 1000.0

        # ================================================================
        # ⑥ Inverse permute
        # ================================================================
        attn_h = inv_permute_fn(output_perm, q_sorted_idx, dim=2)  # [B, H_u, S, D]

        # ================================================================
        # ⑦ Uniform All-to-All reverse: head-parallel → seq-parallel
        # ================================================================
        t3 = time.time()
        output_shard = _uniform_a2a_head_to_seq(attn_h, self.cp_group)
        # output_shard: [B, H, S_local, D] — one rank's sequence chunk

        # ⓪ All-gather to reconstruct FULL sequence (undo step ⓪'s scatter).
        gathered = [torch.empty_like(output_shard) for _ in range(P)]
        if P > 1:
            dist.all_gather(gathered, output_shard, group=self.cp_group)
        else:
            gathered = [output_shard]
        output = torch.cat(gathered, dim=2)  # [B, H, S_full, D]
        if query.is_cuda:
            torch.cuda.synchronize()
        a2a_rev_ms = (time.time() - t3) * 1000.0

        # ================================================================
        # Record timing
        # ================================================================
        timing = {
            'rank': self.rank,
            'step': self.step_count,
            'layer': layer_idx,
            'mode': 'standard_ulysses',
            'a2a_fwd_ms': a2a_fwd_ms,
            'kmeans_ms': kmeans_ms,
            'compute_ms': compute_ms,
            'a2a_rev_ms': a2a_rev_ms,
            'total_ms': a2a_fwd_ms + kmeans_ms + compute_ms + a2a_rev_ms,
            'local_heads': H_u,
        }
        self.timing_records.append(timing)

        if self.rank == 0 and self.step_count % 10 == 0:
            print(
                f"[SU-std] step={self.step_count:3d} L={layer_idx:2d} "
                f"heads={H_u:2d} a2a_fwd={a2a_fwd_ms:6.2f} kms={kmeans_ms:6.2f} "
                f"comp={compute_ms:7.2f} rev={a2a_rev_ms:6.2f} (ms)",
                flush=True,
            )

        # ── Per-denoising-step aggregation ──────────────────────────
        t_val = timestep.item() if hasattr(timestep, 'item') else timestep
        if self._cur_timestep is not None and t_val != self._cur_timestep:
            self._flush_step_summary()
            self._step_acc = {}
        self._cur_timestep = t_val
        if not self._step_acc:
            self._step_acc = {'a2a_fwd': 0.0, 'kmeans': 0.0,
                              'compute': 0.0, 'a2a_rev': 0.0, 'layers': 0}
        self._step_acc['a2a_fwd'] += a2a_fwd_ms
        self._step_acc['kmeans'] += kmeans_ms
        self._step_acc['compute'] += compute_ms
        self._step_acc['a2a_rev'] += a2a_rev_ms
        self._step_acc['layers'] += 1

        self.step_count += 1
        if output.device != query.device:
            output = output.to(query.device)
        return output, timing

    # ------------------------------------------------------------------
    # Summary / reporting
    # ------------------------------------------------------------------

    def _flush_step_summary(self):
        """Print per-step aggregated timing (all layers in one denoising step)."""
        if not self._step_acc or self._step_acc.get('layers', 0) == 0:
            return
        acc = self._step_acc
        total = acc['a2a_fwd'] + acc['kmeans'] + acc['compute'] + acc['a2a_rev']
        line = (
            f"rank={self.rank} [SU-std] DENOISE STEP ts={self._cur_timestep} "
            f"a2a_fwd={acc['a2a_fwd']:.1f} kms={acc['kmeans']:.1f} "
            f"comp={acc['compute']:.1f} rev={acc['a2a_rev']:.1f} | "
            f"total={total:.1f}ms layers={int(acc['layers'])}"
        )
        print(line, flush=True)
        if self.step_log_file:
            with open(self.step_log_file, "a") as f:
                f.write(line + "\n")

    def print_summary(self):
        # Flush last denoising step's aggregate.
        self._flush_step_summary()
        """Print timing summary across all recorded steps."""
        import numpy as np
        recs = self.timing_records
        if not recs:
            print("[SU-std] no timing records.")
            return

        a2a_fwd = [r['a2a_fwd_ms'] for r in recs]
        kmeans  = [r['kmeans_ms'] for r in recs]
        comps   = [r['compute_ms'] for r in recs]
        revs    = [r['a2a_rev_ms'] for r in recs]
        totals  = [r['total_ms'] for r in recs]

        print(f"\n{'='*60}")
        print(f"[Sparse-Ulysses-Standard] Timing Summary  (records={len(recs)})")
        print(f"  {'':>10} {'mean':>8} {'max':>8} {'min':>8}")
        print(f"  {'a2a_fwd':>10} {np.mean(a2a_fwd):8.2f} {np.max(a2a_fwd):8.2f} {np.min(a2a_fwd):8.2f}  ms")
        print(f"  {'kmeans':>10} {np.mean(kmeans):8.2f} {np.max(kmeans):8.2f} {np.min(kmeans):8.2f}  ms")
        print(f"  {'compute':>10} {np.mean(comps):8.2f} {np.max(comps):8.2f} {np.min(comps):8.2f}  ms")
        print(f"  {'rev':>10} {np.mean(revs):8.2f} {np.max(revs):8.2f} {np.min(revs):8.2f}  ms")
        print(f"  {'total':>10} {np.mean(totals):8.2f} {np.max(totals):8.2f} {np.min(totals):8.2f}  ms")

        # Per-rank compute distribution for the last step
        by_step = {}
        for r in recs:
            by_step.setdefault(r['step'], {})[r['rank']] = r['compute_ms']
        if by_step:
            latest = max(by_step.keys())
            per_rank = by_step[latest]
            times = list(per_rank.values())
            imb = max(times) / (min(times) + 1e-8)
            print(f"\n  Last step (#{latest}) per-rank compute:")
            for r, t in sorted(per_rank.items()):
                bar = '█' * int(t / (max(times) + 1e-8) * 40)
                print(f"    Rank {r}: {t:8.2f}ms {bar}")
            print(f"  Imbalance: {imb:.3f}x  std: {np.std(times):.2f}ms")
        print(f"{'='*60}\n")


# ═══════════════════════════════════════════════════════════════════════════════
# Factory
# ═══════════════════════════════════════════════════════════════════════════════


def create_standard_ulysses_attention(
    cp_group,
    num_heads: int,
    head_dim: int,
    num_q_centroids: int = 50,
    num_k_centroids: int = 200,
    top_p: float = 0.9,
    min_kc_ratio: float = 0.0,
) -> StandardUlyssesAttention:
    """Factory for StandardUlyssesAttention (non-balanced Ulysses baseline)."""
    return StandardUlyssesAttention(
        cp_group=cp_group,
        num_heads=num_heads,
        head_dim=head_dim,
        num_q_centroids=num_q_centroids,
        num_k_centroids=num_k_centroids,
        top_p=top_p,
        min_kc_ratio=min_kc_ratio,
    )
