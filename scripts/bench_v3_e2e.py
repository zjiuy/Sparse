"""End-to-end V3 attention benchmark — simulates one transformer layer forward.

Compares all sparse_ulysses_v3 modes at realistic inference scale
(long sequences, short steps).  Each forward includes:
  scatter → K-Means → [A2A] → [ring] → attention → reverse

Run:
    torchrun --nproc_per_node=4 scripts/bench_v3_e2e.py   # hybrid (U=2,R=2)
    torchrun --nproc_per_node=2 scripts/bench_v3_e2e.py   # ring mode
"""

import json
import os
import time
from datetime import datetime

import torch
import torch.distributed as dist

from unittest import mock

LOG_DIR = os.environ.get("BENCH_LOG_DIR", "./logs/bench")
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
WARMUP = 2
ITERS = 5


def _mock_kmeans(x_flat, n_clusters, max_iters=3, init_centroids=None, cp_group=None):
    """Fast synthetic K-Means: random labels + centroids."""
    BH, S, D = x_flat.shape
    labels = torch.randint(0, n_clusters, (BH, S), device=x_flat.device, dtype=torch.int64)
    centroids = torch.randn(BH, n_clusters, D, device=x_flat.device, dtype=x_flat.dtype)
    sizes = torch.ones(BH, n_clusters, device=x_flat.device, dtype=torch.float) * (S / n_clusters)
    return labels, centroids, sizes, torch.tensor(3)


def bench_fn(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return sum(times) / len(times), min(times), max(times)


def main():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = rank % torch.cuda.device_count()
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    gpu_name = torch.cuda.get_device_name(local_rank)

    from svg.models.wan.sparse_ulysses_v3 import SparseUlyssesV3Attention

    LOG_BASE = os.path.join(LOG_DIR, f"v3_e2e_P{world_size}_{TIMESTAMP}")
    LOG_TXT = LOG_BASE + ".txt"

    def log_print(msg=""):
        print(msg)
        if rank == 0:
            os.makedirs(LOG_DIR, exist_ok=True)
            with open(LOG_TXT, "a", encoding="utf-8") as f:
                f.write(msg + "\n")

    # Determine mode and topology from world_size
    if world_size == 1:
        mode, U, R = "ulysses_standard", 1, 1
    elif world_size == 2:
        mode, U, R = "ring", 1, 2          # pure ring, 2 GPUs
    elif world_size == 4:
        mode, U, R = "hybrid", 2, 2        # 2D mesh
    else:
        mode, U, R = "hybrid", world_size // 2, 2

    # ── Configs: long sequences, 32 or 16 heads ──
    CONFIGS = [
        # (B, H, S_full, D, label)
        (1, 32,  16384, 128, "S=16K  H=32"),
        (1, 32,  32768, 128, "S=32K  H=32"),
        (1, 16,  65536, 128, "S=65K  H=16"),
        (1, 16, 131072, 128, "S=131K H=16"),
    ]

    # ── ring_method variants to compare ──
    VARIANTS = [
        # (attn_mode, ring_method, label)
        ("ring_full", "p2p_seq",        "dense_p2p_seq"),
        ("ring_full", "p2p_overlap",    "dense_p2p_overlap"),
        ("ring_full", "p2p_sparse",     "sparse_p2p"),
    ]
    if world_size == 2:
        VARIANTS.append(("ring_full", "all_gather",       "dense_all_gather"))
        VARIANTS.append(("ring_full", "all_gather_sparse","sparse_all_gather"))

    if rank == 0:
        log_print(f"\n{'='*100}")
        log_print(f"  V3 End-to-End Forward Benchmark")
        log_print(f"  P={world_size}  mode={mode}  U={U}  R={R}")
        log_print(f"  GPU: {gpu_name}")
        log_print(f"  warmup={WARMUP}  iters={ITERS}")
        log_print(f"{'='*100}")

    def _sparse_id_map(qcv, kcv, qsz, ksz, p, mkr=0):
        """Mock dynamic_map with configurable density via top_p."""
        B2, H2, qc2, D2 = qcv.shape
        kc2 = kcv.shape[2]
        # Create a mask where top-p fraction of K-clusters are active per Q-cluster
        keep_count = max(1, int(kc2 * p))
        dmap = torch.zeros(B2, H2, qc2, kc2, dtype=torch.bool, device=qcv.device)
        dmap[:, :, :, :keep_count] = True  # simplified: first keep_count K-clusters active
        return dmap

    with mock.patch("svg.kmeans_utils.batch_kmeans_Euclid", side_effect=_mock_kmeans), \
         mock.patch("svg.kmeans_utils.batch_kmeans_euclid_sp", side_effect=_mock_kmeans), \
         mock.patch("svg.kmeans_utils.identify_dynamic_map", side_effect=_sparse_id_map):

        for (B, H, S, D, label) in CONFIGS:
            if S % world_size != 0:
                if rank == 0:
                    log_print(f"  ⏭ {label}  SKIP (S not divisible by P)")
                continue

            S_local = S // world_size
            torch.manual_seed(42 + rank)

            # ── Create data on each GPU (simulates the full pipeline) ──
            q = torch.randn(B, H, S, D, device=device, dtype=torch.bfloat16)
            k = torch.randn(B, H, S, D, device=device, dtype=torch.bfloat16)
            v = torch.randn(B, H, S, D, device=device, dtype=torch.bfloat16)
            timestep = torch.tensor([10], device=device)

            # Dummy callbacks (V3 runs K-Means internally but needs these for API compat)
            def mock_kms(qf, kf, lidx, init_c=None):
                BH2, S2, D2 = qf.shape
                qc2, kc2 = 5, 10
                return (torch.zeros(BH2, S2, dtype=torch.int64, device=device),
                        torch.randn(BH2, qc2, D2, device=device, dtype=qf.dtype),
                        torch.ones(BH2, qc2, device=device) * (S2 // qc2),
                        torch.tensor(3),
                        torch.zeros(BH2, S2, dtype=torch.int64, device=device),
                        torch.randn(BH2, kc2, D2, device=device, dtype=qf.dtype),
                        torch.ones(BH2, kc2, device=device) * (S2 // kc2),
                        torch.tensor(3))

            def mock_id_map(qcv, kcv, qsz, ksz, p, mkr=0):
                return torch.ones(qcv.shape[0], qcv.shape[1], qcv.shape[2], kcv.shape[2],
                                  dtype=torch.bool, device=device)

            def mock_block_sparse(qp, kp, vp, *a, **kw):
                scale = D ** -0.5
                attn = torch.softmax(torch.matmul(qp, kp.transpose(-2, -1)) / scale, dim=-1)
                return torch.matmul(attn, vp)

            def mock_permute(t, labels, dim, **kw):
                return t.contiguous(), torch.arange(t.shape[0] * t.shape[1] * t.shape[2],
                                                    device=device).reshape(t.shape[0] * t.shape[1], t.shape[2])

            def mock_inv(t, idx, dim):
                return t

            if rank == 0:
                mem_local = k.numel() * k.element_size() / 1024**2
                log_print(f"\n  ── {label} ──  local_KV={mem_local:.0f}MiB  S_local={S_local}")
                log_print(f"      {'Variant':<22s} {'avg':>8s}  {'min':>8s}  {'max':>8s}  {'vs dense_p2p_seq':>15s}")

            baseline = None
            for attn_mode, ring_m, var_name in VARIANTS:
                try:
                    su = SparseUlyssesV3Attention(
                        cp_group=dist.group.WORLD if world_size > 1 else None,
                        num_heads=H, head_dim=D,
                        mode=mode,
                        ulysses_size=U, ring_size=R,
                        num_q_centroids=50, num_k_centroids=200,
                        top_p=0.9,
                        attention_mode=attn_mode,
                        ring_method=ring_m,
                    )

                    def run_fwd():
                        return su.forward(
                            q, k, v, layer_idx=0, timestep=timestep,
                            kmeans_step_fn=mock_kms,
                            identify_map_fn=mock_id_map,
                            block_sparse_fn=mock_block_sparse,
                            permute_fn=mock_permute,
                            inv_permute_fn=mock_inv,
                            is_ear=False,
                        )

                    avg, mn, mx = bench_fn(run_fwd, WARMUP, ITERS)
                    if baseline is None:
                        baseline = avg
                    speedup = baseline / avg
                    tag = f"{speedup:.2f}x ⬆" if speedup > 1.05 else (f"{speedup:.2f}x ⬇" if speedup < 0.95 else f"{speedup:.2f}x —")
                    if rank == 0:
                        log_print(f"      {var_name:<22s} {avg:7.2f}ms {mn:7.2f}ms {mx:7.2f}ms  {tag:>15s}")

                except Exception as e:
                    if rank == 0:
                        log_print(f"      {var_name:<22s} {'ERR':>8s}  {e}")
                    import traceback
                    traceback.print_exc()

    if rank == 0:
        log_print(f"\n{'='*100}\n")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
