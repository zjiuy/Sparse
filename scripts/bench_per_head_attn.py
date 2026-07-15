#!/usr/bin/env python
"""
单卡 V3 Ulysses 头并行 — 实际推理路径中的逐头注意力计时
==========================================================

走真实 V3 ulysses_standard 推理路径:
  ⓪ Scatter:  [B,H,S,D] → [B,H,S,D]       (P=1, no-op)
  ① K-Means:  batch_kmeans_Euclid(Q), batch_kmeans_Euclid(K)  ← 真实聚类
  ② A2A:      [B,H,S,D] → [B,H,S,D]        (P=1, no-op)
  ③ Permute:  permute_tensor_by_labels_triton(Q), same for K,V  ← 真实 Triton kernel
  ④ █ Attention: 逐头 _flash_attn_step(q_h, k_h, v_h) █      ← 测量重点
  ⑤ Inv-perm: apply_inverse_permutation_triton                ← 真实 Triton kernel
  ⑥ Rev A2A:  [B,H,S,D] → [B,H,S,D]        (P=1, no-op)

每一步都是真实计算，不 mock。只在步骤④插入逐头计时。

用法:
    python scripts/bench_per_head_attn.py [options]

选项:
    -S, --seqlen    序列总长度 (默认 65536)
    -H, --heads     注意力头数 (默认 32)
    -D, --headdim   每头维度 (默认 128)
    -n, --steps     迭代步数 (默认 5)
    -w, --warmup    预热步数 (默认 2)
    --dtype         数据类型: bfloat16 | float16 (默认 bfloat16)
    --csv           输出 CSV 路径
"""

import sys
import os
import time
import math
import argparse

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# ═══════════════════════════════════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════════════════════════════════

def separator(title: str = "", width: int = 80):
    if title:
        pad = max((width - len(title) - 2) // 2, 0)
        print(f"\n{'═' * pad} {title} {'═' * max(width - pad - len(title) - 2, 0)}")
    else:
        print("─" * width)


def fmt_ms(ms: float) -> str:
    if ms < 0.01:   return f"{ms*1000:.2f} μs"
    if ms < 1:      return f"{ms*1000:6.2f} μs"
    if ms < 1000:   return f"{ms:8.3f} ms"
    return f"{ms/1000:8.3f}  s"


def fmt_bytes(n: float) -> str:
    if n < 1024:       return f"{n:.0f} B"
    if n < 1024**2:    return f"{n/1024:.1f} KB"
    if n < 1024**3:    return f"{n/1024**2:.1f} MB"
    return f"{n/1024**3:.2f} GB"


def sync_if_cuda(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


# ═══════════════════════════════════════════════════════════════════════════
# 核心: V3 真实推理路径 + 逐头计时
# ═══════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def run_v3_ulysses_inference_with_per_head_timing(
    q: torch.Tensor,       # [B, H, S, D]  全序列，全部头
    k: torch.Tensor,
    v: torch.Tensor,
    num_qc: int = 50,
    num_kc: int = 200,
    kmeans_iters: int = 3,
    scale: float = None,
) -> dict:
    """
    走完整 V3 ulysses_standard 推理路径（P=1），在注意力步骤插入逐头计时。

    真实计算:
      ① K-Means 聚类 Q → qlabels, centroids
      ② K-Means 聚类 K → klabels, centroids
      ③ Triton permute: Q/K/V 按标签重排
      ④ 注意力:
         - 批量 (所有 H 个头一起)
         - 逐头 (每个 head 单独，全序列 S)
      ⑤ Triton inv-permute: 恢复原始顺序

    返回:
        kmeans_ms:        float   — K-Means 耗时 (ms)
        permute_ms:       float   — permute 耗时 (ms)
        inv_permute_ms:   float   — inv-permute 耗时 (ms)
        batched_attn_ms:  float   — 批量注意力耗时 (ms)
        per_head_ms:      [H]     — 每头注意力耗时 (ms)
        total_per_head_ms: float  — 逐头累计耗时
        compute_ms:       float   — V3 compute 窗口总耗时 (=permute+attn+inv_permute)
        total_ms:         float   — 总耗时 (kmeans+compute)
    """
    from svg.kmeans_utils import batch_kmeans_Euclid
    from svg.kernels.triton.permute import (
        permute_tensor_by_labels_triton,
        apply_inverse_permutation_triton,
    )
    from svg.models.wan.sparse_ulysses_v3 import _flash_attn_step

    B, H, S, D = q.shape
    device = q.device
    is_cuda = device.type == "cuda"

    if scale is None:
        scale = D ** -0.5

    # ═══════════════════════════════════════════════════════════════════
    # ① K-Means 聚类（真实，非 mock）
    # ═══════════════════════════════════════════════════════════════════
    sync_if_cuda(device)
    t0 = time.time()

    BH = B * H
    q_flat = q.reshape(BH, S, D)
    k_flat = k.reshape(BH, S, D)

    qlabels, qcentroids, qc_sizes, _ = batch_kmeans_Euclid(
        q_flat, n_clusters=num_qc, max_iters=kmeans_iters,
    )
    klabels, kcentroids, kc_sizes, _ = batch_kmeans_Euclid(
        k_flat, n_clusters=num_kc, max_iters=kmeans_iters,
    )

    sync_if_cuda(device)
    kmeans_ms = (time.time() - t0) * 1000.0

    # ═══════════════════════════════════════════════════════════════════
    # ②③ Permute (V3 step ④: permute → attention → inv_permute)
    #    先做 permute，再分批量/逐头跑注意力
    # ═══════════════════════════════════════════════════════════════════
    sync_if_cuda(device)
    t1 = time.time()

    qlabels_flat = qlabels.reshape(B * H, S)
    klabels_flat = klabels.reshape(B * H, S)

    q_perm, q_sorted = permute_tensor_by_labels_triton(q, qlabels_flat, dim=2)
    k_perm, k_sorted = permute_tensor_by_labels_triton(k, klabels_flat, dim=2)
    v_perm, _        = permute_tensor_by_labels_triton(v, klabels_flat, dim=2,
                                                       sorted_indices=k_sorted)

    sync_if_cuda(device)
    permute_ms = (time.time() - t1) * 1000.0

    # ═══════════════════════════════════════════════════════════════════
    # ④ 注意力（在 permuted tensors 上）
    #    a) 批量 — 所有 H 个头一起
    #    b) 逐头 — 每个 head 单独，全序列 S
    # ═══════════════════════════════════════════════════════════════════

    # ── 4a: 批量注意力 ──
    sync_if_cuda(device)
    t2 = time.time()
    attn_batched, _ = _flash_attn_step(q_perm, k_perm, v_perm, scale)
    sync_if_cuda(device)
    batched_attn_ms = (time.time() - t2) * 1000.0

    # ── 4b: 逐头注意力（核心指标）──
    per_head_ms = []
    total_per_head = 0.0

    for h in range(H):
        q_h = q_perm[:, h:h+1, :, :].contiguous()   # [B, 1, S, D]
        k_h = k_perm[:, h:h+1, :, :].contiguous()
        v_h = v_perm[:, h:h+1, :, :].contiguous()

        sync_if_cuda(device)
        t_h = time.time()
        _flash_attn_step(q_h, k_h, v_h, scale)
        sync_if_cuda(device)
        elapsed = (time.time() - t_h) * 1000.0
        per_head_ms.append(elapsed)
        total_per_head += elapsed

    # ═══════════════════════════════════════════════════════════════════
    # ⑤ Inv-permute
    # ═══════════════════════════════════════════════════════════════════
    sync_if_cuda(device)
    t3 = time.time()

    attn_out = apply_inverse_permutation_triton(attn_batched, q_sorted, dim=2)

    sync_if_cuda(device)
    inv_permute_ms = (time.time() - t3) * 1000.0

    compute_ms = permute_ms + batched_attn_ms + inv_permute_ms
    total_ms = kmeans_ms + compute_ms

    return {
        'kmeans_ms':         kmeans_ms,
        'permute_ms':        permute_ms,
        'batched_attn_ms':   batched_attn_ms,
        'per_head_ms':       per_head_ms,
        'total_per_head_ms': total_per_head,
        'inv_permute_ms':    inv_permute_ms,
        'compute_ms':        compute_ms,
        'total_ms':          total_ms,
        'num_qc':            num_qc,
        'num_kc':            num_kc,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 主 benchmark
# ═══════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="单卡 V3 Ulysses 头并行 — 实际推理路径逐头注意力计时",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s                              # 默认 S=65536
  %(prog)s -S 131072 -n 3               # 极致长序列
  %(prog)s -S 32768 --csv result.csv    # 输出 CSV
  %(prog)s -S 8192 -n 10 -w 3           # 快速验证
        """,
    )
    p.add_argument('-S', '--seqlen', type=int, default=65536,
                   help='序列总长度 (默认 65536)')
    p.add_argument('-H', '--heads', type=int, default=32,
                   help='注意力头数 (默认 32)')
    p.add_argument('-D', '--headdim', type=int, default=128,
                   help='每头维度 (默认 128)')
    p.add_argument('-n', '--steps', type=int, default=5,
                   help='迭代步数 (默认 5)')
    p.add_argument('-w', '--warmup', type=int, default=2,
                   help='预热步数 (默认 2)')
    p.add_argument('--dtype', default='bfloat16',
                   choices=['bfloat16', 'float16'],
                   help='数据类型 (默认 bfloat16)')
    p.add_argument('--num-qc', type=int, default=50,
                   help='Q 聚类数 (默认 50)')
    p.add_argument('--num-kc', type=int, default=200,
                   help='K 聚类数 (默认 200)')
    p.add_argument('--kmeans-iters', type=int, default=3,
                   help='K-Means 迭代数 (默认 3)')
    p.add_argument('--csv', default='',
                   help='输出 CSV 文件路径')
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()

    S      = args.seqlen
    H      = args.heads
    D      = args.headdim
    N      = args.steps
    W      = args.warmup
    DTYPE  = torch.bfloat16 if args.dtype == 'bfloat16' else torch.float16
    ELEM   = 2 if DTYPE == torch.bfloat16 else 1
    NUM_QC = args.num_qc
    NUM_KC = args.num_kc
    KM_ITERS = args.kmeans_iters

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"

    torch.manual_seed(args.seed)
    if is_cuda:
        torch.cuda.manual_seed(args.seed)

    # ═══════════════════════════════════════════════════════════════════
    # 环境信息
    # ═══════════════════════════════════════════════════════════════════
    gpu = torch.cuda.get_device_name(0) if is_cuda else "CPU"
    free, total = (torch.cuda.mem_get_info() if is_cuda else (0, 0))

    print("=" * 80)
    print("  V3 Ulysses 头并行 — 实际推理路径 逐头注意力计时")
    print("=" * 80)
    print(f"  设备:       {device}  ({gpu})")
    if is_cuda:
        print(f"  显存:       {fmt_bytes(free)} 可用 / {fmt_bytes(total)} 总量")
    print(f"  序列长度:   S={S:,}")
    print(f"  头数×维度:  H={H} × D={D}")
    print(f"  数据类型:   {args.dtype}")
    print(f"  K-Means:    QC={NUM_QC}, KC={NUM_KC}, iters={KM_ITERS}")
    print(f"  迭代步数:   {N} (+ {W} 预热)")
    print()
    print(f"  推理路径 (P=1):")
    print(f"    ① K-Means(Q) → K-Means(K)           ← batch_kmeans_Euclid")
    print(f"    ② A2A seq→head                        ← P=1 no-op")
    print(f"    ③ Triton permute(Q,K,V)               ← permute_tensor_by_labels_triton")
    print(f"    ④ █ Attention(H heads × 全序列 S) █  ← _flash_attn_step (逐头计时)")
    print(f"    ⑤ Triton inv-permute                  ← apply_inverse_permutation_triton")
    print(f"    ⑥ Rev A2A head→seq                    ← P=1 no-op")

    # ── 显存安全检查 ──
    qkv_bytes = 3 * H * S * D * ELEM
    if is_cuda and free > 0:
        # QKV + permuted QKV (in-place possible) + K-Means workspaces
        est_total = qkv_bytes * 3
        if est_total > free * 0.75:
            safe_S = int((free * 0.75) / (3 * H * D * ELEM * 3))
            safe_S = (safe_S // 1024) * 1024
            if safe_S < 1024:
                print("\n  ❌ 显存不足。")
                return
            print(f"\n  ⚠ S={S:,} 可能 OOM，已自动调整为 S={safe_S:,}")
            S = safe_S

    # ═══════════════════════════════════════════════════════════════════
    # 分配 QKV
    # ═══════════════════════════════════════════════════════════════════
    qkv_bytes = 3 * H * S * D * ELEM
    print(f"\n  分配 Q/K/V: [1, {H}, {S:,}, {D}]  ({fmt_bytes(qkv_bytes)}) ...")
    try:
        q = torch.randn(1, H, S, D, device=device, dtype=DTYPE)
        k = torch.randn(1, H, S, D, device=device, dtype=DTYPE)
        v = torch.randn(1, H, S, D, device=device, dtype=DTYPE)
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        if "out of memory" in str(e).lower():
            print(f"  ❌ OOM: 请减小 -S 参数后重试")
            return
        raise
    print(f"  分配完成。")

    scale = D ** -0.5

    # ═══════════════════════════════════════════════════════════════════
    # 阶段 1: 预热（走完整推理路径）
    # ═══════════════════════════════════════════════════════════════════
    separator("阶段 1: 预热（完整 V3 推理路径）")

    for step in range(W):
        r = run_v3_ulysses_inference_with_per_head_timing(
            q, k, v, NUM_QC, NUM_KC, KM_ITERS, scale,
        )
        print(f"  预热 {step+1}/{W}: "
              f"kmeans={fmt_ms(r['kmeans_ms'])}  "
              f"permute={fmt_ms(r['permute_ms'])}  "
              f"batched_attn={fmt_ms(r['batched_attn_ms'])}  "
              f"inv_perm={fmt_ms(r['inv_permute_ms'])}  "
              f"→ compute={fmt_ms(r['compute_ms'])}  "
              f"total={fmt_ms(r['total_ms'])}")

    # ═══════════════════════════════════════════════════════════════════
    # 阶段 2: 正式迭代 — 逐头注意力计时 ★核心★
    # ═══════════════════════════════════════════════════════════════════
    separator(f"阶段 2: V3 推理路径 + 逐头注意力计时  S={S:,} H={H} D={D}")

    all_per_head     = []   # [step][head] → ms
    all_batched      = []   # [step] → ms
    all_kmeans       = []   # [step] → ms
    all_permute      = []   # [step] → ms
    all_inv_permute  = []   # [step] → ms
    all_compute      = []   # [step] → ms
    all_total        = []   # [step] → ms

    for step in range(N):
        r = run_v3_ulysses_inference_with_per_head_timing(
            q, k, v, NUM_QC, NUM_KC, KM_ITERS, scale,
        )

        per_head   = r['per_head_ms']
        batched    = r['batched_attn_ms']
        kmeans     = r['kmeans_ms']
        permute    = r['permute_ms']
        inv_perm   = r['inv_permute_ms']
        compute    = r['compute_ms']
        total      = r['total_ms']

        all_per_head.append(per_head)
        all_batched.append(batched)
        all_kmeans.append(kmeans)
        all_permute.append(permute)
        all_inv_permute.append(inv_perm)
        all_compute.append(compute)
        all_total.append(total)

        arr = torch.tensor(per_head)
        slow = arr.argmax().item()
        fast = arr.argmin().item()

        print(f"\n  ═══ 迭代 {step+1}/{N} ═══")
        print(f"  ── V3 推理路径各阶段耗时 ──")
        print(f"    ① K-Means:           {fmt_ms(kmeans)}")
        print(f"    ② A2A seq→head:      (P=1, no-op)")
        print(f"    ③ Permute (Triton):   {fmt_ms(permute)}")
        print(f"    ④ Attention (批量):   {fmt_ms(batched)}   ← 所有 H={H} 头一起")
        print(f"    ⑤ Inv-perm (Triton):  {fmt_ms(inv_perm)}")
        print(f"    ⑥ Rev A2A:           (P=1, no-op)")
        print(f"    ─────────────────────")
        print(f"    V3 compute 窗口 (③+④+⑤): {fmt_ms(compute)}")
        print(f"    总耗时 (①+compute):       {fmt_ms(total)}")
        print(f"  ── 逐头注意力统计 ──")
        print(f"    均值:                 {fmt_ms(arr.mean().item())}")
        print(f"    中位数:               {fmt_ms(arr.median().item())}")
        print(f"    标准差:               {arr.std().item():.3f} ms")
        print(f"    最快 H{fast:02d}:             {fmt_ms(arr.min().item())}")
        print(f"    最慢 H{slow:02d}:             {fmt_ms(arr.max().item())}")
        print(f"    快慢比:               {arr.max().item()/max(arr.min().item(),1e-8):.2f}x")
        print(f"    批量加速比 (Σ单头/batch): {r['total_per_head_ms']/max(batched,1e-8):.2f}x")

    # ═══════════════════════════════════════════════════════════════════
    # 阶段 3: 每头跨迭代汇总 ★重点★
    # ═══════════════════════════════════════════════════════════════════
    separator("阶段 3: 每头跨迭代汇总（重点）")

    import numpy as np
    ph_matrix = np.array(all_per_head)  # [N, H]

    head_mean   = ph_matrix.mean(axis=0)
    head_median = np.median(ph_matrix, axis=0)
    head_min    = ph_matrix.min(axis=0)
    head_max    = ph_matrix.max(axis=0)
    head_std    = ph_matrix.std(axis=0)
    head_cv     = head_std / np.maximum(head_mean, 1e-8) * 100

    slowest = int(head_mean.argmax())
    fastest = int(head_mean.argmin())

    print(f"\n  {'Head':>5s} │ {'Mean':>10s} {'Median':>9s} {'Min':>9s} "
          f"{'Max':>9s} {'Std':>7s} {'CV':>6s} │ {'分布图 (mean 归一化)':>32s}")
    print("  " + "─" * 98)

    bar_max = head_mean.max()
    for h in range(H):
        bar_len = int(head_mean[h] / max(bar_max, 1e-8) * 32)
        bar = '█' * bar_len
        tag = ""
        if h == slowest: tag = " ◀ 最慢"
        elif h == fastest: tag = " ◀ 最快"
        print(f"  H{h:03d} │ {fmt_ms(head_mean[h]):>10s} {fmt_ms(head_median[h]):>9s} "
              f"{fmt_ms(head_min[h]):>9s} {fmt_ms(head_max[h]):>9s} "
              f"{head_std[h]:6.3f} {head_cv[h]:5.1f}% │ {bar}{tag}")

    # ── 全局统计 ──
    all_vals = ph_matrix.flatten()
    p5, p95 = np.percentile(all_vals, 5), np.percentile(all_vals, 95)
    p1, p99 = np.percentile(all_vals, 1), np.percentile(all_vals, 99)
    print(f"\n  ═══ 全部 {len(all_vals)} 个数据点 (N={N} × H={H}) ═══")
    print(f"    均值 ± 标准差:  {fmt_ms(all_vals.mean())} ± {all_vals.std():.3f} ms")
    print(f"    中位数:          {fmt_ms(np.median(all_vals))}")
    print(f"    P5 / P95:        {fmt_ms(p5)} / {fmt_ms(p95)}")
    print(f"    P1 / P99:        {fmt_ms(p1)} / {fmt_ms(p99)}")
    print(f"    最小 / 最大:     {fmt_ms(all_vals.min())} / {fmt_ms(all_vals.max())}")
    print(f"    头间差异 (max/mean min): {head_mean.max()/max(head_mean.min(),1e-8):.2f}x")

    # ── Top-5 最慢/最快 head ──
    order = np.argsort(head_mean)[::-1]
    print(f"\n  Top-5 最慢 heads (均值):")
    for i, h in enumerate(order[:5]):
        print(f"    {i+1}. H{h:03d}: {fmt_ms(head_mean[h])}  σ={head_std[h]:.3f}ms  cv={head_cv[h]:.1f}%")
    print(f"  Top-5 最快 heads (均值):")
    for i, h in enumerate(order[-5:][::-1]):
        print(f"    {i+1}. H{h:03d}: {fmt_ms(head_mean[h])}  σ={head_std[h]:.3f}ms  cv={head_cv[h]:.1f}%")

    # ═══════════════════════════════════════════════════════════════════
    # 阶段 4: 各阶段耗时汇总
    # ═══════════════════════════════════════════════════════════════════
    separator("阶段 4: V3 推理路径各阶段耗时汇总")

    def stats(arr, name):
        a = np.array(arr)
        print(f"    {name:<22s}  mean={fmt_ms(a.mean())}  "
              f"median={fmt_ms(np.median(a))}  "
              f"min={fmt_ms(a.min())}  max={fmt_ms(a.max())}  "
              f"占比={a.mean()/np.array(all_total).mean()*100:.1f}%")

    stats(all_kmeans,      "① K-Means")
    stats(all_permute,     "③ Permute (Triton)")
    stats(all_batched,     f"④ Attention ({H} heads)")
    stats(all_inv_permute, "⑤ Inv-perm (Triton)")
    stats(all_compute,     "▌ V3 compute 窗口")
    stats(all_total,       "▌ 总耗时")

    # ═══════════════════════════════════════════════════════════════════
    # 阶段 5: 不同序列长度扩展曲线
    # ═══════════════════════════════════════════════════════════════════
    separator("阶段 5: Head 计算时间 vs 序列长度")

    seq_lengths = []
    s = 1024
    while s <= S:
        seq_lengths.append(s)
        s *= 2
    if S not in seq_lengths:
        seq_lengths.append(S)

    # 显存过滤
    if is_cuda and free > 0:
        max_safe = int(free * 0.3 / (4 * D * ELEM))
        seq_lengths = [s for s in seq_lengths if s <= max(min(S, max_safe), 1024)]

    header = (f"\n  {'SeqLen':>8s} │ {'①KMeans':>10s} {'③Perm':>8s} "
              f"{'④BatchAttn':>11s} {'④HeadMean':>10s} {'④Slowest':>10s} "
              f"{'⑤InvP':>7s} │ {'Compute':>9s}")
    print(header)
    print("  " + "─" * len(header))

    scaling_rows = []
    for sl in seq_lengths:
        if sl > S: continue
        q_s = q[:, :, :sl, :].contiguous()
        k_s = k[:, :, :sl, :].contiguous()
        v_s = v[:, :, :sl, :].contiguous()

        try:
            r = run_v3_ulysses_inference_with_per_head_timing(
                q_s, k_s, v_s, NUM_QC, NUM_KC, KM_ITERS, scale,
            )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" in str(e).lower():
                print(f"  {sl:>8,} │ {'OOM':>10s}")
                torch.cuda.empty_cache()
                break
            raise

        arr = torch.tensor(r['per_head_ms'])
        scaling_rows.append((sl, r))
        print(f"  {sl:>8,} │ {fmt_ms(r['kmeans_ms']):>10s} {fmt_ms(r['permute_ms']):>8s} "
              f"{fmt_ms(r['batched_attn_ms']):>11s} {fmt_ms(arr.mean().item()):>10s} "
              f"{fmt_ms(arr.max().item()):>10s} {fmt_ms(r['inv_permute_ms']):>7s} │ "
              f"{fmt_ms(r['compute_ms']):>9s}")

    # ═══════════════════════════════════════════════════════════════════
    # 阶段 6: 带宽 & 批处理效率
    # ═══════════════════════════════════════════════════════════════════
    separator("阶段 6: 显存带宽 & 批处理效率")

    avg_head   = np.array(all_per_head).mean()
    avg_batch  = np.mean(all_batched)
    avg_compute = np.mean(all_compute)

    flops_per_head = 4 * S * S * D
    io_per_head    = 4 * S * D * ELEM

    if is_cuda:
        bw_map = {"H100":3350,"H800":3350,"A100":2039,"A800":2039,
                  "A6000":768,"4090":1008,"3090":936,"4080":717,"4070":504,
                  "A10":600,"V100":900}
        bw_theo = 900
        for k, v in bw_map.items():
            if k in gpu: bw_theo = v; break

        bw_head  = io_per_head / (avg_head/1000) / 1e9
        bw_batch = (io_per_head*H) / (avg_batch/1000) / 1e9

        print(f"  GPU: {gpu}  理论带宽 ≈{bw_theo} GB/s")
        print(f"\n  ── 单头 (H=1, S={S:,}) ──")
        print(f"    FLOPS:     ~{flops_per_head/1e12:.2f} TFLOPs")
        print(f"    IO:        {fmt_bytes(io_per_head)}")
        print(f"    耗时:      {fmt_ms(avg_head)}")
        print(f"    带宽:      {bw_head:.1f} GB/s ({bw_head/bw_theo*100:.1f}% 理论)")
        print(f"\n  ── 批量 (H={H}, S={S:,}) ──")
        print(f"    FLOPS:     ~{flops_per_head*H/1e12:.2f} TFLOPs")
        print(f"    IO:        {fmt_bytes(io_per_head*H)}")
        print(f"    耗时:      {fmt_ms(avg_batch)}")
        print(f"    带宽:      {bw_batch:.1f} GB/s ({bw_batch/bw_theo*100:.1f}% 理论)")

        ideal  = avg_head * H
        eff    = (ideal / avg_batch) * 100
        print(f"\n  ── 批处理效率 ──")
        print(f"    理想耗时 (H×单头): {fmt_ms(ideal)}")
        print(f"    实际耗时:          {fmt_ms(avg_batch)}")
        print(f"    效率:              {eff:.1f}%")
        print(f"    有效并行头数:      {ideal/avg_batch:.1f} / {H}")

        # V3 compute 效率
        overhead = avg_compute - avg_batch
        print(f"\n  ── V3 compute 窗口开销 ──")
        print(f"    compute 窗口均值:        {fmt_ms(avg_compute)}")
        print(f"    纯注意力:                {fmt_ms(avg_batch)}")
        print(f"    permute+inv_perm 开销:   {fmt_ms(overhead)} ({overhead/avg_compute*100:.1f}%)")

    # ═══════════════════════════════════════════════════════════════════
    # CSV
    # ═══════════════════════════════════════════════════════════════════
    if args.csv:
        import csv
        with open(args.csv, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['# V3 Ulysses per-head benchmark (real inference path)'])
            for k, v in vars(args).items():
                w.writerow([f'# {k}', v])
            w.writerow([])

            w.writerow(['# Per-head per-iteration (ms)'])
            w.writerow(['iteration'] + [f'H{h:03d}' for h in range(H)])
            for i, ph in enumerate(all_per_head):
                w.writerow([i] + ph)
            w.writerow([])

            w.writerow(['# Stage timings per-iteration'])
            w.writerow(['iteration','kmeans_ms','permute_ms','batched_attn_ms',
                        'inv_permute_ms','compute_ms','total_ms'])
            for i in range(N):
                w.writerow([i, all_kmeans[i], all_permute[i], all_batched[i],
                            all_inv_permute[i], all_compute[i], all_total[i]])
            w.writerow([])

            if scaling_rows:
                w.writerow(['# Scaling curve'])
                w.writerow(['seqlen','kmeans_ms','permute_ms','batched_attn_ms',
                            'head_mean_ms','head_max_ms','inv_permute_ms','compute_ms'])
                for sl, r in scaling_rows:
                    arr = torch.tensor(r['per_head_ms'])
                    w.writerow([sl, r['kmeans_ms'], r['permute_ms'],
                                r['batched_attn_ms'], arr.mean().item(),
                                arr.max().item(), r['inv_permute_ms'],
                                r['compute_ms']])
        print(f"\n  CSV 已保存: {args.csv}")

    # ═══════════════════════════════════════════════════════════════════
    separator("完成")
    print(f"  V3 Ulysses 头并行 推理路径计时  S={S:,} H={H} D={D}  N={N}")
    print(f"  批量注意力 ({H} heads):  平均 {fmt_ms(avg_batch)}")
    print(f"  单头注意力 (全序列S):    平均 {fmt_ms(avg_head)}")
    print(f"  最慢头均值:              {fmt_ms(head_mean.max())}  (H{slowest:02d})")
    print(f"  最快头均值:              {fmt_ms(head_mean.min())}  (H{fastest:02d})")
    print(f"  头间差异:                {head_mean.max()/max(head_mean.min(),1e-8):.2f}x")
    print(f"  批量加速比:              {avg_head*H/avg_batch:.2f}x")
    print(f"  V3 compute 窗口均值:     {fmt_ms(avg_compute)}")
    print()


if __name__ == "__main__":
    main()
