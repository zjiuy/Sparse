#!/usr/bin/env python3
"""
Profile Per-Head Imbalance — Single-GPU Diagnostic
===================================================

Measures how imbalanced individual attention heads are in terms of
sparsity, active blocks, and tile-adjusted compute burden.

Runs the model on a single GPU (no torchrun needed) and hooks into
the K-Means + dynamic map step to collect per-head statistics.

Outputs:
  - Per-head distribution of sparsity / active blocks / tile burden
  - Head-to-head imbalance ratio (max/min, std/mean)
  - Which heads are "heavy" (outliers)
  - Recommendation for V2 load balancing

Usage:
  # Quick profile (5 steps, 480p):
  CUDA_VISIBLE_DEVICES=0 python scripts/profile_head_imbalance.py \
      --model_id "/path/to/Wan2.1-T2V-1.3B-Diffusers"

  # With custom settings:
  CUDA_VISIBLE_DEVICES=0 python scripts/profile_head_imbalance.py \
      --model_id "/path/to/model" \
      --height 480 --width 832 --num_frames 33 \
      --num_inference_steps 10 \
      --output_file "head_profile.json"
"""

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

# ============================================================================
# Hooks to capture per-head burden from attention modules
# ============================================================================

# Global accumulator: {'_all': {'density': [...], 'active_blocks': [...], 'tile_burden': [...]}}
# Each list stores per-head values from every identify call (interleaved H_local at a time)
_head_stats: Dict[str, Dict[str, List[float]]] = defaultdict(
    lambda: defaultdict(list)
)


def _capture_per_head_burden(dynamic_map, qc_sizes, kc_sizes):
    """Compute per-head burden from one identify_dynamic_map call."""
    B, H_local, qc, kc = dynamic_map.shape

    dm = dynamic_map.float()
    qsz = qc_sizes.float()
    ksz = kc_sizes.float()

    # ---- 1. Density (token-weighted) ----
    clustered = qsz[:, :, :, None] * ksz[:, :, None, :]
    masked = clustered * dm
    density = (masked.sum(dim=(2, 3)) / clustered.sum(dim=(2, 3)).clamp(min=1)).mean(dim=0)

    # ---- 2. Active blocks (count) ----
    active_blocks = dm.sum(dim=(2, 3)).mean(dim=0)

    # ---- 3. Tile-adjusted burden ----
    Br, Bc = 64, 128
    q_tiles = (qsz + Br - 1) // Br
    k_tiles = (ksz + Bc - 1) // Bc
    tile_cost = q_tiles[:, :, :, None] * k_tiles[:, :, None, :]
    tile_burden = (tile_cost * dm).sum(dim=(2, 3)).mean(dim=0)

    for h in range(H_local):
        _head_stats['_all']['density'].append(density[h].item())
        _head_stats['_all']['active_blocks'].append(active_blocks[h].item())
        _head_stats['_all']['tile_burden'].append(tile_burden[h].item())


def install_hooks(pipe):
    """Patch attention processors to capture per-head K-Means statistics."""
    from svg.models.wan.attention import kmeans_attention_forward

    original_forward = kmeans_attention_forward

    def hooked_forward(attn, *args, **kwargs):
        """Wrap the kmeans attention to capture dynamic_map for burden calc."""
        result = original_forward(attn, *args, **kwargs)
        # The attn object should have stored the last K-Means results
        # We need to access the dynamic_map.  Check available attributes.
        return result

    # Actually, we need a deeper hook. Let's patch the kmeans_step or the
    # identify_map step inside the attention processor.
    return original_forward


# ============================================================================
# Alternative: Direct hook into K-Means + dynamic_map via monkey-patch
# ============================================================================

def _patch_kmeans_for_profiling():
    """Monkey-patch the kmeans_step to collect per-head burden data."""
    try:
        from svg.models.wan import attention as attn_module
        from svg.kmeans_utils import identify_dynamic_map_simple, identify_dynamic_map_estimated
    except ImportError as e:
        print(f"ERROR: Cannot import SVG modules: {e}")
        sys.exit(1)

    # We need to hook into where dynamic_map is created.
    # The cleanest approach: patch the attention processor's __call__ method
    # that invokes kmeans_step, identify_map, etc.

    # Find the processor class
    for name in dir(attn_module):
        obj = getattr(attn_module, name)
        if hasattr(obj, 'kmeans_step') and hasattr(obj, '__call__'):
            OriginalProcessor = obj
            original_call = OriginalProcessor.__call__

            def profiled_call(self, attn, hidden_states, *args, **kwargs):
                """Profiled forward that captures per-head burden."""
                # We can't easily intercept the internals from outside.
                # Better approach: hook the identify_map / dynamic_map building.
                pass

    # Simpler: just import the function used to compute dynamic_map
    # and wrap it to capture per-head stats.

    return False  # placehold


# ============================================================================
# Main profiling: run model + collect stats
# ============================================================================

def run_profile(args):
    """Load model, run inference, collect per-head burden statistics."""
    import torch

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # --- Load pipeline ---
    from diffusers import AutoencoderKLWan, WanPipeline

    print(f"Loading model from {args.model_id} ...")
    vae = AutoencoderKLWan.from_pretrained(
        args.model_id, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(
        args.model_id, vae=vae, torch_dtype=torch.bfloat16)
    pipe = pipe.to(device)

    # --- Determine model params ---
    config = pipe.transformer.config
    num_heads = getattr(config, 'num_attention_heads',
                        getattr(config, 'num_heads', None))
    head_dim = getattr(config, 'attention_head_dim',
                       getattr(config, 'dim', 1536) // num_heads if num_heads else 128)
    num_layers = getattr(config, 'num_layers',
                         getattr(config, 'depth', 30))

    print(f"Model: {num_heads} heads, head_dim={head_dim}, "
          f"{num_layers} layers")

    # --- Configure attention ---
    # Patch identify_dynamic_map at ALL reference points BEFORE
    # replace_wan_attention creates adapters that capture function references.

    from svg.models.wan.inference import replace_wan_attention
    import svg.kmeans_utils as ku
    import svg.models.wan.attention as attn_mod

    _original_identify = ku.identify_dynamic_map
    _original_identify_ear = ku.identify_dynamic_map_estimated

    # Capture buffer: [(dynamic_map_cpu, qc_sizes_cpu, kc_sizes_cpu)]
    _captured = []

    def _patched_identify(qc, kc, qc_sz, kc_sz, p, min_kc_ratio=0):
        result = _original_identify(qc, kc, qc_sz, kc_sz, p, min_kc_ratio)
        _captured.append((result.detach().cpu().clone(),
                          qc_sz.detach().cpu().clone(),
                          kc_sz.detach().cpu().clone()))
        return result

    def _patched_identify_ear(q_perm, k_perm, v_perm, qc_sz, kc_sz,
                               qcentroids, kcentroids, vcentroids,
                               top_p=0.9, gamma=1, min_kc_ratio=0.05):
        result = _original_identify_ear(q_perm, k_perm, v_perm, qc_sz, kc_sz,
                                         qcentroids, kcentroids, vcentroids,
                                         top_p, gamma, min_kc_ratio)
        if hasattr(qc_sz, 'detach') and hasattr(kc_sz, 'detach'):
            _captured.append((result.detach().cpu().clone(),
                              qc_sz.detach().cpu().clone(),
                              kc_sz.detach().cpu().clone()))
        return result

    # Patch BOTH kmeans_utils and attention module (handles import-order closure)
    ku.identify_dynamic_map = _patched_identify
    ku.identify_dynamic_map_estimated = _patched_identify_ear
    attn_mod.identify_dynamic_map = _patched_identify
    attn_mod.identify_dynamic_map_estimated = _patched_identify_ear

    print(f"Configuring attention with {args.pattern} pattern...")
    replace_wan_attention(
        pipe,
        args.height, args.width, args.num_frames,
        first_layers_fp=0.03,
        first_times_fp=0.2,
        pattern=args.pattern,
        num_q_centroids=args.num_qc,
        num_k_centroids=args.num_kc,
        top_p_kmeans=args.top_p,
        min_kc_ratio=args.min_kc_ratio,
    )

    _original_forwards = {}

    # Warmup
    for i in range(args.warmup_steps):
        _captured.clear()
        _ = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
            num_inference_steps=1,
            generator=torch.Generator(device=device).manual_seed(args.seed + i),
        )
        torch.cuda.synchronize()
        # Collect head stats from captured identify calls
        for dmap, qc_sz, kc_sz in _captured:
            if dmap is None or qc_sz is None or kc_sz is None:
                continue
            _capture_per_head_burden(dmap, qc_sz, kc_sz)

    # --- Benchmark steps ---
    print(f"Running benchmark ({args.bench_steps} steps)...")
    _head_stats.clear()
    _captured.clear()

    for i in range(args.bench_steps):
        print(f"  Step {i+1}/{args.bench_steps} ...", end=' ', flush=True)
        _captured.clear()
        t0 = time.time()
        _ = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
            num_inference_steps=1,
            generator=torch.Generator(device=device).manual_seed(args.seed + i),
        )
        torch.cuda.synchronize()
        elapsed = time.time() - t0

        n_captured = 0
        for dmap, qc_sz, kc_sz in _captured:
            if dmap is None or qc_sz is None or kc_sz is None:
                continue
            _capture_per_head_burden(dmap, qc_sz, kc_sz)
            n_captured += 1

        print(f"{elapsed:.1f}s, {n_captured} layers captured")

    # --- Aggregate results ---
    print(f"\n{'='*70}")
    print(f"  PER-HEAD IMBALANCE PROFILE")
    print(f"  Model: {num_heads} heads, {num_layers} layers")
    print(f"  K-Means: qc={args.num_qc}, kc={args.num_kc}, top_p={args.top_p}")
    print(f"  Samples: {args.bench_steps} steps")
    print(f"{'='*70}")

    _print_head_profile(num_heads, args)

    # Restore originals
    ku.identify_dynamic_map = _original_identify
    ku.identify_dynamic_map_estimated = _original_identify_ear
    attn_mod.identify_dynamic_map = _original_identify
    attn_mod.identify_dynamic_map_estimated = _original_identify_ear


# ============================================================================
# Reporting
# ============================================================================

def _print_head_profile(num_heads, args):
    """Aggregate and print per-head burden statistics."""

    all_metrics = _head_stats.get('_all', {})
    if not all_metrics:
        print("  (no data collected — identify map was never called)")
        return

    for metric, label in [
        ('density', 'Token-Weighted Density'),
        ('active_blocks', 'Active QxK Blocks'),
        ('tile_burden', 'Tile-Adjusted Burden'),
    ]:
        values = all_metrics.get(metric, [])
        if not values:
            continue

        print(f"\n  {'─'*60}")
        print(f"  [{label}]  ({len(values)} total samples, {len(values)//num_heads} calls)")
        print(f"  {'─'*60}")

        # Group by head: values are [h0, h1, ..., h{H-1}, h0, h1, ...]
        head_samples = {h: [] for h in range(num_heads)}
        for i, v in enumerate(values):
            h = i % num_heads
            head_samples[h].append(v)

        # Per-head statistics
        print(f"  {'Head':>5} | {'Mean':>10} {'Std':>8} {'Min':>8} {'Max':>8} "
              f"| {'CV%':>6} | {'':^{40}}")
        print(f"  {'─'*5}─┼─{'─'*10}─{'─'*8}─{'─'*8}─{'─'*8}─┼─{'─'*6}─┼─{'─'*40}")

        head_means = []
        all_vals_flat = []
        for h in range(num_heads):
            vals = head_samples[h]
            if not vals:
                head_means.append(0)
                continue
            mean_v = np.mean(vals)
            std_v = np.std(vals)
            cv = std_v / max(mean_v, 1e-8) * 100
            head_means.append(mean_v)
            all_vals_flat.extend(vals)

            bar = '#' * int(mean_v / (max(head_means) + 1e-8) * 40)
            print(f"  {h:5d} | {mean_v:10.1f} {std_v:8.1f} {min(vals):8.1f} "
                  f"{max(vals):8.1f} | {cv:5.1f}% | {bar}")

        # Summary stats
        means_arr = np.array(head_means)
        print(f"  {'─'*5}─┴─{'─'*10}─{'─'*8}─{'─'*8}─{'─'*8}─┴─{'─'*6}─┴─{'─'*40}")
        imb = max(means_arr) / (min(means_arr) + 1e-8)
        cv_all = np.std(means_arr) / (np.mean(means_arr) + 1e-8) * 100
        print(f"  Mean across heads: {np.mean(means_arr):.1f}")
        print(f"  Std across heads:  {np.std(means_arr):.1f}")
        print(f"  CV (std/mean):     {cv_all:.1f}%")
        print(f"  Imbalance (max/min): {imb:.3f}x")
        if min(means_arr) > 0:
            print(f"  P95/P5 ratio:      "
                  f"{np.percentile(means_arr, 95) / np.percentile(means_arr, 5):.3f}x")

        # Heavy head detection
        median = np.median(means_arr)
        mad = np.median(np.abs(means_arr - median))
        heavy_thresh = median + 3 * mad * 1.4826
        heavy_heads = [h for h, m in enumerate(head_means) if m > heavy_thresh]
        if heavy_heads:
            print(f"  Heavy heads (>3-sigma): {heavy_heads}")

        print(f"  Per-head values: {[f'{m:.0f}' for m in means_arr]}")

    # ---- Final assessment ----
    print(f"\n  {'='*60}")
    print(f"  ASSESSMENT")
    print(f"  {'='*60}")

    # Compute overall imbalance across all three metrics
    max_imb = 1.0
    all_m = _head_stats.get('_all', {})
    for metric in ['tile_burden', 'active_blocks', 'density']:
        values = all_m.get(metric, [])
        if not values:
            continue
        head_means = []
        for h in range(num_heads):
            h_vals = [values[i] for i in range(len(values)) if i % num_heads == h]
            if h_vals:
                head_means.append(np.mean(h_vals))
        if head_means and min(head_means) > 0:
            imb = max(head_means) / min(head_means)
            max_imb = max(max_imb, imb)

    print(f"  Worst-case head imbalance: {max_imb:.3f}x")

    if max_imb < 1.1:
        print(f"  >>> Heads are very balanced. V2 load balancing is UNNECESSARY.")
        print(f"  >>> Use Standard Ulysses (uniform [H/P, H/P]).")
    elif max_imb < 1.3:
        print(f"  >>> Mild imbalance. V2 might help at very long sequences only.")
        print(f"  >>> At typical S < 10K, Standard Ulysses is faster.")
    elif max_imb < 2.0:
        print(f"  >>> Moderate imbalance. V2 becomes beneficial at S > ~12K.")
    else:
        print(f"  >>> Significant imbalance! V2 load balancing is RECOMMENDED.")
        print(f"  >>> Expected to improve throughput for S > 6K tokens.")

    # Save if requested
    if args.output_file:
        values_all = _head_stats.get('_all', {})
        output_data = {
            'config': {
                'num_heads': num_heads,
                'num_qc': args.num_qc,
                'num_kc': args.num_kc,
                'top_p': args.top_p,
                'bench_steps': args.bench_steps,
            },
            'per_head': {},
        }
        for metric in ['density', 'active_blocks', 'tile_burden']:
            vals = values_all.get(metric, [])
            head_data = {}
            for h in range(num_heads):
                h_vals = [vals[i] for i in range(len(vals)) if i % num_heads == h]
                head_data[str(h)] = {
                    'mean': float(np.mean(h_vals)) if h_vals else 0,
                    'std': float(np.std(h_vals)) if h_vals else 0,
                    'samples': len(h_vals),
                }
            output_data['per_head'][metric] = head_data

        with open(args.output_file, 'w') as f:
            json.dump(output_data, f, indent=2)
        print(f"\n  Saved profile to {args.output_file}")


# ============================================================================
# Fallback: Lightweight analysis without model run
# ============================================================================

def run_lightweight_analysis(args):
    """
    Quick synthetic analysis without loading the model.
    Uses random per-head sparsity simulates to estimate imbalance.
    """
    import numpy as np

    print()
    print("=" * 70)
    print("  LIGHTWEIGHT HEAD IMBALANCE ANALYSIS (synthetic)")
    print("  No model loaded. Uses statistical simulation.")
    print("=" * 70)

    num_heads = args.num_heads
    total_blocks = args.num_qc * args.num_kc
    mean_active = int(total_blocks * 0.20)  # top_p=0.9

    # Simulate many "heads" with random sparsity variation
    n_sim = 10000
    rng = np.random.RandomState(42)

    for label, spread in [("Mild (+/-5%)", 0.05), ("Moderate (+/-15%)", 0.15),
                           ("High (+/-30%)", 0.30)]:
        print(f"\n  [{label} variation]")
        imb_samples = []
        for _ in range(n_sim):
            # Per-head active blocks
            sparsity = 0.90 + rng.uniform(-spread, spread, size=num_heads)
            sparsity = np.clip(sparsity, 0.80, 0.99)
            ratios = (1.0 - sparsity) / (1.0 - 0.90)
            ratios = np.clip(ratios, 0.1, 3.0)
            active = (mean_active * ratios).astype(int)
            active = np.clip(active, int(total_blocks * args.min_kc_ratio), total_blocks)

            imb = max(active) / min(active)
            imb_samples.append(imb)

        imb_samples = np.array(imb_samples)
        print(f"    Imbalance (max/min active blocks):")
        print(f"      mean={np.mean(imb_samples):.3f}x  "
              f"median={np.median(imb_samples):.3f}x  "
              f"p95={np.percentile(imb_samples, 95):.3f}x  "
              f"max={np.max(imb_samples):.3f}x")

        # With num_heads random heads, what's the expected rank imbalance
        # after uniform [H/P, H/P] split?
        for n_gpu in [2, 4, 8]:
            if num_heads % n_gpu != 0:
                continue
            h_per = num_heads // n_gpu
            rank_imbs = []
            for _ in range(n_sim):
                activations = mean_active * np.clip(
                    (1.0 - (0.90 + rng.uniform(-spread, spread, size=num_heads))) / 0.10,
                    0.1, 3.0)
                rank_totals = [np.sum(activations[i * h_per:(i + 1) * h_per])
                               for i in range(n_gpu)]
                rank_imbs.append(max(rank_totals) / (min(rank_totals) + 1e-8))
            rank_imbs = np.array(rank_imbs)
            print(f"      Uniform [{h_per}*{n_gpu}]: rank imbalance "
                  f"mean={np.mean(rank_imbs):.3f}x "
                  f"p95={np.percentile(rank_imbs, 95):.3f}x")

    print()
    print("  NOTE: This is a statistical estimate. Run with --profile for")
    print("  actual per-head measurements from the real model.")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Profile per-head imbalance in Wan attention")
    parser.add_argument('--model_id', type=str,
                        default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                        help="Model ID or local path")
    parser.add_argument('--profile', action='store_true', default=True,
                        help="Run full model profiling (default)")
    parser.add_argument('--lightweight', action='store_true',
                        help="Run synthetic analysis only (no model load)")
    parser.add_argument('--prompt', type=str,
                        default="A cat walks on the grass, realistic")
    parser.add_argument('--negative-prompt', type=str,
                        default="Bright tones, overexposed, static, blurred details")
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--width', type=int, default=832)
    parser.add_argument('--num_frames', type=int, default=33)
    parser.add_argument('--num-inference-steps', type=int, default=50,
                        help="(ignored; we do 1-step iterations)")
    parser.add_argument('--warmup_steps', type=int, default=2)
    parser.add_argument('--bench_steps', type=int, default=5)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--num_heads', type=int, default=12,
                        help="For lightweight mode: num heads")
    parser.add_argument('--num-qc', type=int, default=200)
    parser.add_argument('--num-kc', type=int, default=800)
    parser.add_argument('--top-p', type=float, default=0.9)
    parser.add_argument('--min-kc-ratio', type=float, default=0.10)
    parser.add_argument('--pattern', type=str, default='EAR',
                        choices=['SAP', 'EAR'])
    parser.add_argument('--output_file', type=str, default=None)

    args = parser.parse_args()

    if args.lightweight or not HAS_TORCH:
        if not HAS_TORCH and not args.lightweight:
            print("Note: torch not available, falling back to lightweight mode.")
        run_lightweight_analysis(args)
    else:
        run_profile(args)


if __name__ == '__main__':
    main()
