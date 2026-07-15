#!/bin/bash
# Wan DiT inference — ring method comparison (long sequence, few steps)
#
# Usage:
#   bash scripts/run_ring_inference_bench.sh
#
# Sequence length formula for Wan 2.1:
#   video_tokens = num_frames/4 * height/8 * width/8
#   total_seq = 512 (text) + video_tokens
#   e.g. 81 frames 720x1280 → 20*90*160 = 288K + 512 ≈ 289K
#        41 frames 480x832  → 10*60*104 = 62K  + 512 ≈ 63K
#       125 frames 720x1280 → 31*90*160 = 446K + 512 ≈ 447K

set -e

# ═══════════════════════════════════════════════════════════════
# Config — adjust these
# ═══════════════════════════════════════════════════════════════
GPUS=${GPUS:-4}                     # number of GPUs
FRAMES=${FRAMES:-81}                # 81=~289K seq, 125=~447K seq
H=${H:-720} W=${W:-1280}            # spatial resolution
STEPS=${STEPS:-10}                  # few steps for quick benchmark
SEED=${SEED:-42}

# Ring methods to test
METHODS=(
    "p2p_seq"
    "p2p_overlap"
    "all_gather"
    "p2p_sparse"
    "all_gather_sparse"
)

# ═══════════════════════════════════════════════════════════════
# Run
# ═══════════════════════════════════════════════════════════════
for method in "${METHODS[@]}"; do
    echo ""
    echo "============================================================"
    echo "  RING METHOD: $method"
    echo "  GPUS=$GPUS  FRAMES=$FRAMES  ${H}x${W}  STEPS=$STEPS"
    echo "============================================================"
    echo ""

    torchrun --nproc_per_node=$GPUS wan_t2v_inference.py \
        --sparse_ulysses_v3 \
        --su_v3_mode ring \
        --su_v3_attn_mode ring_full \
        --su_v3_ring_method "$method" \
        --num_frames "$FRAMES" \
        --height "$H" --width "$W" \
        --num_inference_steps "$STEPS" \
        --seed "$SEED" \
        --pattern "SVG" \
        --logging_file "logs/inference_ring_${method}_f${FRAMES}_${H}x${W}_p${GPUS}.jsonl" \
        --output_file "output_ring_${method}_f${FRAMES}.mp4"

    echo ""
    echo "  Done: $method"
    echo ""
done

echo ""
echo "============================================================"
echo "  All methods complete."
echo "  Logs: logs/inference_ring_*_f${FRAMES}_${H}x${W}_p${GPUS}.jsonl"
echo ""
echo "  Analyze with:"
echo "    python scripts/analyze_ring_comparison.py --logs logs/inference_ring_*_f${FRAMES}_${H}x${W}_p${GPUS}.jsonl"
echo "============================================================"
