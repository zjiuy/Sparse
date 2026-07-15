#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════════
# 2-GPU Attention Kernel Balance Profiling
# ═══════════════════════════════════════════════════════════════════════════════
#
# Runs Wan DiT inference with sparse Ulysses (V1) on 2 GPUs and profiles
# per-device attention kernel timing at every iteration.
#
# Output per iteration:
#   - Rank 0 / Rank 1 attention kernel compute time (ms)
#   - Total attention time for the iteration (ms)
#   - Imbalance ratio (max/min)
#
# At the end: per-iteration summary table + overall balance assessment.
#
# Usage:
#   # Default (1.3B, 720p, 81 frames, 50 steps):
#   bash scripts/run_attn_balance_profile.sh
#
#   # Quick profile (lower resolution, fewer steps):
#   FRAMES=33 H=480 W=832 STEPS=20 \\
#   bash scripts/run_attn_balance_profile.sh
#
#   # Custom model + resolution:
#   MODEL_ID="/root/autodl-tmp/Wan2.1-T2V-1.3B-Diffusers" \\
#   FRAMES=81 H=720 W=1280 STEPS=50 \\
#   bash scripts/run_attn_balance_profile.sh
# ═══════════════════════════════════════════════════════════════════════════════

set -e

# ── Configurable via environment variables ──
GPUS=${GPUS:-2}
MODEL_ID="${MODEL_ID:-Wan-AI/Wan2.1-T2V-1.3B-Diffusers}"
LOCAL_MODEL_BASE="${LOCAL_MODEL_BASE:-/root/autodl-tmp}"
FRAMES=${FRAMES:-81}
H=${H:-720}
W=${W:-1280}
STEPS=${STEPS:-50}
SEED=${SEED:-42}
PATTERN=${PATTERN:-SAP}
ALLOC_METRIC=${ALLOC_METRIC:-active_blocks}
WARMUP_STEPS=${WARMUP_STEPS:-5}

# K-Means params
NUM_QC=${NUM_QC:-50}
NUM_KC=${NUM_KC:-200}
TOP_P=${TOP_P:-0.9}
MIN_KC_RATIO=${MIN_KC_RATIO:-0.0}
KMEANS_ITER_INIT=${KMEANS_ITER_INIT:-10}
KMEANS_ITER_STEP=${KMEANS_ITER_STEP:-2}

# Output
OUTPUT_FILE=${OUTPUT_FILE:-output_balance_profile.mp4}

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║    2-GPU Attention Kernel Balance Profiling                ║"
echo "╠══════════════════════════════════════════════════════════════╣"
echo "║  Model:     $MODEL_ID"
echo "║  GPUs:      $GPUS"
echo "║  Pattern:   $PATTERN"
echo "║  Resolution: ${H}x${W}  Frames: $FRAMES  Steps: $STEPS"
echo "║  Alloc:     $ALLOC_METRIC  Warmup: $WARMUP_STEPS steps"
echo "║  K-Means:   qc=$NUM_QC  kc=$NUM_KC  top_p=$TOP_P"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""

torchrun --nproc_per_node=$GPUS wan_t2v_inference.py \
    --sparse_ulysses \
    --pattern "$PATTERN" \
    --model_id "$MODEL_ID" \
    --local_model_base "$LOCAL_MODEL_BASE" \
    --num_frames "$FRAMES" \
    --height "$H" --width "$W" \
    --num_inference_steps "$STEPS" \
    --seed "$SEED" \
    --num_q_centroids "$NUM_QC" \
    --num_k_centroids "$NUM_KC" \
    --top_p_kmeans "$TOP_P" \
    --min_kc_ratio "$MIN_KC_RATIO" \
    --kmeans_iter_init "$KMEANS_ITER_INIT" \
    --kmeans_iter_step "$KMEANS_ITER_STEP" \
    --sparse_ulysses_warmup_steps "$WARMUP_STEPS" \
    --sparse_ulysses_alloc_metric "$ALLOC_METRIC" \
    --output_file "$OUTPUT_FILE"

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║  Profiling complete.                                       ║"
echo "║  Video: $OUTPUT_FILE"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""
