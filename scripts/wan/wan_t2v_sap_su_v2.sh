#!/bin/bash
# ==============================================================================
# Sparse-Ulysses V2 (in-step two-phase head rebalancing) — SAP Multi-GPU Script
# ==============================================================================
# Launches Wan T2V inference with the ISOLATED V2 sparse Ulysses path.
#
# V2 semantics (per step, per layer):
#   ① uniform All-to-All → head parallel
#   ② local K-Means → per-head sparsity (density) & MMA (active blocks)
#   ③ all_gather stats → solve allocation (compare sparsity vs block-count)
#   ④ Balanced All-to-All → redistribute whole heads (QKV + metadata)
#   ⑤ block-sparse attention (timed) for load-balance evaluation
#   ⑥ inverse Balanced All-to-All → restore normal seq-parallel state
#
# Usage:
#   NUM_GPUS=2 bash scripts/wan/wan_t2v_sap_su_v2.sh
#
# Key flags:
#   --sparse_ulysses_v2            Enable V2 (mutually exclusive with --sparse_ulysses)
#   --su_v2_alloc_metric          "sparsity" or "active_blocks"
# ==============================================================================

set -e

# Number of GPUs
NUM_GPUS=${NUM_GPUS:-2}

# Model configuration
MODEL_ID=${MODEL_ID:-"/root/autodl-tmp/Wan2.1-T2V-1.3B-Diffusers"}
PROMPT=${PROMPT:-"A cat walks on the grass, realistic"}
OUTPUT_FILE=${OUTPUT_FILE:-"output_su_v2_sap.mp4"}

# Video parameters
HEIGHT=480
WIDTH=832
NUM_FRAMES=81
NUM_STEPS=50
SEED=42

# SAP parameters  (aligned to the OFFICIAL working SAP recipe; see baseline script)
PATTERN="SAP"
QC=300
KC=1000
TOP_P=0.9
MIN_KC_RATIO=0.10
KMEANS_INIT=50
KMEANS_STEP=2
FIRST_TIMES_FP=0.2
FIRST_LAYERS_FP=0.03

# V2 allocation metric: "sparsity" or "active_blocks"
ALLOC_METRIC=${ALLOC_METRIC:-"active_blocks"}

# Logging
LOG_FILE="./logs/su_v2_${PATTERN}_$(date +%Y%m%d_%H%M%S).jsonl"
mkdir -p ./logs

echo "================================================================"
echo "Sparse-Ulysses V2 SAP Inference"
echo "  GPUs:       $NUM_GPUS"
echo "  Model:      $MODEL_ID"
echo "  Pattern:    $PATTERN"
echo "  Resolution: ${HEIGHT}x${WIDTH}"
echo "  Frames:     $NUM_FRAMES   Steps: $NUM_STEPS"
echo "  QC/KC:      $QC / $KC     Top-P: $TOP_P"
echo "  Metric:     $ALLOC_METRIC"
echo "================================================================"

torchrun \
    --nproc_per_node=$NUM_GPUS \
    --master_port=29500 \
    wan_t2v_inference.py \
    --model_id "$MODEL_ID" \
    --prompt "$PROMPT" \
    --height $HEIGHT \
    --width $WIDTH \
    --num_frames $NUM_FRAMES \
    --num_inference_steps $NUM_STEPS \
    --seed $SEED \
    --pattern "$PATTERN" \
    --num_q_centroids $QC \
    --num_k_centroids $KC \
    --top_p_kmeans $TOP_P \
    --min_kc_ratio $MIN_KC_RATIO \
    --kmeans_iter_init $KMEANS_INIT \
    --kmeans_iter_step $KMEANS_STEP \
    --first_times_fp $FIRST_TIMES_FP \
    --first_layers_fp $FIRST_LAYERS_FP \
    --sparse_ulysses_v2 \
    --su_v2_alloc_metric $ALLOC_METRIC \
    --logging_file "$LOG_FILE" \
    --output_file "$OUTPUT_FILE"

echo "Done! Output: $OUTPUT_FILE"
echo "Log: $LOG_FILE"
