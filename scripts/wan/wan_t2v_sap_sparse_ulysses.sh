#!/bin/bash
# ==============================================================================
# Sparse-Ulysses SAP/EAR Multi-GPU Inference Script
# ==============================================================================
# Launches Wan T2V inference with Sparse Ulysses sequence parallelism.
#
# Usage:
#   bash scripts/wan/wan_t2v_sap_sparse_ulysses.sh
#
# Key parameters:
#   --sparse_ulysses              Enable sparse Ulysses (multi-GPU SP)
#   --sparse_ulysses_warmup_steps  Warmup steps with uniform A2A (default: 5)
#   --sparse_ulysses_alloc_metric  "sparsity" or "active_blocks"
# ==============================================================================

set -e

# Number of GPUs
NUM_GPUS=${NUM_GPUS:-4}

# Model configuration
MODEL_ID=${MODEL_ID:-"/root/autodl-tmp/Wan2.1-T2V-1.3B-Diffusers"}
PROMPT=${PROMPT:-"A cat walks on the grass, realistic"}
OUTPUT_FILE=${OUTPUT_FILE:-"output_su_sap.mp4"}

# Video parameters
HEIGHT=480
WIDTH=832
NUM_FRAMES=81
NUM_STEPS=50
SEED=42

# SAP/EAR parameters
PATTERN="SAP"
QC=300
KC=800
TOP_P=0.9
KMEANS_INIT=5
KMEANS_STEP=5

# Sparse Ulysses parameters
WARMUP_STEPS=5
ALLOC_METRIC="active_blocks"  # "sparsity" or "active_blocks"

# Logging
LOG_FILE="./logs/su_${PATTERN}_$(date +%Y%m%d_%H%M%S).jsonl"
mkdir -p ./logs

echo "================================================================"
echo "Sparse-Ulysses SAP Inference"
echo "  GPUs:       $NUM_GPUS"
echo "  Model:      $MODEL_ID"
echo "  Pattern:    $PATTERN"
echo "  Resolution: ${HEIGHT}x${WIDTH}"
echo "  Frames:     $NUM_FRAMES"
echo "  Steps:      $NUM_STEPS"
echo "  QC/KC:      $QC / $KC"
echo "  Top-P:      $TOP_P"
echo "  Warmup:     $WARMUP_STEPS steps"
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
    --kmeans_iter_init $KMEANS_INIT \
    --kmeans_iter_step $KMEANS_STEP \
    --sparse_ulysses \
    --sparse_ulysses_warmup_steps $WARMUP_STEPS \
    --sparse_ulysses_alloc_metric $ALLOC_METRIC \
    --logging_file "$LOG_FILE" \
    --output_file "$OUTPUT_FILE"

echo "Done! Output: $OUTPUT_FILE"
echo "Log: $LOG_FILE"
