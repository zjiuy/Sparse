#!/bin/bash
# ==============================================================================
# Sparse-Ulysses EAR Multi-GPU Inference Script
# ==============================================================================
# Same as SAP but uses EAR (Error-Aware Routing) pattern.
# ==============================================================================

set -e

NUM_GPUS=${NUM_GPUS:-4}
MODEL_ID=${MODEL_ID:-"/root/autodl-tmp/Wan2.1-T2V-1.3B-Diffusers"}
PROMPT=${PROMPT:-"A cat walks on the grass, realistic"}
OUTPUT_FILE=${OUTPUT_FILE:-"output_su_ear.mp4"}

HEIGHT=480
WIDTH=832
NUM_FRAMES=81
NUM_STEPS=50
SEED=42

PATTERN="EAR"
QC=300
KC=800
TOP_P=0.9
KMEANS_INIT=5
KMEANS_STEP=5

WARMUP_STEPS=5
ALLOC_METRIC="active_blocks"

LOG_FILE="./logs/su_${PATTERN}_$(date +%Y%m%d_%H%M%S).jsonl"
mkdir -p ./logs

echo "================================================================"
echo "Sparse-Ulysses EAR Inference"
echo "  GPUs:       $NUM_GPUS"
echo "  Model:      $MODEL_ID"
echo "  Pattern:    $PATTERN"
echo "  Resolution: ${HEIGHT}x${WIDTH}"
echo "  Warmup:     $WARMUP_STEPS steps"
echo "  Metric:     $ALLOC_METRIC"
echo "================================================================"

torchrun \
    --nproc_per_node=$NUM_GPUS \
    --master_port=29501 \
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
