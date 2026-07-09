#!/bin/bash
# ==============================================================================
# Single-GPU SAP baseline — parameter-matched to wan_t2v_sap_su_v2.sh
# ==============================================================================
# Purpose: produce the reference video/log for numerical correctness comparison
# against the V2 sparse-Ulysses (2-GPU) run. Every SAP/K-Means/video parameter
# below is kept byte-for-byte identical to wan_t2v_sap_su_v2.sh; the ONLY
# differences are: no torchrun, no --sparse_ulysses_v2 (i.e. plain single-GPU).
#
# Usage:
#   bash scripts/wan/wan_t2v_sap_baseline_1gpu.sh
# ==============================================================================

set -e

# Model configuration  (identical to v2 script)
MODEL_ID=${MODEL_ID:-"/root/autodl-tmp/Wan2.1-T2V-1.3B-Diffusers"}
PROMPT=${PROMPT:-"A cat walks on the grass, realistic"}
OUTPUT_FILE=${OUTPUT_FILE:-"output_sap_baseline_1gpu.mp4"}

# Video parameters  (identical to v2 script)
HEIGHT=480
WIDTH=832
NUM_FRAMES=81
NUM_STEPS=50
SEED=42

# SAP parameters  (aligned to the OFFICIAL working SAP config, not the broken v2 set)
#   Reference: scripts/wan/wan_t2v_720p_sap.sh (the upstream-validated recipe).
#   The previous values (KC=800, min_kc=0, init=5, TFP=0.075) produced garbled
#   video because K-Means never converged (init=5) and no key-block floor
#   (min_kc=0) let top-p prune away almost all keys. Fixed below.
PATTERN="SAP"
QC=300
KC=1000
TOP_P=0.9
MIN_KC_RATIO=0.10
KMEANS_INIT=50
KMEANS_STEP=2
FIRST_TIMES_FP=0.2
FIRST_LAYERS_FP=0.03

# Logging
LOG_FILE="./logs/sap_baseline_1gpu_$(date +%Y%m%d_%H%M%S).jsonl"
mkdir -p ./logs

echo "================================================================"
echo "Single-GPU SAP Baseline (parameter-matched to V2)"
echo "  Model:      $MODEL_ID"
echo "  Pattern:    $PATTERN"
echo "  Resolution: ${HEIGHT}x${WIDTH}"
echo "  Frames:     $NUM_FRAMES   Steps: $NUM_STEPS   Seed: $SEED"
echo "  QC/KC:      $QC / $KC     Top-P: $TOP_P"
echo "================================================================"

python wan_t2v_inference.py \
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
    --logging_file "$LOG_FILE" \
    --output_file "$OUTPUT_FILE"

echo "Done! Output: $OUTPUT_FILE"
echo "Log: $LOG_FILE"
