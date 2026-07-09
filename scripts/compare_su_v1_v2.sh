#!/bin/bash
# ==============================================================================
# Sparse Ulysses V1 vs V2 vs Baseline Comparison Script
# ==============================================================================
# Runs three T2V inference configurations with IDENTICAL model & SAP parameters
# to compare performance (throughput, load balance, communication) and quality.
#
#   run 1: Single-GPU SAP baseline  (no sequence parallelism)
#   run 2: V1 — cross-step cached allocation, 1 all-to-all per step
#   run 3: V2 — in-step two-phase rebalancing, 2 all-to-alls per step
#
# Usage:
#   bash scripts/compare_su_v1_v2.sh
#
# Prerequisites: ≥2 GPUs, torchrun available
# ==============================================================================

set -e

# ── Configurable parameters ──────────────────────────────────────────────
MODEL_ID="${MODEL_ID:-/root/autodl-tmp/Wan2.1-T2V-1.3B-Diffusers}"
PROMPT="${PROMPT:-A cat walks on the grass, realistic style, green field}"
SEED="${SEED:-42}"
HEIGHT="${HEIGHT:-480}"
WIDTH="${WIDTH:-832}"
NUM_FRAMES="${NUM_FRAMES:-81}"
NUM_STEPS="${NUM_STEPS:-50}"

PATTERN="${PATTERN:-SAP}"
QC="${QC:-300}"
KC="${KC:-800}"
TOP_P="${TOP_P:-0.9}"
MIN_KC="${MIN_KC:-0.10}"
KMEANS_INIT="${KMEANS_INIT:-50}"
KMEANS_STEP="${KMEANS_STEP:-2}"
FIRST_TIMES_FP="${FIRST_TIMES_FP:-0.2}"
FIRST_LAYERS_FP="${FIRST_LAYERS_FP:-0.03}"

# V1 specific
SU_WARMUP="${SU_WARMUP:-5}"
SU_ALLOC_METRIC="${SU_ALLOC_METRIC:-active_blocks}"

# V2 specific
SU_V2_ALLOC_METRIC="${SU_V2_ALLOC_METRIC:-active_blocks}"

# Output
OUT_DIR="${OUT_DIR:-./compare_outputs}"
LOG_DIR="${LOG_DIR:-./compare_logs}"
mkdir -p "$OUT_DIR" "$LOG_DIR"

BASELINE_OUT="${OUT_DIR}/0_baseline_sap.mp4"
BASELINE_LOG="${LOG_DIR}/0_baseline_sap.jsonl"
V1_OUT="${OUT_DIR}/1_v1_sap.mp4"
V1_LOG="${LOG_DIR}/1_v1_sap.jsonl"
V2_OUT="${OUT_DIR}/2_v2_sap.mp4"
V2_LOG="${LOG_DIR}/2_v2_sap.jsonl"

# ── Common args (appended to every run) ───────────────────────────────────
COMMON_ARGS=(
    --model_id "$MODEL_ID"
    --prompt "$PROMPT"
    --seed "$SEED"
    --height "$HEIGHT"
    --width "$WIDTH"
    --num_frames "$NUM_FRAMES"
    --num_inference_steps "$NUM_STEPS"
    --pattern "$PATTERN"
    --num_q_centroids "$QC"
    --num_k_centroids "$KC"
    --top_p_kmeans "$TOP_P"
    --min_kc_ratio "$MIN_KC"
    --kmeans_iter_init "$KMEANS_INIT"
    --kmeans_iter_step "$KMEANS_STEP"
    --first_times_fp "$FIRST_TIMES_FP"
    --first_layers_fp "$FIRST_LAYERS_FP"
)

# ═══════════════════════════════════════════════════════════════════════════
echo "=========================================================================="
echo "  Sparse Ulysses V1 vs V2 vs Baseline Comparison"
echo "=========================================================================="
echo "  Model:    $MODEL_ID"
echo "  Pattern:  $PATTERN  QC/KC: $QC/$KC"
echo "  Res:      ${HEIGHT}x${WIDTH}  Frames: $NUM_FRAMES  Steps: $NUM_STEPS"
echo "  Seed:     $SEED"
echo "  Outputs:  $OUT_DIR/"
echo "  Logs:     $LOG_DIR/"
echo "=========================================================================="

# ═══════════════════════════════════════════════════════════════════════════
# 1) Single-GPU SAP baseline
# ═══════════════════════════════════════════════════════════════════════════
echo ""
echo ">>> [1/3] Single-GPU SAP baseline"
python wan_t2v_inference.py \
    "${COMMON_ARGS[@]}" \
    --output_file "$BASELINE_OUT" \
    --logging_file "$BASELINE_LOG"
echo "<<< [1/3] Done: $BASELINE_OUT"

# ═══════════════════════════════════════════════════════════════════════════
# 2) V1 — cross-step cached, 1 A2A / step  (2 GPUs)
# ═══════════════════════════════════════════════════════════════════════════
echo ""
echo ">>> [2/3] V1 Sparse Ulysses (cross-step cached, 1 A2A/step)"
torchrun --nproc_per_node=2 --master_port=29520 \
    wan_t2v_inference.py \
    "${COMMON_ARGS[@]}" \
    --sparse_ulysses \
    --sparse_ulysses_warmup_steps "$SU_WARMUP" \
    --sparse_ulysses_alloc_metric "$SU_ALLOC_METRIC" \
    --output_file "$V1_OUT" \
    --logging_file "$V1_LOG"
echo "<<< [2/3] Done: $V1_OUT"

# ═══════════════════════════════════════════════════════════════════════════
# 3) V2 — in-step two-phase, 2 A2A / step  (2 GPUs)
# ═══════════════════════════════════════════════════════════════════════════
echo ""
echo ">>> [3/3] V2 Sparse Ulysses (in-step two-phase, 2 A2A/step)"
torchrun --nproc_per_node=2 --master_port=29521 \
    wan_t2v_inference.py \
    "${COMMON_ARGS[@]}" \
    --sparse_ulysses_v2 \
    --su_v2_alloc_metric "$SU_V2_ALLOC_METRIC" \
    --output_file "$V2_OUT" \
    --logging_file "$V2_LOG"
echo "<<< [3/3] Done: $V2_OUT"

# ═══════════════════════════════════════════════════════════════════════════
echo ""
echo "=========================================================================="
echo "  Comparison complete!"
echo ""
echo "  Videos:"
echo "    0_baseline  : $BASELINE_OUT"
echo "    1_v1        : $V1_OUT"
echo "    2_v2        : $V2_OUT"
echo ""
echo "  Logs:"
echo "    baseline    : $BASELINE_LOG"
echo "    v1          : $V1_LOG"
echo "    v2          : $V2_LOG"
echo ""
echo "  To compare quality: play the three mp4 files side-by-side."
echo "  To compare timing:  look for 'Timing Summary' and 'imbalance' sections"
echo "                       in the stdout logs of each run."
echo "=========================================================================="
