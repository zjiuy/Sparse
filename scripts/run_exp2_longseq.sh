#!/bin/bash
# Exp 2: Long Sequence — V3 SP / CP / SP+CP (4 GPUs, 720p, fewer steps)
# Tests whether longer sequences improve speedup (more compute per byte communicated).
#
# Usage:
#   MODEL_PATH="/root/autodl-tmp/Wan2.1-T2V-1.3B-Diffusers" bash scripts/run_exp2_longseq.sh

set -e

MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/Wan2.1-T2V-1.3B-Diffusers}"
LOG_DIR="${LOG_DIR:-./logs/exp2_longseq}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RUN_DIR="${LOG_DIR}/${TIMESTAMP}"
mkdir -p "${RUN_DIR}"

COMMON=(
    --model_id "${MODEL_PATH}"
    --prompt "A cat walks on the grass, realistic"
    --height 720 --width 1280 --num_frames 33
    --num_inference_steps 8 --seed 42
    --num_q_centroids 200 --num_k_centroids 800
    --top_p_kmeans 0.9 --min_kc_ratio 0.10
    --kmeans_iter_init 10 --kmeans_iter_step 2
    --first_times_fp 0.2 --first_layers_fp 0.03
    --zero_step_kmeans_init
    --pattern EAR
)

echo "================================================================"
echo "  Exp 2: Long Sequence — 720×1280×33, 8 steps, 4 GPUs"
echo "  Run dir: ${RUN_DIR}"
echo "================================================================"
echo ""

# ── 1. SP ──
echo "━━━ [1/4] SP — ulysses_balanced ━━━"
t0=$(date +%s)
torchrun --nproc_per_node=4 --master_port=29500 \
    wan_t2v_inference.py \
        --sparse_ulysses_v3 --su_v3_mode ulysses_balanced \
        --su_v3_attn_mode block_sparse \
        "${COMMON[@]}" \
        --logging_file "${RUN_DIR}/sp_ulysses_balanced.jsonl" \
        --output_file "${RUN_DIR}/vid_sp.mp4" 2>&1 | tee "${RUN_DIR}/sp.log"
t1=$(date +%s); w=$((t1 - t0)); echo "$w" > "${RUN_DIR}/wall_sp.txt"
echo "  ✓ SP — ${w}s"; echo ""

# ── 2. CP ──
echo "━━━ [2/4] CP — ring p2p_overlap ━━━"
t0=$(date +%s)
torchrun --nproc_per_node=4 --master_port=29501 \
    wan_t2v_inference.py \
        --sparse_ulysses_v3 --su_v3_mode ring \
        --su_v3_attn_mode ring_full --su_v3_ring_method p2p_overlap \
        "${COMMON[@]}" \
        --logging_file "${RUN_DIR}/cp_ring.jsonl" \
        --output_file "${RUN_DIR}/vid_cp.mp4" 2>&1 | tee "${RUN_DIR}/cp.log"
t1=$(date +%s); w=$((t1 - t0)); echo "$w" > "${RUN_DIR}/wall_cp.txt"
echo "  ✓ CP — ${w}s"; echo ""

# ── 3. SP+CP uniform ──
echo "━━━ [3/4] SP+CP — hybrid uniform U=2 R=2 ━━━"
t0=$(date +%s)
torchrun --nproc_per_node=4 --master_port=29502 \
    wan_t2v_inference.py \
        --sparse_ulysses_v3 --su_v3_mode hybrid \
        --su_v3_ulysses_size 2 --su_v3_ring_size 2 \
        --su_v3_attn_mode ring_full --su_v3_ring_method p2p_overlap \
        "${COMMON[@]}" \
        --logging_file "${RUN_DIR}/hybrid.jsonl" \
        --output_file "${RUN_DIR}/vid_hybrid.mp4" 2>&1 | tee "${RUN_DIR}/hybrid.log"
t1=$(date +%s); w=$((t1 - t0)); echo "$w" > "${RUN_DIR}/wall_hybrid.txt"
echo "  ✓ Hybrid uniform — ${w}s"; echo ""

# ── 4. SP+CP balanced ──
echo "━━━ [4/4] SP+CP — hybrid_balanced U=2 R=2 ━━━"
t0=$(date +%s)
torchrun --nproc_per_node=4 --master_port=29503 \
    wan_t2v_inference.py \
        --sparse_ulysses_v3 --su_v3_mode hybrid_balanced \
        --su_v3_ulysses_size 2 --su_v3_ring_size 2 \
        --su_v3_attn_mode ring_full --su_v3_ring_method p2p_overlap \
        "${COMMON[@]}" \
        --logging_file "${RUN_DIR}/hybrid_balanced.jsonl" \
        --output_file "${RUN_DIR}/vid_hybrid_balanced.mp4" 2>&1 | tee "${RUN_DIR}/hybrid_balanced.log"
t1=$(date +%s); w=$((t1 - t0)); echo "$w" > "${RUN_DIR}/wall_hybrid_balanced.txt"
echo "  ✓ Hybrid balanced — ${w}s"; echo ""

echo "================================================================"
echo "  Exp 2 Complete!  python scripts/analyze_exp6.py --dir ${RUN_DIR}"
echo "================================================================"
