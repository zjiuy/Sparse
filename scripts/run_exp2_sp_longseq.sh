#!/bin/bash
# Exp 2: SP Long Sequence — 3 SP variants at high resolution
# ulysses_standard / ulysses_balanced(active_blocks) / ulysses_balanced(sparsity)
#
# Usage:
#   MODEL_PATH="/root/autodl-tmp/Wan2.1-T2V-1.3B-Diffusers" bash scripts/run_exp2_sp_longseq.sh

set -e

MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/Wan2.1-T2V-1.3B-Diffusers}"
LOG_DIR="${LOG_DIR:-./logs/exp2_sp_longseq}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RUN_DIR="${LOG_DIR}/${TIMESTAMP}"
mkdir -p "${RUN_DIR}"

# Long sequence: 720p × 33 frames = heavy compute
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
echo "  Exp 2: SP Long Sequence — 720×1280×33, 8 steps, 4 GPUs"
echo "  Run dir: ${RUN_DIR}"
echo "================================================================"
echo ""

# ── 1. SP Standard (uniform A2A, block_sparse) ──
echo "━━━ [1/3] SP standard (uniform A2A) ━━━"
t0=$(date +%s)
torchrun --nproc_per_node=4 --master_port=29500 \
    wan_t2v_inference.py \
        --sparse_ulysses_v3 --su_v3_mode ulysses_standard \
        --su_v3_attn_mode block_sparse \
        "${COMMON[@]}" \
        --logging_file "${RUN_DIR}/sp_standard.jsonl" \
        --output_file "${RUN_DIR}/vid_sp_standard.mp4" 2>&1 | tee "${RUN_DIR}/sp_standard.log"
t1=$(date +%s); w=$((t1 - t0)); echo "$w" > "${RUN_DIR}/wall_sp_standard.txt"
echo "  ✓ SP standard — ${w}s"; echo ""

# ── 2. SP Balanced (active_blocks, block_sparse) ──
echo "━━━ [2/3] SP balanced (active_blocks) ━━━"
t0=$(date +%s)
torchrun --nproc_per_node=4 --master_port=29501 \
    wan_t2v_inference.py \
        --sparse_ulysses_v3 --su_v3_mode ulysses_balanced \
        --su_v3_alloc_metric active_blocks \
        --su_v3_attn_mode block_sparse \
        "${COMMON[@]}" \
        --logging_file "${RUN_DIR}/sp_balanced_blocks.jsonl" \
        --output_file "${RUN_DIR}/vid_sp_balanced_blocks.mp4" 2>&1 | tee "${RUN_DIR}/sp_balanced_blocks.log"
t1=$(date +%s); w=$((t1 - t0)); echo "$w" > "${RUN_DIR}/wall_sp_balanced_blocks.txt"
echo "  ✓ SP balanced (active_blocks) — ${w}s"; echo ""

# ── 3. SP Balanced (sparsity, block_sparse) ──
echo "━━━ [3/3] SP balanced (sparsity) ━━━"
t0=$(date +%s)
torchrun --nproc_per_node=4 --master_port=29502 \
    wan_t2v_inference.py \
        --sparse_ulysses_v3 --su_v3_mode ulysses_balanced \
        --su_v3_alloc_metric sparsity \
        --su_v3_attn_mode block_sparse \
        "${COMMON[@]}" \
        --logging_file "${RUN_DIR}/sp_balanced_sparsity.jsonl" \
        --output_file "${RUN_DIR}/vid_sp_balanced_sparsity.mp4" 2>&1 | tee "${RUN_DIR}/sp_balanced_sparsity.log"
t1=$(date +%s); w=$((t1 - t0)); echo "$w" > "${RUN_DIR}/wall_sp_balanced_sparsity.txt"
echo "  ✓ SP balanced (sparsity) — ${w}s"; echo ""

echo "================================================================"
echo "  Exp 2 SP LongSeq Complete!"
echo "  Dir: ${RUN_DIR}/"
echo "================================================================"
