#!/bin/bash
# Exp 6: V3 SP / CP / SP+CP Comparison (4 GPUs)
# Terminal output + log saving + video saving.
#
# Usage:
#   MODEL_PATH="/root/autodl-tmp/Wan2.1-T2V-1.3B-Diffusers" bash scripts/run_exp6_v3_sp_cp.sh
#   or in screen:
#   screen -dm -S exp6 bash -c 'cd ~/autodl-tmp/SVG && MODEL_PATH="..." bash scripts/run_exp6_v3_sp_cp.sh'

set -e

MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/Wan2.1-T2V-1.3B-Diffusers}"
LOG_DIR="${LOG_DIR:-./logs/exp6_v3_sp_cp}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RUN_DIR="${LOG_DIR}/${TIMESTAMP}"
mkdir -p "${RUN_DIR}"

# ── Common args ──
COMMON=(
    --model_id "${MODEL_PATH}"
    --prompt "A cat walks on the grass, realistic"
    --height 480 --width 832 --num_frames 33
    --num_inference_steps 20 --seed 42
    --num_q_centroids 200 --num_k_centroids 800
    --top_p_kmeans 0.9 --min_kc_ratio 0.10
    --kmeans_iter_init 10 --kmeans_iter_step 2
    --first_times_fp 0.2 --first_layers_fp 0.03
    --zero_step_kmeans_init
    --pattern EAR
)

echo "================================================================"
echo "  Exp 6: V3 SP / CP / SP+CP / SP+CP(bal)  (4 GPUs, 480×832×33, 20 steps)"
echo "  Run dir: ${RUN_DIR}"
echo "  Model:   ${MODEL_PATH}"
echo "================================================================"
echo ""

# ═══════════════════════════════════════════════════════════════════
# 1. SP — ulysses_balanced (Sequence Parallelism)
# ═══════════════════════════════════════════════════════════════════
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  [1/3] V3 SP — ulysses_balanced"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
t0=$(date +%s)
torchrun --nproc_per_node=4 --master_port=29500 \
    wan_t2v_inference.py \
        --sparse_ulysses_v3 \
        --su_v3_mode ulysses_balanced \
        --su_v3_attn_mode block_sparse \
        "${COMMON[@]}" \
        --logging_file "${RUN_DIR}/sp_ulysses_balanced.jsonl" \
        --output_file "${RUN_DIR}/vid_sp.mp4" \
    2>&1 | tee "${RUN_DIR}/sp.log"
t1=$(date +%s)
w=$((t1 - t0))
echo "$w" > "${RUN_DIR}/wall_sp.txt"
echo "  ✓ SP done — wall: ${w}s  |  log: ${RUN_DIR}/sp.log  |  video: ${RUN_DIR}/vid_sp.mp4"
echo ""

# ═══════════════════════════════════════════════════════════════════
# 2. CP — ring (Context Parallelism, p2p_overlap)
# ═══════════════════════════════════════════════════════════════════
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  [2/3] V3 CP — ring (p2p_overlap)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
t0=$(date +%s)
torchrun --nproc_per_node=4 --master_port=29501 \
    wan_t2v_inference.py \
        --sparse_ulysses_v3 \
        --su_v3_mode ring \
        --su_v3_attn_mode ring_full \
        --su_v3_ring_method p2p_overlap \
        "${COMMON[@]}" \
        --logging_file "${RUN_DIR}/cp_ring.jsonl" \
        --output_file "${RUN_DIR}/vid_cp.mp4" \
    2>&1 | tee "${RUN_DIR}/cp.log"
t1=$(date +%s)
w=$((t1 - t0))
echo "$w" > "${RUN_DIR}/wall_cp.txt"
echo "  ✓ CP done — wall: ${w}s  |  log: ${RUN_DIR}/cp.log  |  video: ${RUN_DIR}/vid_cp.mp4"
echo ""

# ═══════════════════════════════════════════════════════════════════
# 3. SP+CP — hybrid (Ulysses×Ring 2D mesh, U=2 R=2)
# ═══════════════════════════════════════════════════════════════════
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  [3/4] V3 SP+CP — hybrid (uniform, U=2 R=2, p2p_overlap)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
t0=$(date +%s)
torchrun --nproc_per_node=4 --master_port=29502 \
    wan_t2v_inference.py \
        --sparse_ulysses_v3 \
        --su_v3_mode hybrid \
        --su_v3_ulysses_size 2 \
        --su_v3_ring_size 2 \
        --su_v3_attn_mode ring_full \
        --su_v3_ring_method p2p_overlap \
        "${COMMON[@]}" \
        --logging_file "${RUN_DIR}/hybrid.jsonl" \
        --output_file "${RUN_DIR}/vid_hybrid.mp4" \
    2>&1 | tee "${RUN_DIR}/hybrid.log"
t1=$(date +%s)
w=$((t1 - t0))
echo "$w" > "${RUN_DIR}/wall_hybrid.txt"
echo "  ✓ SP+CP (uniform) done — wall: ${w}s  |  log: ${RUN_DIR}/hybrid.log  |  video: ${RUN_DIR}/vid_hybrid.mp4"
echo ""

# ═══════════════════════════════════════════════════════════════════
# 4. SP+CP — hybrid_balanced (Balanced Ulysses×Ring 2D mesh, U=2 R=2)
# ═══════════════════════════════════════════════════════════════════
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  [4/4] V3 SP+CP — hybrid_balanced (U=2 R=2, p2p_overlap)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
t0=$(date +%s)
torchrun --nproc_per_node=4 --master_port=29503 \
    wan_t2v_inference.py \
        --sparse_ulysses_v3 \
        --su_v3_mode hybrid_balanced \
        --su_v3_ulysses_size 2 \
        --su_v3_ring_size 2 \
        --su_v3_attn_mode ring_full \
        --su_v3_ring_method p2p_overlap \
        "${COMMON[@]}" \
        --logging_file "${RUN_DIR}/hybrid_balanced.jsonl" \
        --output_file "${RUN_DIR}/vid_hybrid_balanced.mp4" \
    2>&1 | tee "${RUN_DIR}/hybrid_balanced.log"
t1=$(date +%s)
w=$((t1 - t0))
echo "$w" > "${RUN_DIR}/wall_hybrid_balanced.txt"
echo "  ✓ SP+CP (balanced) done — wall: ${w}s  |  log: ${RUN_DIR}/hybrid_balanced.log  |  video: ${RUN_DIR}/vid_hybrid_balanced.mp4"
echo ""

echo "================================================================"
echo "  Exp 6 Complete!"
echo "  Dir:     ${RUN_DIR}/"
echo "  Analyze: python scripts/analyze_exp6.py --dir ${RUN_DIR}"
echo "================================================================"
