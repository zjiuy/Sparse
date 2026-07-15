#!/bin/bash
# Exp 5: CP+SP Full System Comparison
# Compares single-GPU dense, V2, V3×4 modes on 4 GPUs
#
# Usage (MUST run in screen/tmux to survive SSH disconnect):
#   screen -S exp5
#   MODEL_PATH="/root/autodl-tmp/Wan2.1-T2V-1.3B-Diffusers" bash scripts/run_exp5_cp_sp.sh
#
#   Ctrl+A D to detach, screen -r exp5 to reattach.

MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/Wan2.1-T2V-1.3B-Diffusers}"
LOG_DIR="${LOG_DIR:-./logs/exp5_cp_sp}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RUN_DIR="${LOG_DIR}/${TIMESTAMP}"

# Common args for all experiments
COMMON_ARGS=(
    --model_id "${MODEL_PATH}"
    --prompt "A cat walks on the grass, realistic"
    --height 480 --width 832 --num_frames 33
    --num_inference_steps 20 --seed 42
    --output_file /tmp/exp5_dummy.mp4
    --num_q_centroids 200 --num_k_centroids 800
    --top_p_kmeans 0.9 --min_kc_ratio 0.10
    --kmeans_iter_init 10 --kmeans_iter_step 2
    --first_times_fp 0.2 --first_layers_fp 0.03
    --zero_step_kmeans_init
)

mkdir -p "${RUN_DIR}"

# ── Helper: run a config, capture wall time and exit code ──
run_config() {
    local name="$1"
    shift
    local logfile="${RUN_DIR}/${name}.log"
    echo "=== ${name} ===" | tee -a "${logfile}"
    echo "Command: $*" | tee -a "${logfile}"
    local t0=$(date +%s)
    "$@" >> "${logfile}" 2>&1
    local ec=$?
    local t1=$(date +%s)
    local wall=$((t1 - t0))
    echo "WALL_TIME=${wall}" | tee -a "${logfile}"
    echo "EXIT_CODE=${ec}" | tee -a "${logfile}"
    if [ ${ec} -ne 0 ]; then
        echo "  ✗ ${name} FAILED (exit=${ec}, wall=${wall}s)"
    else
        echo "  ✓ ${name} done (${wall}s)"
    fi
}

echo "================================================================"
echo "  Exp 5: CP+SP Full System Comparison"
echo "  Run dir: ${RUN_DIR}"
echo "  Model: ${MODEL_PATH}"
echo "  Time: ${TIMESTAMP}"
echo "================================================================"
echo ""

# ═══════════════════════════════════════════════════════════════════
# 1. Single-GPU Dense Baseline
# ═══════════════════════════════════════════════════════════════════
echo "[1/6] Single-GPU Dense Baseline..."
run_config "single_dense" \
    python wan_t2v_inference.py \
        --pattern dense \
        "${COMMON_ARGS[@]}" \
        --output_file "${RUN_DIR}/vid_single_dense.mp4"

# ═══════════════════════════════════════════════════════════════════
# 2. V2 (Sparse Ulysses V2, 4 GPUs)
# ═══════════════════════════════════════════════════════════════════
echo "[2/6] V2 (sparse_ulysses_v2, 4 GPUs)..."
run_config "v2" \
    torchrun --nproc_per_node=4 --master_port=29500 \
        wan_t2v_inference.py \
            --sparse_ulysses_v2 \
            --pattern EAR \
            "${COMMON_ARGS[@]}" \
            --logging_file "${RUN_DIR}/v2_timing.jsonl" \
            --output_file "${RUN_DIR}/vid_v2.mp4"

# ═══════════════════════════════════════════════════════════════════
# 3. V3 — ulysses_standard (uniform A2A, 4 GPUs)
# ═══════════════════════════════════════════════════════════════════
echo "[3/6] V3 ulysses_standard (SP, uniform A2A)..."
run_config "v3_ulysses_standard" \
    torchrun --nproc_per_node=4 --master_port=29501 \
        wan_t2v_inference.py \
            --sparse_ulysses_v3 \
            --su_v3_mode ulysses_standard \
            --su_v3_attn_mode block_sparse \
            --pattern EAR \
            "${COMMON_ARGS[@]}" \
            --logging_file "${RUN_DIR}/v3_ulysses_standard_timing.jsonl" \
            --output_file "${RUN_DIR}/vid_v3_ulysses_standard.mp4"

# ═══════════════════════════════════════════════════════════════════
# 4. V3 — ulysses_balanced (balanced A2A, 4 GPUs)
# ═══════════════════════════════════════════════════════════════════
echo "[4/6] V3 ulysses_balanced (SP, balanced A2A)..."
run_config "v3_ulysses_balanced" \
    torchrun --nproc_per_node=4 --master_port=29502 \
        wan_t2v_inference.py \
            --sparse_ulysses_v3 \
            --su_v3_mode ulysses_balanced \
            --su_v3_attn_mode block_sparse \
            --pattern EAR \
            "${COMMON_ARGS[@]}" \
            --logging_file "${RUN_DIR}/v3_ulysses_balanced_timing.jsonl" \
            --output_file "${RUN_DIR}/vid_v3_ulysses_balanced.mp4"

# ═══════════════════════════════════════════════════════════════════
# 5. V3 — ring (ring attention, 4 GPUs, p2p_overlap)
# ═══════════════════════════════════════════════════════════════════
echo "[5/6] V3 ring (CP, p2p_overlap)..."
run_config "v3_ring" \
    torchrun --nproc_per_node=4 --master_port=29503 \
        wan_t2v_inference.py \
            --sparse_ulysses_v3 \
            --su_v3_mode ring \
            --su_v3_attn_mode ring_full \
            --su_v3_ring_method p2p_overlap \
            --pattern EAR \
            "${COMMON_ARGS[@]}" \
            --logging_file "${RUN_DIR}/v3_ring_timing.jsonl" \
            --output_file "${RUN_DIR}/vid_v3_ring.mp4"

# ═══════════════════════════════════════════════════════════════════
# 6. V3 — hybrid (Ulysses×Ring 2D mesh, U=2 R=2, p2p_overlap)
# ═══════════════════════════════════════════════════════════════════
echo "[6/6] V3 hybrid (CP+SP, U=2 R=2, p2p_overlap)..."
run_config "v3_hybrid" \
    torchrun --nproc_per_node=4 --master_port=29504 \
        wan_t2v_inference.py \
            --sparse_ulysses_v3 \
            --su_v3_mode hybrid \
            --su_v3_ulysses_size 2 \
            --su_v3_ring_size 2 \
            --su_v3_attn_mode ring_full \
            --su_v3_ring_method p2p_overlap \
            --pattern EAR \
            "${COMMON_ARGS[@]}" \
            --logging_file "${RUN_DIR}/v3_hybrid_timing.jsonl" \
            --output_file "${RUN_DIR}/vid_v3_hybrid.mp4"

echo ""
echo "================================================================"
echo "  Exp 5 Complete!"
echo "  Results in: ${RUN_DIR}"
echo ""
echo "  Run analysis:"
echo "    python scripts/analyze_exp5.py --dir ${RUN_DIR}"
echo "================================================================"
