#!/bin/bash
# ============================================================================
# Sparse Ulysses V3 — Paper Experiments Runner
# ============================================================================
# Run all 5 experiments and collect results.
#
# Prerequisites:
#   - 2-8 GPU cluster with torchrun
#   - Model: Wan2.1-T2V-1.3B-Diffusers at /root/autodl-tmp/
#   - SVG environment activated
#
# Usage:
#   bash scripts/run_paper_experiments.sh
# ============================================================================

set -e
MODEL="/root/autodl-tmp/Wan2.1-T2V-1.3B-Diffusers"
PROMPT="A cat walks on the grass, realistic"
LOGDIR="./logs/paper"
mkdir -p "$LOGDIR" /tmp/svg_outputs

# Shared args (K-Means + sparsity)
SHARED="--model_id $MODEL --prompt \"$PROMPT\" \
    --height 480 --width 832 --num_frames 33 \
    --num_inference_steps 20 --seed 0 --pattern EAR \
    --num_q_centroids 200 --num_k_centroids 800 \
    --top_p_kmeans 0.9 --min_kc_ratio 0.10 \
    --kmeans_iter_init 10 --kmeans_iter_step 2 \
    --first_times_fp 0.2 --first_layers_fp 0.03 \
    --zero_step_kmeans_init"

echo "============================================================"
echo " Exp 1: K-Means Single-GPU vs Seq-Parallel (correctness+speed)"
echo "============================================================"
echo "  Run: torchrun --nproc_per_node=2 scripts/bench_kmeans_sp.py"
torchrun --nproc_per_node=2 scripts/bench_kmeans_sp.py 2>&1 | tee "$LOGDIR/exp1_kmeans_sp.log"
echo ""
echo "  Run: torchrun --nproc_per_node=4 scripts/bench_kmeans_sp.py"
torchrun --nproc_per_node=4 scripts/bench_kmeans_sp.py 2>&1 | tee -a "$LOGDIR/exp1_kmeans_sp.log"

echo ""
echo "============================================================"
echo " Exp 2: Ulysses Standard vs Balanced (MMA vs Sparsity)"
echo "============================================================"

echo "  [2a] ulysses_standard baseline..."
torchrun --nproc_per_node=2 wan_t2v_inference.py \
    --sparse_ulysses_v3 --su_v3_mode ulysses_standard \
    --su_v3_attn_mode block_sparse \
    $SHARED \
    --output_file /tmp/svg_outputs/exp2_std.mp4 \
    --logging_file "$LOGDIR/exp2_std.jsonl" 2>&1 | tail -20

echo "  [2b] ulysses_balanced (tile_adjusted / MMA)..."
torchrun --nproc_per_node=2 wan_t2v_inference.py \
    --sparse_ulysses_v3 --su_v3_mode ulysses_balanced \
    --su_v3_attn_mode block_sparse --su_v3_alloc_metric tile_adjusted \
    $SHARED \
    --output_file /tmp/svg_outputs/exp2_bal_mma.mp4 \
    --logging_file "$LOGDIR/exp2_bal_mma.jsonl" 2>&1 | tail -20

echo "  [2c] ulysses_balanced (sparsity)..."
torchrun --nproc_per_node=2 wan_t2v_inference.py \
    --sparse_ulysses_v3 --su_v3_mode ulysses_balanced \
    --su_v3_attn_mode block_sparse --su_v3_alloc_metric sparsity \
    $SHARED \
    --output_file /tmp/svg_outputs/exp2_bal_sp.mp4 \
    --logging_file "$LOGDIR/exp2_bal_sp.jsonl" 2>&1 | tail -20

echo "  [2d] Analyze..."
python scripts/bench_ulysses_balance.py \
    --logs "$LOGDIR/exp2_std.jsonl" "$LOGDIR/exp2_bal_mma.jsonl" "$LOGDIR/exp2_bal_sp.jsonl" \
    --names "ulysses_std" "balanced(MMA)" "balanced(sparsity)" \
    2>&1 | tee "$LOGDIR/exp2_balance.txt"

echo ""
echo "============================================================"
echo " Exp 3: 3 Ring Methods — Micro-benchmark"
echo "============================================================"
echo "  Run: torchrun --nproc_per_node=2 scripts/bench_ring_methods.py"
torchrun --nproc_per_node=2 scripts/bench_ring_methods.py 2>&1 | tee "$LOGDIR/exp3_ring_micro.log"

echo "  Run: torchrun --nproc_per_node=4 scripts/bench_ring_methods.py"
torchrun --nproc_per_node=4 scripts/bench_ring_methods.py 2>&1 | tee -a "$LOGDIR/exp3_ring_micro.log"

echo ""
echo "============================================================"
echo " Exp 4: 3 Ring Methods — End-to-End Inference"
echo "============================================================"

for method in p2p_seq p2p_overlap all_gather; do
    echo "  [4] ring + ring_full + $method ..."
    torchrun --nproc_per_node=2 wan_t2v_inference.py \
        --sparse_ulysses_v3 --su_v3_mode ring \
        --su_v3_attn_mode ring_full --su_v3_ring_method $method \
        $SHARED \
        --output_file "/tmp/svg_outputs/exp4_ring_${method}.mp4" \
        --logging_file "$LOGDIR/exp4_ring_${method}.jsonl" 2>&1 | tail -20
done

echo ""
echo "============================================================"
echo " Exp 5: Full System Performance (all modes vs baseline)"
echo "============================================================"

echo "  [5a] Single-GPU Dense baseline..."
python wan_t2v_inference.py \
    --model_id "$MODEL" --prompt "$PROMPT" \
    --height 480 --width 832 --num_frames 33 \
    --num_inference_steps 20 --seed 0 --pattern EAR \
    --output_file /tmp/svg_outputs/exp5_dense.mp4 \
    --logging_file "$LOGDIR/exp5_dense.jsonl" 2>&1 | tail -10

# V3 modes (all 4 on 2 GPUs)
for mode in ulysses_standard ulysses_balanced ring hybrid; do
    extra=""
    if [ "$mode" = "ulysses_balanced" ]; then
        extra="--su_v3_alloc_metric tile_adjusted"
    fi
    if [ "$mode" = "ring" ]; then
        extra="--su_v3_attn_mode ring_full --su_v3_ring_method p2p_overlap"
    fi
    if [ "$mode" = "hybrid" ]; then
        extra="--su_v3_ulysses_size 1 --su_v3_ring_size 2 --su_v3_attn_mode ring_full"
    fi

    echo "  [5b] V3 $mode (2 GPUs)..."
    torchrun --nproc_per_node=2 wan_t2v_inference.py \
        --sparse_ulysses_v3 --su_v3_mode $mode $extra \
        $SHARED \
        --output_file "/tmp/svg_outputs/exp5_v3_${mode}.mp4" \
        --logging_file "$LOGDIR/exp5_v3_${mode}.jsonl" 2>&1 | tail -20
done

# V2 comparison (if needed)
echo "  [5c] V2 ulysses_balanced (2 GPUs)..."
torchrun --nproc_per_node=2 wan_t2v_inference.py \
    --sparse_ulysses_v2 --su_v2_alloc_metric tile_adjusted \
    $SHARED \
    --output_file /tmp/svg_outputs/exp5_v2.mp4 \
    --logging_file "$LOGDIR/exp5_v2.jsonl" 2>&1 | tail -20

echo ""
echo "============================================================"
echo " All experiments complete!"
echo " Logs: $LOGDIR/"
echo " Outputs: /tmp/svg_outputs/"
echo "============================================================"
