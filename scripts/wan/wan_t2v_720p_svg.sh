resolution="720p"
infer_step=50

first_times_fp=0.2
first_layers_fp=0.03

sparsity=0.3

prompt_id=1

prompt=$(cat examples/${prompt_id}/prompt.txt)

# Model: set MODEL_ID env var to override
MODEL_ID=${MODEL_ID:-"/root/autodl-tmp/Wan2.1-T2V-1.3B-Diffusers"}

output_dir="result/wan/t2v/svg"

# Video Cfg
video_cfg="Step_${infer_step}-Res_${resolution}"

# Dense Attention Cfg
dense_attention_cfg="TFP_${first_times_fp}-LFP_${first_layers_fp}"

# Sparsity Cfg
sparsity_cfg="Sparsity_${sparsity}"

# Output feature
output_feature="${video_cfg}/${dense_attention_cfg}/${sparsity_cfg}"

echo "Using model: $MODEL_ID"

python wan_t2v_inference.py \
    --model_id "$MODEL_ID" \
    --prompt "${prompt}" \
    --height 720 \
    --width 1280 \
    --seed 0 \
    --num_inference_steps $infer_step \
    --pattern "SVG" \
    --num_sampled_rows 64 \
    --sparsity $sparsity \
    --first_times_fp $first_times_fp \
    --first_layers_fp $first_layers_fp \
    --output_file "${output_dir}/${output_feature}/${prompt_id}-0.mp4"
