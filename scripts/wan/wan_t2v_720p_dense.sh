resolution="720p"
infer_step=50

prompt_id=1

prompt=$(cat examples/${prompt_id}/prompt.txt)

# Model: set MODEL_ID env var to override
MODEL_ID=${MODEL_ID:-"/root/autodl-tmp/Wan2.1-T2V-1.3B-Diffusers"}

output_dir="result/wan/t2v/dense"

# Video Cfg
video_cfg="Step_${infer_step}-Res_${resolution}"

output_feature="${video_cfg}"

echo "Using model: $MODEL_ID"

python wan_t2v_inference.py \
    --model_id "$MODEL_ID" \
    --prompt "${prompt}" \
    --height 720 \
    --width 1280 \
    --seed 0 \
    --num_inference_steps $infer_step \
    --pattern "dense" \
    --output_file "${output_dir}/${output_feature}/${prompt_id}-0.mp4"
