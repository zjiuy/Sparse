import argparse
import json
import os
import math
from copy import deepcopy

import torch
from diffusers import AutoencoderKLWan, WanPipeline
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
from diffusers.utils import export_to_video
from termcolor import colored

from dataloader import load_prompt_or_image
from svg.models.wan.inference import replace_wan_attention
from svg.utils.seed import seed_everything
from svg.timer import print_operator_log_data

from svg.logger import logger

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate video from text prompt using Wan-Diffuser")
    parser.add_argument("--model_id", type=str, default="Wan-AI/Wan2.1-T2V-14B-Diffusers",
                        help="Model ID (HuggingFace) or local path to Diffusers model directory")
    parser.add_argument("--local_model_base", type=str, default="/root/autodl-tmp",
                        help="Base directory for locally cached models (AutoDL: /root/autodl-tmp). "
                             "If set, HF model IDs like 'Wan-AI/xxx' are auto-resolved to '{local_model_base}/xxx' when the local path exists.")
    parser.add_argument("--prompt", type=str, default=None, help="Text prompt for video generation")
    parser.add_argument("--negative_prompt", type=str, default=None, help="Negative text prompt to avoid certain features")

    parser.add_argument("--prompt_source", type=str, default="prompt", choices=["prompt", "T2V_Wan_VBench", "T2V_Xingyang_VBench"], help="Source of the prompt")
    parser.add_argument("--prompt_idx", type=int, default=0, help="Index of the prompt")

    parser.add_argument("--height", type=int, default=720, help="Height of the generated video")
    parser.add_argument("--width", type=int, default=1280, help="Width of the generated video")
    parser.add_argument("--num_frames", type=int, default=81, help="Number of frames in the generated video")
    parser.add_argument("--num_inference_steps", type=int, default=50, help="Number of denoising steps in the generated video")
    parser.add_argument("--output_file", type=str, default="output.mp4", help="Output video file name")
    parser.add_argument("--logging_file", type=str, default=None, help="Path to the logging file.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for generation")
    parser.add_argument("--skip_existing", action="store_true", help="Skip generating existing output files")

    parser.add_argument("--pattern", type=str, default="dense", choices=["SVG", "dense", "SAP", "EAR"])
    parser.add_argument("--first_layers_fp", type=float, default=0.025, help="Only works for best config. Leave the 0, 1, 2, 40, 41 layers in FP")
    parser.add_argument("--first_times_fp", type=float, default=0.075, help="Only works for best config. Leave the first 10% timestep in FP")
    
    # SVG related
    parser.add_argument("--num_sampled_rows", type=int, default=64, help="The number of sampled rows")
    parser.add_argument("--sample_mse_max_row", type=int, default=10000, help="The maximum number of rows in attention mask. Prevent OOM.")
    parser.add_argument("--sparsity", type=float, default=0.25, help="The sparsity of the striped attention pattern. Accepts one or two float values.")

    # SAP related
    parser.add_argument("--num_q_centroids", "--qc", type=int, default=50, help="Number of query centroids for KMEANS_BLOCK.")
    parser.add_argument("--num_k_centroids", "--kc", type=int, default=200, help="Number of key centroids for KMEANS_BLOCK.")
    parser.add_argument("--top_p_kmeans", type=float, default=0.9, help="Top-p threshold for block selection in KMEANS_BLOCK.")
    parser.add_argument("--min_kc_ratio", type=float, default=0, help="At least this proportion of key blocks to keep per query block in KMEANS_BLOCK.")
    parser.add_argument("--kmeans_iter_init", type=int, default=0, help="Number of KMeans iterations for initialization in KMEANS_BLOCK.")
    parser.add_argument("--kmeans_iter_step", type=int, default=0, help="Number of KMeans iterations for other diffusion steps in KMEANS_BLOCK.")

    # Sparse Ulysses (multi-GPU sequence parallelism with load balancing)
    parser.add_argument("--sparse_ulysses", action="store_true", help="Enable sparse Ulysses sequence parallelism (multi-GPU).")
    parser.add_argument("--sparse_ulysses_warmup_steps", type=int, default=5, help="Number of warmup steps with uniform A2A before balanced allocation.")
    parser.add_argument("--sparse_ulysses_alloc_metric", type=str, default="active_blocks", choices=["sparsity", "active_blocks", "tile_adjusted"], help="Metric for head allocation: sparsity (density-based), active_blocks (block-count-based), or tile_adjusted (Tensor-Core-tile-aware).")

    # Sparse Ulysses V2 (in-step two-phase head rebalancing; isolated path)
    parser.add_argument("--sparse_ulysses_v2", action="store_true", help="Enable sparse Ulysses V2 (in-step two-phase head rebalancing). Mutually exclusive with --sparse_ulysses.")
    parser.add_argument("--su_v2_alloc_metric", type=str, default="active_blocks", choices=["sparsity", "active_blocks", "tile_adjusted"], help="V2 head allocation metric.")
    parser.add_argument("--su_v2_tile_br", type=int, default=64, help="V2 tile-adjusted burden: FA2 Q-tile size (default 64).")
    parser.add_argument("--su_v2_tile_bc", type=int, default=128, help="V2 tile-adjusted burden: FA2 KV-tile size (default 128).")

    # Sparse Ulysses Standard (non-balanced baseline)
    parser.add_argument("--sparse_ulysses_standard", action="store_true",
                        help="Enable standard (non-balanced) sparse Ulysses for baseline comparison. "
                             "Mutually exclusive with --sparse_ulysses and --sparse_ulysses_v2.")

    # Sparse Ulysses V3 (four-mode unified: ulysses_standard/ulysses_balanced/ring/hybrid)
    parser.add_argument("--sparse_ulysses_v3", action="store_true",
                        help="Enable sparse Ulysses V3 (four-mode unified parallelism). "
                             "Mutually exclusive with --sparse_ulysses, --sparse_ulysses_v2, and --sparse_ulysses_standard.")
    parser.add_argument("--su_v3_mode", type=str, default="ulysses_balanced",
                        choices=["ulysses_standard", "ulysses_balanced", "ring", "hybrid", "hybrid_balanced"],
                        help="V3 mode: ulysses_standard (uniform A2A), ulysses_balanced (load-balanced A2A), "
                             "ring (sequence-parallel ring attention), hybrid (Ulysses × Ring 2D mesh).")
    parser.add_argument("--su_v3_ulysses_size", type=int, default=None,
                        help="V3 Ulysses group size (for hybrid mode). ulysses_size × ring_size must equal world_size.")
    parser.add_argument("--su_v3_ring_size", type=int, default=None,
                        help="V3 Ring group size (for hybrid mode).")
    parser.add_argument("--su_v3_attn_mode", type=str, default="block_sparse",
                        choices=["block_sparse", "ring_full"],
                        help="V3 attention mode: block_sparse (K-Means sparse, local) or ring_full (full ring attention).")
    parser.add_argument("--su_v3_ring_method", type=str, default="p2p_seq",
                        choices=["all_gather", "p2p_seq", "p2p_overlap",
                                 "p2p_sparse", "p2p_overlap_sparse", "all_gather_sparse"],
                        help="V3 ring attention variant (when attn_mode=ring_full): "
                             "all_gather (dense, high memory), p2p_seq (dense, default), "
                             "p2p_overlap (dense, CUDA-stream pipelining), "
                             "p2p_sparse (K-Means sparse), p2p_overlap_sparse (sparse+overlap), "
                             "all_gather_sparse (sparse all_gather).")
    parser.add_argument("--su_v3_alloc_metric", type=str, default="active_blocks",
                        choices=["sparsity", "active_blocks", "tile_adjusted"],
                        help="V3 head allocation metric for ulysses_balanced mode.")
    parser.add_argument("--su_v3_tile_br", type=int, default=64,
                        help="V3 tile-adjusted burden: FA2 Q-tile size.")
    parser.add_argument("--su_v3_tile_bc", type=int, default=128,
                        help="V3 tile-adjusted burden: FA2 KV-tile size.")
    parser.add_argument("--zero_step_kmeans_init", action="store_true",
                        help="Warm-start K-Means centroids during dense (full-attention) steps "
                             "so the first sparse step reuses cached centroids instead of cold-start.")
    parser.add_argument("--su_v3_per_head_timing", action="store_true",
                        help="Enable per-head attention timing during V3 Ulysses inference. "
                             "Adds overhead: runs attention per-head AFTER the normal batched compute "
                             "purely for profiling — does not affect output.")

    args = parser.parse_args()

    # ── Auto-resolve local model path (offline / AutoDL environments) ──
    if args.local_model_base and "/" in args.model_id:
        local_path = os.path.join(args.local_model_base, args.model_id.split("/")[-1])
        if os.path.isdir(local_path):
            logger.info(f"[local-model] Resolved {args.model_id} → {local_path}")
            args.model_id = local_path

    # ── Bind to the correct GPU BEFORE any CUDA allocation ──────────
    # torchrun sets LOCAL_RANK; if present, pin this process now so that
    # pipe.to("cuda") targets the right device instead of defaulting to GPU 0.
    _local_rank = os.environ.get("LOCAL_RANK")
    if _local_rank is not None:
        torch.cuda.set_device(int(_local_rank))
        logger.info(f"[device] LOCAL_RANK={_local_rank} → cuda:{_local_rank}")

    seed_everything(args.seed)

    # In some cases it will raise RuntimeError: cusolver error: CUSOLVER_STATUS_INTERNAL_ERROR
    torch.backends.cuda.preferred_linalg_library(backend="magma")
    
    if args.skip_existing:
        if os.path.exists(args.output_file):
            logger.info(f"Output file {args.output_file} already exists. Skipping generation.")
            exit(0)

    #########################################################
    # Load the model
    #########################################################
    # Available models: Wan-AI/Wan2.1-T2V-14B-Diffusers, Wan-AI/Wan2.1-T2V-1.3B-Diffusers
    model_id = args.model_id
    vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
    flow_shift = 5.0  # 5.0 for 720P, 3.0 for 480P
    scheduler = UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, num_train_timesteps=1000, flow_shift=flow_shift)
    pipe = WanPipeline.from_pretrained(model_id, vae=vae, torch_dtype=torch.bfloat16)
    pipe.scheduler = scheduler
    pipe.to("cuda")
        
    config = pipe.transformer.config
    
    #########################################################
    # Translate the percentage of warmup of layers and timesteps to the actual layers and timesteps
    #########################################################
    ref_scheduler = deepcopy(pipe.scheduler)
    ref_scheduler.set_timesteps(args.num_inference_steps)
    ref_timesteps = ref_scheduler.timesteps
    
    num_fp_timesteps = math.floor(args.first_times_fp * args.num_inference_steps)
    num_fp_layers = math.floor(args.first_layers_fp * config.num_layers)
    if num_fp_timesteps > 0:
        args.first_times_fp = ref_scheduler.timesteps[num_fp_timesteps - 1] - 1
    else:
        args.first_times_fp = 1001 # 1000 is the first timestep
    args.first_layers_fp = num_fp_layers
    
    logger.info(f"Warmup of Timesteps: {num_fp_timesteps} / {args.num_inference_steps} || {args.first_times_fp} / 1000 use FP")
    logger.info(f"Warmup of Layers: {num_fp_layers} / {config.num_layers} use FP")
    
    #########################################################
    # Load the prompt
    #########################################################
    args.prompt, _ = load_prompt_or_image(args.prompt_source, args.prompt_idx, args.prompt, None)

    if args.prompt is None:
        logger.info(colored("Using default prompt", "red"))
        args.prompt = "A cat walks on the grass, realistic"

    if args.negative_prompt is None:
        args.negative_prompt = "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards"

    print("=" * 20 + " Prompts " + "=" * 20)
    print(f"Prompt: {args.prompt}\n\n" + f"Negative Prompt: {args.negative_prompt}")

    #########################################################
    # Replace the attention & time logger
    #########################################################
    if args.pattern == "SVG":
        replace_wan_attention(
            pipe, 
            args.height, 
            args.width, 
            args.num_frames,
            first_layers_fp=args.first_layers_fp,
            first_times_fp=args.first_times_fp,
            pattern=args.pattern,
            # SVG specific
            num_sampled_rows=args.num_sampled_rows,
            sample_mse_max_row=args.sample_mse_max_row,
            sparsity=args.sparsity,
        )
    elif args.pattern == "SAP":
        replace_wan_attention(
            pipe,
            args.height,
            args.width,
            args.num_frames,
            first_layers_fp=args.first_layers_fp,
            first_times_fp=args.first_times_fp,
            pattern=args.pattern,
            # SAP specific
            num_q_centroids=args.num_q_centroids,
            num_k_centroids=args.num_k_centroids,
            top_p_kmeans=args.top_p_kmeans,
            min_kc_ratio=args.min_kc_ratio,
            logging_file=args.logging_file,
            kmeans_iter_init=args.kmeans_iter_init,
            kmeans_iter_step=args.kmeans_iter_step,
            zero_step_kmeans_init=args.zero_step_kmeans_init,
        )
    elif args.pattern == "EAR":
        replace_wan_attention(
            pipe,
            args.height,
            args.width,
            args.num_frames,
            first_layers_fp=args.first_layers_fp,
            first_times_fp=args.first_times_fp,
            pattern=args.pattern,
            num_q_centroids=args.num_q_centroids,
            num_k_centroids=args.num_k_centroids,
            top_p_kmeans=args.top_p_kmeans,
            min_kc_ratio=args.min_kc_ratio,
            logging_file=args.logging_file,
            kmeans_iter_init=args.kmeans_iter_init,
            kmeans_iter_step=args.kmeans_iter_step,
            zero_step_kmeans_init=args.zero_step_kmeans_init,
        )

    #########################################################
    # Sparse Ulysses initialization (multi-GPU)
    #########################################################
    active_su = sum([args.sparse_ulysses, args.sparse_ulysses_v2, args.sparse_ulysses_standard, args.sparse_ulysses_v3])
    if active_su > 1:
        raise ValueError(
            "--sparse_ulysses, --sparse_ulysses_v2, --sparse_ulysses_standard, and --sparse_ulysses_v3 "
            "are mutually exclusive."
        )

    if args.sparse_ulysses_v2:
        import torch.distributed as dist
        from svg.models.wan.sparse_ulysses_v2 import SparseUlyssesV2Attention

        if not dist.is_initialized():
            if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
                rank = int(os.environ["RANK"])
                world_size = int(os.environ["WORLD_SIZE"])
                local_rank = int(os.environ.get("LOCAL_RANK", rank)) % torch.cuda.device_count()
                torch.cuda.set_device(local_rank)
                dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
                logger.info(f"[SU-v2] Initialized dist: rank={rank}/{world_size}, local_rank={local_rank}")
            else:
                raise RuntimeError(
                    "Sparse Ulysses V2 requires torch.distributed. "
                    "Launch with: torchrun --nproc_per_node=N wan_t2v_inference.py --sparse_ulysses_v2 ..."
                )
        else:
            rank = dist.get_rank()
            local_rank = rank % torch.cuda.device_count()

        cp_group = dist.group.WORLD
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        local_rank = rank % torch.cuda.device_count()

        num_heads = config.num_attention_heads if hasattr(config, 'num_attention_heads') else config.num_heads
        head_dim = config.attention_head_dim if hasattr(config, 'attention_head_dim') else config.dim // num_heads

        if rank == 0:
            logger.info(f"[SU-v2] Initializing with {world_size} GPUs, {num_heads} heads, "
                        f"alloc_metric={args.su_v2_alloc_metric}")

        su_v2 = SparseUlyssesV2Attention(
            cp_group=cp_group,
            num_heads=num_heads,
            head_dim=head_dim,
            num_q_centroids=args.num_q_centroids,
            num_k_centroids=args.num_k_centroids,
            top_p=args.top_p_kmeans,
            min_kc_ratio=args.min_kc_ratio,
            alloc_metric=args.su_v2_alloc_metric,
            tile_br=args.su_v2_tile_br,
            tile_bc=args.su_v2_tile_bc,
        )

        os.makedirs("logs", exist_ok=True)
        su_v2.step_log_file = f"./logs/step_v2_rank{rank}.log"

        attached_count = 0
        for block in pipe.transformer.blocks:
            if hasattr(block, 'attn1') and hasattr(block.attn1, 'processor'):
                proc = block.attn1.processor
                if hasattr(proc, 'use_sparse_ulysses_v2'):
                    proc.use_sparse_ulysses_v2 = True
                    proc.sparse_ulysses_v2 = su_v2
                    proc.sparse_ulysses_v2_cp_group = cp_group
                    attached_count += 1
        logger.info(f"[SU-v2] Attached to {attached_count} processor instances.")

        target_device = torch.device(f"cuda:{local_rank}")
        if str(pipe.device) != str(target_device):
            pipe.to(target_device)
            logger.info(f"[SU-v2] Moved pipeline to {target_device} (was {pipe.device})")

    if args.sparse_ulysses_standard:
        import torch.distributed as dist
        from svg.models.wan.sparse_ulysses_standard import StandardUlyssesAttention

        if not dist.is_initialized():
            if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
                rank = int(os.environ["RANK"])
                world_size = int(os.environ["WORLD_SIZE"])
                local_rank = int(os.environ.get("LOCAL_RANK", rank)) % torch.cuda.device_count()
                torch.cuda.set_device(local_rank)
                dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
                logger.info(f"[SU-std] Initialized dist: rank={rank}/{world_size}, local_rank={local_rank}")
            else:
                raise RuntimeError(
                    "Sparse Ulysses Standard requires torch.distributed. "
                    "Launch with: torchrun --nproc_per_node=N wan_t2v_inference.py --sparse_ulysses_standard ..."
                )
        else:
            rank = dist.get_rank()
            local_rank = rank % torch.cuda.device_count()

        cp_group = dist.group.WORLD
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        local_rank = rank % torch.cuda.device_count()

        num_heads = config.num_attention_heads if hasattr(config, 'num_attention_heads') else config.num_heads
        head_dim = config.attention_head_dim if hasattr(config, 'attention_head_dim') else config.dim // num_heads

        if rank == 0:
            logger.info(f"[SU-std] Initializing with {world_size} GPUs, {num_heads} heads "
                        f"(standard non-balanced baseline)")

        su_std = StandardUlyssesAttention(
            cp_group=cp_group,
            num_heads=num_heads,
            head_dim=head_dim,
            num_q_centroids=args.num_q_centroids,
            num_k_centroids=args.num_k_centroids,
            top_p=args.top_p_kmeans,
            min_kc_ratio=args.min_kc_ratio,
        )

        su_std.step_log_file = f"./logs/step_std_rank{rank}.log"

        attached_count = 0
        for block in pipe.transformer.blocks:
            if hasattr(block, 'attn1') and hasattr(block.attn1, 'processor'):
                proc = block.attn1.processor
                if hasattr(proc, 'use_sparse_ulysses_standard'):
                    proc.use_sparse_ulysses_standard = True
                    proc.sparse_ulysses_standard = su_std
                    proc.sparse_ulysses_standard_cp_group = cp_group
                    attached_count += 1
        logger.info(f"[SU-std] Attached to {attached_count} processor instances.")

        target_device = torch.device(f"cuda:{local_rank}")
        if str(pipe.device) != str(target_device):
            pipe.to(target_device)
            logger.info(f"[SU-std] Moved pipeline to {target_device} (was {pipe.device})")

    if args.sparse_ulysses_v3:
        import torch.distributed as dist
        from svg.models.wan.sparse_ulysses_v3 import SparseUlyssesV3Attention

        if not dist.is_initialized():
            if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
                rank = int(os.environ["RANK"])
                world_size = int(os.environ["WORLD_SIZE"])
                local_rank = int(os.environ.get("LOCAL_RANK", rank)) % torch.cuda.device_count()
                torch.cuda.set_device(local_rank)
                dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
                cp_group = dist.group.WORLD
                logger.info(f"[SU-v3] Initialized dist: rank={rank}/{world_size}, local_rank={local_rank}")
            else:
                # Single-GPU mode: no torchrun, P=1 (all collectives are no-ops)
                rank, world_size, local_rank = 0, 1, 0
                cp_group = None
                logger.info(f"[SU-v3] Single-GPU mode (P=1, no torchrun)")
        else:
            rank = dist.get_rank()
            world_size = dist.get_world_size()
            local_rank = rank % torch.cuda.device_count()
            cp_group = dist.group.WORLD

        num_heads = config.num_attention_heads if hasattr(config, 'num_attention_heads') else config.num_heads
        head_dim = config.attention_head_dim if hasattr(config, 'attention_head_dim') else config.dim // num_heads

        # Resolve hybrid topology
        ulysses_size = args.su_v3_ulysses_size
        ring_size = args.su_v3_ring_size
        if args.su_v3_mode in ("hybrid", "hybrid_balanced"):
            if ulysses_size is None and ring_size is None:
                # Default: split evenly
                import math
                ulysses_size = int(math.sqrt(world_size))
                while world_size % ulysses_size != 0:
                    ulysses_size -= 1
                ring_size = world_size // ulysses_size
            elif ulysses_size is None:
                ulysses_size = world_size // ring_size
            elif ring_size is None:
                ring_size = world_size // ulysses_size
            if ulysses_size * ring_size != world_size:
                raise ValueError(
                    f"[SU-v3] Hybrid mode: ulysses_size({ulysses_size}) × ring_size({ring_size}) "
                    f"≠ world_size({world_size})"
                )

        if rank == 0:
            logger.info(f"[SU-v3] Initializing mode={args.su_v3_mode} with {world_size} GPUs, "
                        f"{num_heads} heads, "
                        f"ulysses_size={ulysses_size}, ring_size={ring_size}, "
                        f"attn_mode={args.su_v3_attn_mode}, alloc_metric={args.su_v3_alloc_metric}")

        su_v3 = SparseUlyssesV3Attention(
            cp_group=cp_group,
            num_heads=num_heads,
            head_dim=head_dim,
            mode=args.su_v3_mode,
            ulysses_size=ulysses_size,
            ring_size=ring_size,
            num_q_centroids=args.num_q_centroids,
            num_k_centroids=args.num_k_centroids,
            top_p=args.top_p_kmeans,
            min_kc_ratio=args.min_kc_ratio,
            alloc_metric=args.su_v3_alloc_metric,
            attention_mode=args.su_v3_attn_mode,
            ring_method=args.su_v3_ring_method,
            tile_br=args.su_v3_tile_br,
            tile_bc=args.su_v3_tile_bc,
            logging_file=args.logging_file,
            per_head_timing=args.su_v3_per_head_timing,
        )

        attached_count = 0
        for block in pipe.transformer.blocks:
            if hasattr(block, 'attn1') and hasattr(block.attn1, 'processor'):
                proc = block.attn1.processor
                if hasattr(proc, 'use_sparse_ulysses_v3'):
                    proc.use_sparse_ulysses_v3 = True
                    proc.sparse_ulysses_v3 = su_v3
                    proc.sparse_ulysses_v3_cp_group = cp_group
                    proc.sparse_ulysses_v3_mode = args.su_v3_mode
                    proc.sparse_ulysses_v3_ulysses_size = ulysses_size or 1
                    proc.sparse_ulysses_v3_ring_size = ring_size or 1
                    proc.sparse_ulysses_v3_attn_mode = args.su_v3_attn_mode
                    proc.sparse_ulysses_v3_ring_method = args.su_v3_ring_method
                    attached_count += 1
        logger.info(f"[SU-v3] Attached to {attached_count} processor instances.")

        target_device = torch.device(f"cuda:{local_rank}")
        if str(pipe.device) != str(target_device):
            pipe.to(target_device)
            logger.info(f"[SU-v3] Moved pipeline to {target_device} (was {pipe.device})")

    if args.sparse_ulysses:
        import torch.distributed as dist
        from svg.models.wan.attention import WanAttn_SAPAttn_Processor, WanAttn_EARAttn_Processor
        from svg.models.wan.sparse_ulysses import SparseUlyssesSAPAttention

        # Initialize distributed if launched via torchrun (env vars set but not yet init'd)
        if not dist.is_initialized():
            if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
                rank = int(os.environ["RANK"])
                world_size = int(os.environ["WORLD_SIZE"])
                local_rank = int(os.environ.get("LOCAL_RANK", rank)) % torch.cuda.device_count()
                torch.cuda.set_device(local_rank)
                dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
                logger.info(f"[Sparse-Ulysses] Initialized dist: rank={rank}/{world_size}, local_rank={local_rank}")
            else:
                raise RuntimeError(
                    "Sparse Ulysses requires torch.distributed. "
                    "Launch with: torchrun --nproc_per_node=N wan_t2v_inference.py --sparse_ulysses ..."
                )
        else:
            rank = dist.get_rank()
            local_rank = rank % torch.cuda.device_count()

        cp_group = dist.group.WORLD
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        local_rank = rank % torch.cuda.device_count()

        num_heads = config.num_attention_heads if hasattr(config, 'num_attention_heads') else config.num_heads
        head_dim = config.attention_head_dim if hasattr(config, 'attention_head_dim') else config.dim // num_heads

        if rank == 0:
            logger.info(f"[Sparse-Ulysses] Initializing with {world_size} GPUs, {num_heads} heads, "
                        f"warmup_steps={args.sparse_ulysses_warmup_steps}, "
                        f"alloc_metric={args.sparse_ulysses_alloc_metric}")

        su_attn = SparseUlyssesSAPAttention(
            cp_group=cp_group,
            num_heads=num_heads,
            head_dim=head_dim,
            num_q_centroids=args.num_q_centroids,
            num_k_centroids=args.num_k_centroids,
            top_p=args.top_p_kmeans,
            min_kc_ratio=args.min_kc_ratio,
            warmup_steps=args.sparse_ulysses_warmup_steps,
            alloc_metric=args.sparse_ulysses_alloc_metric,
            tile_br=getattr(args, 'su_v2_tile_br', 64),
            tile_bc=getattr(args, 'su_v2_tile_bc', 128),
        )

        # Attach sparse Ulysses to EVERY processor INSTANCE (not just class)
        # Class attributes can be unreliable with dynamic processor creation.
        attached_count = 0
        for block in pipe.transformer.blocks:
            if hasattr(block, 'attn1') and hasattr(block.attn1, 'processor'):
                proc = block.attn1.processor
                if hasattr(proc, 'use_sparse_ulysses'):
                    proc.use_sparse_ulysses = True
                    proc.sparse_ulysses = su_attn
                    proc.sparse_ulysses_cp_group = cp_group
                    attached_count += 1
        logger.info(f"[Sparse-Ulysses] Attached to {attached_count} processor instances.")

        # Move the pipeline to the correct device for this rank
        # (pipe was originally moved to default cuda:0 before dist init;
        #  each rank must have the model on its own GPU)
        target_device = torch.device(f"cuda:{local_rank}")
        if str(pipe.device) != str(target_device):
            pipe.to(target_device)
            logger.info(f"[Sparse-Ulysses] Moved pipeline to {target_device} (was {pipe.device})")

        if rank == 0:
            logger.info(f"[Sparse-Ulysses] Attached to SAP/EAR processors. "
                        f"Head allocation will be solved after {args.sparse_ulysses_warmup_steps} warmup steps.")

    # Print time logger
    for block in pipe.transformer.blocks:
        block.register_forward_hook(print_operator_log_data)

    #########################################################
    # Generate the video
    #########################################################
    output = pipe(
        prompt=args.prompt, negative_prompt=args.negative_prompt, height=args.height, width=args.width, num_frames=args.num_frames, guidance_scale=5.0, num_inference_steps=args.num_inference_steps
    ).frames[0]

    # Create parent directory for output file if it doesn't exist
    output_dir = os.path.dirname(args.output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    export_to_video(output, args.output_file, fps=16)

    #########################################################
    # Sparse Ulysses timing summary
    #########################################################
    if args.sparse_ulysses:
        su = None
        for block in pipe.transformer.blocks:
            if hasattr(block, 'attn1') and hasattr(block.attn1, 'processor'):
                proc = block.attn1.processor
                if getattr(proc, 'sparse_ulysses', None) is not None:
                    su = proc.sparse_ulysses
                    break
        if su is not None:
            su.print_summary()
            balanced_loads = su.get_balanced_loads()
            if balanced_loads:
                logger.info(f"[Sparse-Ulysses] Balanced step #{balanced_loads['step']}: "
                            f"imbalance={balanced_loads['imbalance_ratio']:.3f}x "
                            f"per_rank={balanced_loads['per_rank_compute_ms']}")

    if args.sparse_ulysses_v2:
        su_v2_ref = None
        for block in pipe.transformer.blocks:
            if hasattr(block, 'attn1') and hasattr(block.attn1, 'processor'):
                proc = block.attn1.processor
                if getattr(proc, 'sparse_ulysses_v2', None) is not None:
                    su_v2_ref = proc.sparse_ulysses_v2
                    break
        if su_v2_ref is not None:
            su_v2_ref.print_summary()
            loads = su_v2_ref.get_balanced_loads()
            if loads:
                logger.info(f"[SU-v2] step #{loads['step']}: "
                            f"imbalance={loads['imbalance_ratio']:.3f}x "
                            f"per_rank={loads['per_rank_compute_ms']}")

    if args.sparse_ulysses_standard:
        su_std_ref = None
        for block in pipe.transformer.blocks:
            if hasattr(block, 'attn1') and hasattr(block.attn1, 'processor'):
                proc = block.attn1.processor
                if getattr(proc, 'sparse_ulysses_standard', None) is not None:
                    su_std_ref = proc.sparse_ulysses_standard
                    break
        if su_std_ref is not None:
            su_std_ref.print_summary()

    if args.sparse_ulysses_v3:
        su_v3_ref = None
        for block in pipe.transformer.blocks:
            if hasattr(block, 'attn1') and hasattr(block.attn1, 'processor'):
                proc = block.attn1.processor
                if getattr(proc, 'sparse_ulysses_v3', None) is not None:
                    su_v3_ref = proc.sparse_ulysses_v3
                    break
        if su_v3_ref is not None:
            su_v3_ref.print_summary()
            su_v3_ref.print_per_head_summary()
            loads = su_v3_ref.get_balanced_loads()
            if loads:
                logger.info(f"[SU-v3] step #{loads['step']}: "
                            f"imbalance={loads['imbalance_ratio']:.3f}x "
                            f"per_rank={loads['per_rank_compute_ms']}")
            su_v3_ref.clear_cache()
