import json
import sys
import warnings
from typing import Optional

import flashinfer
import torch
import torch.nn.functional as F
from diffusers.models.attention_processor import Attention
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.normalization import RMSNorm as DiffusersRMSNorm
from torch.nn.attention.flex_attention import (
    flex_attention,
)

from ...kernels.triton.permute import apply_inverse_permutation_triton, permute_tensor_by_labels_triton
from ...kernels.triton.rmsnorm import triton_rmsnorm_forward
from ...kmeans_utils import (
    batch_kmeans_Euclid,
    density_calculation,
    identify_dynamic_map_estimated,
    dynamic_block_sparse_fwd_flashinfer,
    dynamic_block_sparse_prune_fwd_flashinfer,
    identify_dynamic_map,
    scatter_mean_fused,
)
from ...logger import logger
from ...timer import time_logging_decorator
from ...utils.misc import Color
from .placement import (
    ref_wan_hidden_states_placement,
    ref_wan_sparse_head_placement,
    wan_hidden_states_placement,
    wan_sparse_head_placement,
)
from .sparse_ulysses import SparseUlyssesSAPAttention, create_sparse_ulysses_attention
from .sparse_ulysses_v3 import SparseUlyssesV3Attention
from .utils import (
    create_block_mask_cached,
    flashinfer_sparse_attn_forward,
    gen_temporal_mask,
    generate_temporal_head_mask_mod,
)

try:
    # raise ImportError  # TODO: Remove this
    sys.path.append("svg/kernels/build/")
    import _kernels

    def apply_rotary_emb(query: torch.Tensor, key: torch.Tensor, freqs: torch.Tensor):
        freqs_real, freqs_imag = freqs
        _kernels.apply_qk_rope_inplace_cossin_complex(query, key, freqs_real, freqs_imag, 0)  # len_text_prompt = 0
        return query, key

    ENABLE_FAST_KERNEL = True

    logger.info(f"{Color.green}Using Fast CUDA and Triton Kernels{Color.reset}")


except ImportError:
    warnings.warn("Could not import RoPE / Norm kernels! Falling back to PyTorch implementation.")

    def apply_rotary_emb(query: torch.Tensor, key: torch.Tensor, freqs: torch.Tensor):
        def _apply_rotary_emb(hidden_states: torch.Tensor, freqs: torch.Tensor):
            x_rotated = torch.view_as_complex(hidden_states.to(torch.float64).unflatten(3, (-1, 2)))
            x_out = torch.view_as_real(x_rotated * freqs).flatten(3, 4)
            return x_out.type_as(hidden_states)

        query = _apply_rotary_emb(query, freqs)
        key = _apply_rotary_emb(key, freqs)
        return query, key

    ENABLE_FAST_KERNEL = False

    logger.info(f"{Color.red}Disable Fast CUDA and Triton Kernels{Color.reset}")

flex_attention = torch.compile(flex_attention, dynamic=False, mode="max-autotune-no-cudagraphs")
torch._dynamo.config.cache_size_limit = 192 * 3
torch._dynamo.config.accumulated_cache_size_limit = 192 * 3


class WanAttn_SVGAttn_Processor2_0:
    version = None
    context_length = 0
    num_frame = 0
    frame_size = 0

    first_layers_fp = 0
    first_times_fp = 0

    num_sampled_rows = 32
    attention_masks = None
    sparsity = 0

    block_mask = None
    temporal_mask_metadata = None

    def __init__(self, layer_idx):
        self.layer_idx = layer_idx
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError("WanAttnProcessor2_0 requires PyTorch 2.0. To use it, please upgrade PyTorch to 2.0.")

    @time_logging_decorator("Level 2 - qkv")
    def get_qkv(self, attn, hidden_states, encoder_hidden_states):
        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)
        return query, key, value

    @time_logging_decorator("Level 2 - qk_norm")
    def get_qk_norm(self, attn, query, key):
        if attn.norm_q is not None:
            if isinstance(attn.norm_q, torch.nn.RMSNorm) or isinstance(attn.norm_q, DiffusersRMSNorm):
                # query = attn.norm_q(query)
                query = triton_rmsnorm_forward(query, attn.norm_q.weight, attn.norm_q.eps)
            else:
                raise ValueError(f"Unsupported norm type: {type(attn.norm_q)}")

        if attn.norm_k is not None:
            if isinstance(attn.norm_k, torch.nn.RMSNorm) or isinstance(attn.norm_k, DiffusersRMSNorm):
                # key = attn.norm_k(key)
                key = triton_rmsnorm_forward(key, attn.norm_k.weight, attn.norm_k.eps)
            else:
                raise ValueError(f"Unsupported norm type: {type(attn.norm_k)}")
        return query, key

    @time_logging_decorator("Level 2 - transpose")
    def get_transpose_qkv(self, attn, query, key, value):
        query = query.unflatten(2, (attn.heads, -1)).transpose(1, 2).contiguous()
        key = key.unflatten(2, (attn.heads, -1)).transpose(1, 2).contiguous()
        value = value.unflatten(2, (attn.heads, -1)).transpose(1, 2).contiguous()
        return query, key, value

    @time_logging_decorator("Level 2 - rotary_emb")
    def get_rotary_emb(self, query, key, rotary_emb):

        if rotary_emb is not None:
            query, key = apply_rotary_emb(query, key, rotary_emb)

        return query, key

    @time_logging_decorator("Level 2 - output")
    def get_o(self, attn, query, hidden_states, hidden_states_img):
        hidden_states = hidden_states.transpose(1, 2).flatten(2, 3)
        hidden_states = hidden_states.type_as(query)

        if hidden_states_img is not None:
            hidden_states = hidden_states + hidden_states_img

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        return hidden_states

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[torch.Tensor] = None,
        timestep: Optional[int] = None,
    ) -> torch.Tensor:
        encoder_hidden_states_img = None
        if attn.add_k_proj is not None:
            encoder_hidden_states_img = encoder_hidden_states[:, :257]
            encoder_hidden_states = encoder_hidden_states[:, 257:]
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states

        query, key, value = self.get_qkv(attn, hidden_states, encoder_hidden_states)

        query, key = self.get_qk_norm(attn, query, key)

        query, key, value = self.get_transpose_qkv(attn, query, key, value)

        query, key = self.get_rotary_emb(query, key, rotary_emb)

        # I2V task
        hidden_states_img = None
        if encoder_hidden_states_img is not None:
            key_img = attn.add_k_proj(encoder_hidden_states_img)
            key_img = attn.norm_added_k(key_img)
            value_img = attn.add_v_proj(encoder_hidden_states_img)

            key_img = key_img.unflatten(2, (attn.heads, -1)).transpose(1, 2)
            value_img = value_img.unflatten(2, (attn.heads, -1)).transpose(1, 2)

            hidden_states_img = F.scaled_dot_product_attention(
                query, key_img, value_img, attn_mask=None, dropout_p=0.0, is_causal=False
            )
            hidden_states_img = hidden_states_img.transpose(1, 2).flatten(2, 3)
            hidden_states_img = hidden_states_img.type_as(query)

        # # ============================== Save QKV ==============================
        # save_flag = timestep[0] % 4 == 0 and self.layer_idx % 4 == 0
        # print(f"save_flag: {save_flag}, timestep: {timestep[0]}, layer_idx: {self.layer_idx}")
        # save_dir = f"assets/svg_tensors"
        # if save_flag:
        #     save_qkvx(query, key, value, hidden_states, save_dir, self.layer_idx, timestep[0].item())

        # ========================================================================
        if timestep is None:  # Cross Attention in Wan
            hidden_states = F.scaled_dot_product_attention(
                query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
            )
        else:  # The main attention
            hidden_states = self.attention_core_logic(query, key, value, timestep)
        # ========================================================================

        hidden_states = self.get_o(attn, query, hidden_states, hidden_states_img)

        return hidden_states

    @time_logging_decorator("Level 3 - sample mse")
    def sample_mse(self, query, key, value):
        assert len(self.attention_masks) == 2

        cfg, num_heads, seq_len, dim = query.size()
        num_sampled_rows = min(self.num_sampled_rows, seq_len)
        sampled_rows = torch.randint(low=0, high=self.sample_mse_max_row, size=(num_sampled_rows,))
        sampled_q = query[:, :, sampled_rows, :]
        sampled_qk_scores = torch.matmul(sampled_q, key.transpose(-2, -1)) / (dim**0.5)

        sampled_attn_weights = F.softmax(sampled_qk_scores, dim=-1)
        sampled_golden_hidden_states = torch.matmul(sampled_attn_weights, value)  # (1, seq_len, dim)

        sampled_mses = torch.zeros(len(self.attention_masks), cfg, num_heads, device=query.device, dtype=query.dtype)

        # Only have Tri-diagonal and Striped
        for mask_idx, attn_mask in enumerate(self.attention_masks):
            sampled_attention_mask = attn_mask[sampled_rows, :]
            sampled_attention_scores = sampled_qk_scores.masked_fill(sampled_attention_mask == 0, float("-inf"))
            sampled_attn_weights = F.softmax(sampled_attention_scores, dim=-1)
            sampled_hidden_states = torch.matmul(sampled_attn_weights, value)
            mse = torch.mean((sampled_hidden_states - sampled_golden_hidden_states) ** 2, dim=(2, 3))
            sampled_mses[mask_idx] = mse

        return sampled_mses

    @time_logging_decorator("Level 3 - sparse flex attention")
    def sparse_flex_attention(self, query, key, value, block_mask):
        return flex_attention(query, key, value, block_mask=block_mask)

    @time_logging_decorator("Level 3 - sparse flashinfer attention")
    def sparse_flashinfer_attention(self, query, key, value, temporal_mask_metadata):
        return flashinfer_sparse_attn_forward(query, key, value, temporal_mask_metadata)

    @time_logging_decorator("Level 3 - sparse head placement")
    def sparse_head_placement(
        self, query, key, value, query_out, key_out, value_out, best_mask_idx, context_length, num_frame, frame_size
    ):
        query_out, key_out, value_out = ref_wan_sparse_head_placement(
            query, key, value, best_mask_idx, context_length, num_frame, frame_size
        )
        return query_out, key_out, value_out

    @time_logging_decorator("Level 3 - fast sparse head placement")
    def fast_sparse_head_placement(
        self, query, key, value, query_out, key_out, value_out, best_mask_idx, context_length, num_frame, frame_size
    ):
        wan_sparse_head_placement(
            query, key, value, query_out, key_out, value_out, best_mask_idx, context_length, num_frame, frame_size
        )
        return query_out, key_out, value_out

    @time_logging_decorator("Level 3 - hidden states placement")
    def hidden_states_placement(
        self, hidden_states, output_hidden_states, best_mask_idx, context_length, num_frame, frame_size
    ):
        ref_wan_hidden_states_placement(
            hidden_states, output_hidden_states, best_mask_idx, context_length, num_frame, frame_size
        )

    @time_logging_decorator("Level 3 - fast hidden states placement")
    def fast_hidden_states_placement(
        self, hidden_states, output_hidden_states, best_mask_idx, context_length, num_frame, frame_size
    ):
        wan_hidden_states_placement(
            hidden_states, output_hidden_states, best_mask_idx, context_length, num_frame, frame_size
        )

    @time_logging_decorator("Level 3 - Dense Flash Attention")
    def flash_attention(self, query, key, value):
        output_hidden_states = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=False)
        return output_hidden_states

    @time_logging_decorator("Level 2 - attention core logic")
    def attention_core_logic(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        timestep,
    ):
        cfg, num_heads, seq_len, dim = query.size()

        context_length, num_frame, frame_size = self.context_length, self.num_frame, self.frame_size

        assert (
            seq_len == context_length + num_frame * frame_size
        ), f"Query Shape: {seq_len} is not equivalent to {context_length} + {num_frame} * {frame_size}"

        # Determine if we use Full Attention to calculate
        full_attention_flag = False

        if self.layer_idx < self.first_layers_fp:
            full_attention_flag = True
        if (timestep.item() if hasattr(timestep, 'item') else timestep) > self.first_times_fp:
            full_attention_flag = True

        if full_attention_flag:
            output_hidden_states = self.flash_attention(query, key, value)
            return output_hidden_states.reshape(cfg, num_heads, seq_len, dim)
        else:
            sampled_mses = self.sample_mse(query, key, value)
            best_mask_idx = torch.argmin(sampled_mses, dim=0)

            output_hidden_states = torch.zeros_like(query)
            query_out, key_out, value_out = torch.zeros_like(query), torch.zeros_like(key), torch.zeros_like(value)

            query_out, key_out, value_out = self.fast_sparse_head_placement(
                query, key, value, query_out, key_out, value_out, best_mask_idx, context_length, num_frame, frame_size
            )

            hidden_states = self.sparse_flex_attention(query_out, key_out, value_out, block_mask=self.block_mask)
            # hidden_states = self.sparse_flashinfer_attention(query_out, key_out, value_out, temporal_mask_metadata=self.temporal_mask_metadata)
            self.fast_hidden_states_placement(
                hidden_states, output_hidden_states, best_mask_idx, context_length, num_frame, frame_size
            )

            return output_hidden_states.reshape(cfg, num_heads, seq_len, dim)


def prepare_flexattention(
    cfg_size,
    num_head,
    head_dim,
    dtype,
    device,
    context_length,
    prompt_length,
    num_frame,
    frame_size,
    diag_width=1,
    multiplier=2,
):
    assert diag_width == multiplier, f"{diag_width} is not equivalent to {multiplier}"

    seq_len = context_length + num_frame * frame_size
    query, key, value = [
        torch.zeros((cfg_size, num_head, seq_len, head_dim), dtype=dtype, device=device) for _ in range(3)
    ]

    mask_mod = generate_temporal_head_mask_mod(context_length, prompt_length, num_frame, frame_size, mul=multiplier)
    block_mask = create_block_mask_cached(mask_mod, None, None, seq_len, seq_len, device=device, _compile=True)
    _ = flex_attention(query, key, value, block_mask=block_mask)

    return block_mask


def prepare_flashinfer_attention(
    cfg_size,
    num_head,
    head_dim,
    dtype,
    device,
    context_length,
    prompt_length,
    num_frame,
    frame_size,
    diag_width=1,
    multiplier=2,
):
    assert diag_width == multiplier, f"{diag_width} is not equivalent to {multiplier}"

    temporal_mask_metadata = gen_temporal_mask(num_frame, frame_size, multiplier)

    return temporal_mask_metadata


# ---- Semantic Aware Permutation Processor ----
class WanAttn_SAPAttn_Processor(WanAttn_SVGAttn_Processor2_0):
    num_layers = 0
    num_q_centroids = 0
    num_k_centroids = 0
    top_p_kmeans = 0
    min_kc_ratio = 0

    centroids_init = False
    q_centroids = None
    k_centroids = None

    kmeans_iter_init = 0
    kmeans_iter_step = 0
    zero_step_kmeans_init = False

    logging_file = None

    # ── Sparse Ulysses (multi-GPU sequence parallelism) ──
    use_sparse_ulysses: bool = False
    sparse_ulysses: SparseUlyssesSAPAttention = None
    sparse_ulysses_cp_group = None

    # ── Sparse Ulysses V2 (in-step two-phase head rebalancing) ──
    # Fully isolated from the legacy sparse_ulysses path above; enabled by a
    # separate CLI flag and never runs alongside it.
    use_sparse_ulysses_v2: bool = False
    sparse_ulysses_v2 = None
    sparse_ulysses_v2_cp_group = None

    # ── Sparse Ulysses Standard (non-balanced baseline) ──
    # Pure uniform Ulysses: H/P heads per rank, no load balancing.
    use_sparse_ulysses_standard: bool = False
    sparse_ulysses_standard = None
    sparse_ulysses_standard_cp_group = None

    # ── Sparse Ulysses V3 (unified Ulysses × Ring 2D parallelism) ──
    # Supports four modes: "ulysses_standard" | "ulysses_balanced" | "ring" | "hybrid".
    # Controlled by --sparse_ulysses_v3 CLI flag.  Mutually exclusive with V1/V2/Standard.
    use_sparse_ulysses_v3: bool = False
    sparse_ulysses_v3: SparseUlyssesV3Attention = None
    sparse_ulysses_v3_cp_group = None
    sparse_ulysses_v3_mode: str = "ulysses_balanced"  # "ulysses_standard" | "ulysses_balanced" | "ring" | "hybrid"
    sparse_ulysses_v3_ulysses_size: int = 1        # U (for hybrid mode)
    sparse_ulysses_v3_ring_size: int = 1            # R (for hybrid mode)
    sparse_ulysses_v3_attn_mode: str = "block_sparse"  # "block_sparse" | "ring_full"
    sparse_ulysses_v3_ring_method: str = "p2p_seq"  # "all_gather" | "p2p_seq" | "p2p_overlap"

    @time_logging_decorator("Level 3.7 - kmeans init")
    def kmeans_init(self, query, key, layer_idx):
        cfg, num_heads, seq_len, dim = query.size()
        qlabels, qcentroids, qcluster_sizes, qiter = batch_kmeans_Euclid(
            query.view(cfg * num_heads, seq_len, dim), n_clusters=self.num_q_centroids, max_iters=self.kmeans_iter_init
        )
        klabels, kcentroids, kcluster_sizes, kiter = batch_kmeans_Euclid(
            key.view(cfg * num_heads, seq_len, dim), n_clusters=self.num_k_centroids, max_iters=self.kmeans_iter_init
        )

        self.q_centroids = qcentroids
        self.k_centroids = kcentroids

        return qlabels, qcentroids, qcluster_sizes, qiter, klabels, kcentroids, kcluster_sizes, kiter

    @time_logging_decorator("Level 3.7 - kmeans step")
    def kmeans_step(self, query, key, layer_idx):
        cfg, num_heads, seq_len, dim = query.size()
        qlabels, qcentroids, qcluster_sizes, qiter = batch_kmeans_Euclid(
            query.view(cfg * num_heads, seq_len, dim),
            n_clusters=self.num_q_centroids,
            max_iters=self.kmeans_iter_step,
            init_centroids=self.q_centroids,
        )
        klabels, kcentroids, kcluster_sizes, kiter = batch_kmeans_Euclid(
            key.view(cfg * num_heads, seq_len, dim),
            n_clusters=self.num_k_centroids,
            max_iters=self.kmeans_iter_step,
            init_centroids=self.k_centroids,
        )

        self.q_centroids = qcentroids
        self.k_centroids = kcentroids

        return qlabels, qcentroids, qcluster_sizes, qiter, klabels, kcentroids, kcluster_sizes, kiter

    @time_logging_decorator("Level 3.5 - kmeans clustering")
    def kmeans_clustering(self, query, key, layer_idx):
        if not self.centroids_init:
            qlabels, qcentroids, qcluster_sizes, qiter, klabels, kcentroids, kcluster_sizes, kiter = self.kmeans_init(
                query, key, layer_idx
            )
            self.centroids_init = True
            print(f"Centroids initialized at layer {layer_idx}. Init step: {self.kmeans_iter_init}")
        else:
            qlabels, qcentroids, qcluster_sizes, qiter, klabels, kcentroids, kcluster_sizes, kiter = self.kmeans_step(
                query, key, layer_idx
            )

        return qlabels, qcentroids, qcluster_sizes, qiter, klabels, kcentroids, kcluster_sizes, kiter

    @time_logging_decorator("Level 3 - semantic aware permutation")
    def semantic_aware_permutation(self, query, key, value):
        cfg, num_heads, seq_len, dim = query.size()

        # 1. Kmeans clustering
        qlabels, qcentroids, qcluster_sizes, qiter, klabels, kcentroids, kcluster_sizes, kiter = self.kmeans_clustering(
            query, key, self.layer_idx
        )

        # 2. Identify dynamic map
        q_cluster_sizes = qcluster_sizes.view(cfg, num_heads, self.num_q_centroids)
        k_cluster_sizes = kcluster_sizes.view(cfg, num_heads, self.num_k_centroids)

        dynamic_map = identify_dynamic_map(
            qcentroids.view(cfg, num_heads, self.num_q_centroids, dim),
            kcentroids.view(cfg, num_heads, self.num_k_centroids, dim),
            q_cluster_sizes,
            k_cluster_sizes,
            self.top_p_kmeans,
            self.min_kc_ratio,
        )

        # 3. Permute the query, key, value
        q_permuted, q_sorted_indices = permute_tensor_by_labels_triton(query, qlabels, dim=2)
        k_permuted, k_sorted_indices = permute_tensor_by_labels_triton(key, klabels, dim=2)
        v_permuted, v_sorted_indices = permute_tensor_by_labels_triton(
            value, klabels, dim=2, sorted_indices=k_sorted_indices
        )

        return q_permuted, k_permuted, v_permuted, dynamic_map, q_cluster_sizes, k_cluster_sizes, q_sorted_indices

    @time_logging_decorator("Level 3 - Dense Flashinfer Attention")
    def flashinfer_attention(self, query, key, value):

        cfg, num_heads, seq_len, dim = query.size()

        query = query.flatten(0, 1).permute(1, 0, 2)
        key = key.flatten(0, 1).permute(1, 0, 2)
        value = value.flatten(0, 1).permute(1, 0, 2)

        o, o_lse = flashinfer.single_prefill_with_kv_cache(
            query,
            key,
            value,
            causal=False,
            return_lse=True,
        )

        o = o.permute(1, 0, 2).reshape(cfg, num_heads, seq_len, dim)

        return o

    # ── Sparse Ulysses (multi-GPU) attention ──────────────────────────
    @time_logging_decorator("Level 2 - sparse ulysses attention")
    def _sparse_ulysses_sap_attention(self, query, key, value, timestep):
        """
        Sparse Ulysses SAP attention with load-balanced head allocation.
        """
        su = self.sparse_ulysses
        if self.layer_idx == 0:
            logger.info(f"[Sparse-Ulysses] Layer 0 called, query device={query.device}, "
                        f"su={su is not None}, step={su.step_count if su else 'N/A'}")

        # --- Adapter: K-Means step ---
        def kmeans_adapter(q_full, k_full, layer_idx, init_centroids=None):
            """Bridge to batch_kmeans_Euclid with centroid caching.

            When init_centroids is provided (cached from a previous step),
            use kmeans_iter_step (few iterations, warm start).  Otherwise
            cold-start with kmeans_iter_init.  Matches V2's logic.
            """
            cfg, H_loc, S, dim = q_full.shape

            init_qc_kw = None
            init_kc_kw = None
            if init_centroids is not None:
                init_qc_kw, init_kc_kw = init_centroids
                if init_qc_kw is not None:
                    init_qc_kw = init_qc_kw.reshape(cfg * H_loc, self.num_q_centroids, dim)
                if init_kc_kw is not None:
                    init_kc_kw = init_kc_kw.reshape(cfg * H_loc, self.num_k_centroids, dim)
                n_iters = self.kmeans_iter_step  # warm start
            else:
                n_iters = self.kmeans_iter_init  # cold start

            qlabels, qcentroids, qcluster_sizes, qiter = batch_kmeans_Euclid(
                q_full.view(cfg * H_loc, S, dim),
                n_clusters=self.num_q_centroids,
                max_iters=n_iters,
                init_centroids=init_qc_kw,
            )
            klabels, kcentroids, kcluster_sizes, kiter = batch_kmeans_Euclid(
                k_full.view(cfg * H_loc, S, dim),
                n_clusters=self.num_k_centroids,
                max_iters=n_iters,
                init_centroids=init_kc_kw,
            )

            return qlabels, qcentroids, qcluster_sizes, qiter, \
                   klabels, kcentroids, kcluster_sizes, kiter

        # --- Adapter: Dynamic map ---
        def identify_map_adapter(qc_v, kc_v, qc_sz, kc_sz, p, min_kc):
            return identify_dynamic_map(qc_v, kc_v, qc_sz, kc_sz, p, min_kc)

        # --- Adapter: Block-sparse attention ---
        def block_sparse_adapter(q_p, k_p, v_p, dmap, qc_sz, kc_sz, **kw):
            return dynamic_block_sparse_fwd_flashinfer(
                q_p, k_p, v_p, dmap, qc_sz, kc_sz, **kw
            )

        # --- Adapter: Permute ---
        def permute_adapter(tensor, labels, dim, **kw):
            return permute_tensor_by_labels_triton(tensor, labels, dim, **kw)

        # --- Adapter: Inverse permute ---
        def inv_permute_adapter(tensor, sorted_indices, dim):
            return apply_inverse_permutation_triton(tensor, sorted_indices, dim)

        output, timing = su.forward(
            query, key, value, self.layer_idx, timestep,
            kmeans_step_fn=kmeans_adapter,
            identify_map_fn=identify_map_adapter,
            block_sparse_fn=block_sparse_adapter,
            permute_fn=permute_adapter,
            inv_permute_fn=inv_permute_adapter,
            is_ear=False,
            is_full_attention=False,
        )
        # Ensure output stays on the correct device
        if output.device != query.device:
            logger.warning(
                f"[Sparse-Ulysses] Layer {self.layer_idx}: output device {output.device} "
                f"!= query device {query.device}, fixing..."
            )
            output = output.to(query.device)
        return output, timing

    # ── Sparse Ulysses V2 (in-step two-phase) attention ───────────────
    @time_logging_decorator("Level 2 - sparse ulysses v2 attention")
    def _sparse_ulysses_v2_attention(self, query, key, value, timestep, is_ear=False):
        """In-step two-phase rebalanced sparse Ulysses (isolated from legacy path)."""
        su = self.sparse_ulysses_v2

        from ...kmeans_utils import (
            batch_kmeans_Euclid,
            identify_dynamic_map,
            dynamic_block_sparse_fwd_flashinfer,
            dynamic_block_sparse_prune_fwd_flashinfer,
            scatter_mean_fused,
        )
        from ...kernels.triton.permute import (
            apply_inverse_permutation_triton,
            permute_tensor_by_labels_triton,
        )

        def kmeans_adapter(q_full, k_full, layer_idx, init_centroids=None):
            cfg, H_loc, S, dim = q_full.shape
            # V2 recomputes K-Means from scratch every layer in the uniform
            # (probe) layout and never caches centroids across steps/layers.
            # When init_centroids is provided (warm start), use the cheaper
            # kmeans_iter_step budget; otherwise cold-start with kmeans_iter_init.
            if init_centroids is not None:
                init_qc, init_kc = init_centroids
                n_iters = self.kmeans_iter_step if self.kmeans_iter_step > 0 else 2
                init_qc = init_qc.reshape(cfg * H_loc, self.num_q_centroids, dim)
                init_kc = init_kc.reshape(cfg * H_loc, self.num_k_centroids, dim)
            else:
                init_qc, init_kc = None, None
                n_iters = self.kmeans_iter_init if self.kmeans_iter_init > 0 else self.kmeans_iter_step
            qlabels, qcentroids, qcluster_sizes, qiter = batch_kmeans_Euclid(
                q_full.view(cfg * H_loc, S, dim),
                n_clusters=self.num_q_centroids,
                max_iters=n_iters,
                init_centroids=init_qc,
            )
            klabels, kcentroids, kcluster_sizes, kiter = batch_kmeans_Euclid(
                k_full.view(cfg * H_loc, S, dim),
                n_clusters=self.num_k_centroids,
                max_iters=n_iters,
                init_centroids=init_kc,
            )
            return qlabels, qcentroids, qcluster_sizes, qiter, \
                   klabels, kcentroids, kcluster_sizes, kiter

        def identify_map_adapter(qc_v, kc_v, qc_sz, kc_sz, p, min_kc):
            return identify_dynamic_map(qc_v, kc_v, qc_sz, kc_sz, p, min_kc)

        def block_sparse_adapter(*a, **kw):
            if is_ear:
                return dynamic_block_sparse_prune_fwd_flashinfer(*a, **kw)
            return dynamic_block_sparse_fwd_flashinfer(*a, **kw)

        def permute_adapter(tensor, labels, dim, **kw):
            return permute_tensor_by_labels_triton(tensor, labels, dim, **kw)

        def inv_permute_adapter(tensor, sorted_indices, dim):
            return apply_inverse_permutation_triton(tensor, sorted_indices, dim)

        output, timing = su.forward(
            query, key, value, self.layer_idx, timestep,
            kmeans_step_fn=kmeans_adapter,
            identify_map_fn=identify_map_adapter,
            block_sparse_fn=block_sparse_adapter,
            permute_fn=permute_adapter,
            inv_permute_fn=inv_permute_adapter,
            scatter_mean_fn=scatter_mean_fused,
            is_ear=is_ear,
            is_full_attention=False,
        )
        if output.device != query.device:
            output = output.to(query.device)
        return output, timing

    # ── Sparse Ulysses Standard (non-balanced baseline) attention ─────
    @time_logging_decorator("Level 2 - sparse ulysses standard attention")
    def _sparse_ulysses_standard_attention(self, query, key, value, timestep, is_ear=False):
        """Standard (non-balanced) sparse Ulysses — uniform H/P heads per rank."""
        su = self.sparse_ulysses_standard

        from ...kmeans_utils import (
            batch_kmeans_Euclid,
            identify_dynamic_map,
            dynamic_block_sparse_fwd_flashinfer,
            dynamic_block_sparse_prune_fwd_flashinfer,
            scatter_mean_fused,
        )
        from ...kernels.triton.permute import (
            apply_inverse_permutation_triton,
            permute_tensor_by_labels_triton,
        )

        def kmeans_adapter(q_full, k_full, layer_idx, init_centroids=None):
            cfg, H_loc, S, dim = q_full.shape
            # Standard Ulysses: warm-start from cached centroids when available
            # (same logic as V2 adapter).
            if init_centroids is not None:
                init_qc, init_kc = init_centroids
                n_iters = self.kmeans_iter_step if self.kmeans_iter_step > 0 else 2
                init_qc = init_qc.reshape(cfg * H_loc, self.num_q_centroids, dim)
                init_kc = init_kc.reshape(cfg * H_loc, self.num_k_centroids, dim)
            else:
                init_qc, init_kc = None, None
                n_iters = self.kmeans_iter_init if self.kmeans_iter_init > 0 else self.kmeans_iter_step
            qlabels, qcentroids, qcluster_sizes, qiter = batch_kmeans_Euclid(
                q_full.view(cfg * H_loc, S, dim),
                n_clusters=self.num_q_centroids,
                max_iters=n_iters,
                init_centroids=init_qc,
            )
            klabels, kcentroids, kcluster_sizes, kiter = batch_kmeans_Euclid(
                k_full.view(cfg * H_loc, S, dim),
                n_clusters=self.num_k_centroids,
                max_iters=n_iters,
                init_centroids=init_kc,
            )
            return qlabels, qcentroids, qcluster_sizes, qiter, \
                   klabels, kcentroids, kcluster_sizes, kiter

        def identify_map_adapter(qc_v, kc_v, qc_sz, kc_sz, p, min_kc):
            return identify_dynamic_map(qc_v, kc_v, qc_sz, kc_sz, p, min_kc)

        def block_sparse_adapter(*a, **kw):
            if is_ear:
                return dynamic_block_sparse_prune_fwd_flashinfer(*a, **kw)
            return dynamic_block_sparse_fwd_flashinfer(*a, **kw)

        def permute_adapter(tensor, labels, dim, **kw):
            return permute_tensor_by_labels_triton(tensor, labels, dim, **kw)

        def inv_permute_adapter(tensor, sorted_indices, dim):
            return apply_inverse_permutation_triton(tensor, sorted_indices, dim)

        output, timing = su.forward(
            query, key, value, self.layer_idx, timestep,
            kmeans_step_fn=kmeans_adapter,
            identify_map_fn=identify_map_adapter,
            block_sparse_fn=block_sparse_adapter,
            permute_fn=permute_adapter,
            inv_permute_fn=inv_permute_adapter,
            scatter_mean_fn=scatter_mean_fused,
            is_ear=is_ear,
            is_full_attention=False,
        )
        if output.device != query.device:
            output = output.to(query.device)
        return output, timing

    # ── Sparse Ulysses V3 (unified Ulysses × Ring 2D) attention ─────────
    @time_logging_decorator("Level 2 - sparse ulysses v3 attention")
    def _sparse_ulysses_v3_attention(self, query, key, value, timestep, is_ear=False, gather_output=True):
        """Unified three-mode sparse Ulysses V3 (supports ring/hybrid/ulysses).

        When ``gather_output=False`` and mode is ``"ring"``, the final
        all_gather is skipped — consecutive ring layers save one collective.
        """
        su = self.sparse_ulysses_v3

        from ...kmeans_utils import (
            batch_kmeans_Euclid,
            batch_kmeans_euclid_sp,
            identify_dynamic_map,
            dynamic_block_sparse_fwd_flashinfer,
            dynamic_block_sparse_prune_fwd_flashinfer,
            scatter_mean_fused,
        )
        from ...kernels.triton.permute import (
            apply_inverse_permutation_triton,
            permute_tensor_by_labels_triton,
        )

        def kmeans_adapter(q_full, k_full, layer_idx, init_centroids=None):
            """K-Means adapter for V3.

            In ring/hybrid modes, K-Means is run directly via batch_kmeans_euclid_sp
            inside V3's forward (not through this adapter).  This adapter is only
            called in ulysses mode, same as V2.
            """
            cfg, H_loc, S, dim = q_full.shape
            if init_centroids is not None:
                init_qc, init_kc = init_centroids
                n_iters = self.kmeans_iter_step if self.kmeans_iter_step > 0 else 2
                init_qc = init_qc.reshape(cfg * H_loc, self.num_q_centroids, dim)
                init_kc = init_kc.reshape(cfg * H_loc, self.num_k_centroids, dim)
            else:
                init_qc, init_kc = None, None
                n_iters = self.kmeans_iter_init if self.kmeans_iter_init > 0 else self.kmeans_iter_step
            qlabels, qcentroids, qcluster_sizes, qiter = batch_kmeans_Euclid(
                q_full.view(cfg * H_loc, S, dim),
                n_clusters=self.num_q_centroids,
                max_iters=n_iters,
                init_centroids=init_qc,
            )
            klabels, kcentroids, kcluster_sizes, kiter = batch_kmeans_Euclid(
                k_full.view(cfg * H_loc, S, dim),
                n_clusters=self.num_k_centroids,
                max_iters=n_iters,
                init_centroids=init_kc,
            )
            return qlabels, qcentroids, qcluster_sizes, qiter, \
                   klabels, kcentroids, kcluster_sizes, kiter

        def identify_map_adapter(qc_v, kc_v, qc_sz, kc_sz, p, min_kc):
            return identify_dynamic_map(qc_v, kc_v, qc_sz, kc_sz, p, min_kc)

        def block_sparse_adapter(*a, **kw):
            if is_ear:
                return dynamic_block_sparse_prune_fwd_flashinfer(*a, **kw)
            return dynamic_block_sparse_fwd_flashinfer(*a, **kw)

        def permute_adapter(tensor, labels, dim, **kw):
            return permute_tensor_by_labels_triton(tensor, labels, dim, **kw)

        def inv_permute_adapter(tensor, sorted_indices, dim):
            return apply_inverse_permutation_triton(tensor, sorted_indices, dim)

        output, timing = su.forward(
            query, key, value, self.layer_idx, timestep,
            kmeans_step_fn=kmeans_adapter,
            identify_map_fn=identify_map_adapter,
            block_sparse_fn=block_sparse_adapter,
            permute_fn=permute_adapter,
            inv_permute_fn=inv_permute_adapter,
            scatter_mean_fn=scatter_mean_fused,
            is_ear=is_ear,
            is_full_attention=False,
            gather_output=gather_output,
        )
        if output.device != query.device:
            output = output.to(query.device)
        return output, timing

    # ── Original attention_core_logic (with sparse Ulysses branch) ────
    def attention_core_logic(self, query, key, value, timestep):
        cfg, num_heads, seq_len, dim = query.size()

        _use_v3 = getattr(self, 'use_sparse_ulysses_v3', False) and self.sparse_ulysses_v3 is not None
        _use_v2 = getattr(self, 'use_sparse_ulysses_v2', False) and self.sparse_ulysses_v2 is not None
        _use_su = getattr(self, 'use_sparse_ulysses', False) and self.sparse_ulysses is not None
        _use_standard = getattr(self, 'use_sparse_ulysses_standard', False) and self.sparse_ulysses_standard is not None

        context_length, num_frame, frame_size = self.context_length, self.num_frame, self.frame_size

        assert (
            seq_len == context_length + num_frame * frame_size
        ), f"Query Shape: {seq_len} is not equivalent to {context_length} + {num_frame} * {frame_size}"

        # Determine if we use Full Attention to calculate
        full_attention_flag = False

        if self.layer_idx < self.first_layers_fp:
            full_attention_flag = True
        if (timestep.item() if hasattr(timestep, 'item') else timestep) > self.first_times_fp:
            full_attention_flag = True

        # ── Full attention: warm up centroids for sparse phase ─────
        if full_attention_flag:
            # V2/V3 centroid warmup: seed cache during dense phase so the first
            # sparse step can warm-start K-Means (cheap) instead of cold-start.
            if _use_v3 and self.zero_step_kmeans_init:
                self.sparse_ulysses_v3.warmup_centroids(query, key, self.layer_idx)
            elif _use_v2 and self.zero_step_kmeans_init:
                self.sparse_ulysses_v2.warmup_centroids(query, key, self.layer_idx)
            elif (not _use_v3) and (not _use_v2) and (not _use_su) and (not _use_standard) and self.zero_step_kmeans_init:
                video_length = self.num_frame * self.frame_size
                query_video = query[:, :, :video_length, :].contiguous()
                key_video = key[:, :, :video_length, :].contiguous()
                self.kmeans_clustering(query_video, key_video, self.layer_idx)

            output_hidden_states = self.flash_attention(query, key, value)
            return output_hidden_states.reshape(cfg, num_heads, seq_len, dim)

        # ── Sparse attention path ──────────────────────────────────
        # V3: unified Ulysses × Ring 2D parallelism
        if _use_v3:
            result, _ = self._sparse_ulysses_v3_attention(query, key, value, timestep, is_ear=False)
            return result.reshape(cfg, num_heads, seq_len, dim)

        # V2: in-step two-phase rebalanced sparse Ulysses
        if _use_v2:
            result, _ = self._sparse_ulysses_v2_attention(query, key, value, timestep, is_ear=False)
            return result.reshape(cfg, num_heads, seq_len, dim)

        # Standard: non-balanced baseline sparse Ulysses
        if _use_standard:
            result, _ = self._sparse_ulysses_standard_attention(query, key, value, timestep, is_ear=False)
            return result.reshape(cfg, num_heads, seq_len, dim)

        # V1: cross-step cached sparse Ulysses
        if _use_su:
            result, timing = self._sparse_ulysses_sap_attention(query, key, value, timestep)
            return result.reshape(cfg, num_heads, seq_len, dim)

        # Original SAP (single-GPU) sparse path
        assert cfg == 1, "Batch size must be 1 for kmeans block sparse attention"

        q_perm, k_perm, v_perm, dyn_map, qc_sz_s, kc_sz_s, q_sorted_indices = self.semantic_aware_permutation(
            query, key, value
        )

        output_permuted = dynamic_block_sparse_fwd_flashinfer(
            q_perm, k_perm, v_perm, dyn_map, qc_sz_s, kc_sz_s, is_cpu=False
        )

        attn_output = apply_inverse_permutation_triton(output_permuted, q_sorted_indices, dim=2)

        # Save time, layer, density information to logging file
        if self.logging_file is not None:
            with time_logging_decorator("Level 3 - density calculation and logging"):
                # 4. Calculate density
                densities = density_calculation(dyn_map, qc_sz_s, kc_sz_s)

                avg_density = densities.mean().item()
                log_entry = {
                    "timestep": timestep.item() if hasattr(timestep, 'item') else timestep,
                    "layer": self.layer_idx,
                    "avg_density": avg_density,
                    "density": densities.tolist(),
                }

                with open(self.logging_file, "a") as f:
                    f.write(json.dumps(log_entry) + "\n")

        return attn_output.reshape(cfg, num_heads, seq_len, dim)

class WanAttn_EARAttn_Processor(WanAttn_SAPAttn_Processor):
    min_k_ratio = 1

    # ── Sparse Ulysses EAR override ─────────────────────────────────
    @time_logging_decorator("Level 2 - sparse ulysses EAR attention")
    def _sparse_ulysses_sap_attention(self, query, key, value, timestep):
        """
        Sparse Ulysses EAR attention overload — uses EAR-specific:
          - scatter_mean_fused for V centroids
          - identify_dynamic_map_estimated (error-aware routing)
          - dynamic_block_sparse_prune_fwd_flashinfer (centroid compensation)
        """
        su = self.sparse_ulysses

        def kmeans_adapter(q_full, k_full, layer_idx, init_centroids=None):
            cfg, H_loc, S, dim = q_full.shape
            init_qc_kw = None
            init_kc_kw = None
            if init_centroids is not None:
                init_qc_kw, init_kc_kw = init_centroids
                if init_qc_kw is not None:
                    init_qc_kw = init_qc_kw.reshape(cfg * H_loc, self.num_q_centroids, dim)
                if init_kc_kw is not None:
                    init_kc_kw = init_kc_kw.reshape(cfg * H_loc, self.num_k_centroids, dim)

            qlabels, qcentroids, qcluster_sizes, qiter = batch_kmeans_Euclid(
                q_full.view(cfg * H_loc, S, dim),
                n_clusters=self.num_q_centroids,
                max_iters=self.kmeans_iter_step,
                init_centroids=init_qc_kw,
            )
            klabels, kcentroids, kcluster_sizes, kiter = batch_kmeans_Euclid(
                k_full.view(cfg * H_loc, S, dim),
                n_clusters=self.num_k_centroids,
                max_iters=self.kmeans_iter_step,
                init_centroids=init_kc_kw,
            )
            return qlabels, qcentroids, qcluster_sizes, qiter, \
                   klabels, kcentroids, kcluster_sizes, kiter

        def identify_map_adapter(qc_v, kc_v, qc_sz, kc_sz, p, min_kc):
            # EAR doesn't use this; handled in sparse_ulysses.forward is_ear=True
            return identify_dynamic_map(qc_v, kc_v, qc_sz, kc_sz, p, min_kc)

        def block_sparse_adapter(q_p, k_p, v_p, kcentroids, vcentroids,
                                 est_map, qc_sz, kc_sz, **kw):
            return dynamic_block_sparse_prune_fwd_flashinfer(
                q_p, k_p, v_p, kcentroids, vcentroids,
                est_map, qc_sz, kc_sz, **kw
            )

        def permute_adapter(tensor, labels, dim, **kw):
            return permute_tensor_by_labels_triton(tensor, labels, dim, **kw)

        def inv_permute_adapter(tensor, sorted_indices, dim):
            return apply_inverse_permutation_triton(tensor, sorted_indices, dim)

        output, timing = su.forward(
            query, key, value, self.layer_idx, timestep,
            kmeans_step_fn=kmeans_adapter,
            identify_map_fn=identify_map_adapter,
            block_sparse_fn=block_sparse_adapter,
            permute_fn=permute_adapter,
            inv_permute_fn=inv_permute_adapter,
            scatter_mean_fn=scatter_mean_fused,
            is_ear=True,
            is_full_attention=False,
        )
        if output.device != query.device:
            output = output.to(query.device)
        return output, timing
    # ────────────────────────────────────────────────────────────────
    @time_logging_decorator("Level 3 - semantic aware permutation")
    def semantic_aware_permutation(self, query, key, value):
        cfg, num_heads, seq_len, dim = query.size()

        # 1. Kmeans clustering
        qlabels, qcentroids, qcluster_sizes, _, klabels, kcentroids, kcluster_sizes, _ = self.kmeans_clustering(
            query, key, self.layer_idx
        )
        # 2. Identify dynamic map
        q_cluster_sizes = qcluster_sizes.view(cfg, num_heads, self.num_q_centroids)
        k_cluster_sizes = kcluster_sizes.view(cfg, num_heads, self.num_k_centroids)
        # 3. Permute the query, key, value
        q_permuted, q_sorted_indices = permute_tensor_by_labels_triton(query, qlabels, dim=2)
        k_permuted, k_sorted_indices = permute_tensor_by_labels_triton(key, klabels, dim=2)
        v_permuted, _ = permute_tensor_by_labels_triton(
            value, klabels, dim=2, sorted_indices=k_sorted_indices
        )
        vcentroids = scatter_mean_fused(v_permuted.view(cfg, num_heads, seq_len, dim), k_cluster_sizes.view(cfg, num_heads, self.num_k_centroids))

        return q_permuted, k_permuted, v_permuted, None, None, q_cluster_sizes, k_cluster_sizes, q_sorted_indices, \
               qcentroids.view(cfg, num_heads, self.num_q_centroids, dim), kcentroids.view(cfg, num_heads, self.num_k_centroids, dim), vcentroids.view(cfg, num_heads, self.num_k_centroids, dim)

    @time_logging_decorator("Level 2 - attention core logic")
    def attention_core_logic(self, query, key, value, timestep):
        cfg, num_heads, seq_len, dim = query.size()

        _use_v3 = getattr(self, 'use_sparse_ulysses_v3', False) and self.sparse_ulysses_v3 is not None
        _use_v2 = getattr(self, 'use_sparse_ulysses_v2', False) and self.sparse_ulysses_v2 is not None
        _use_su = getattr(self, 'use_sparse_ulysses', False) and self.sparse_ulysses is not None
        _use_standard = getattr(self, 'use_sparse_ulysses_standard', False) and self.sparse_ulysses_standard is not None

        context_length, num_frame, frame_size = self.context_length, self.num_frame, self.frame_size

        assert (
            seq_len == context_length + num_frame * frame_size
        ), f"Query Shape: {seq_len} is not equivalent to {context_length} + {num_frame} * {frame_size}"

        # Determine if we use Full Attention to calculate
        full_attention_flag = False

        if self.layer_idx < self.first_layers_fp:
            full_attention_flag = True
        if (timestep.item() if hasattr(timestep, 'item') else timestep) > self.first_times_fp:
            full_attention_flag = True

        # ── Full attention: warm up centroids for sparse phase ─────
        if full_attention_flag:
            # V2/V3 centroid warmup: seed cache during dense phase so the first
            # sparse step can warm-start K-Means (cheap) instead of cold-start.
            if _use_v3 and self.zero_step_kmeans_init:
                self.sparse_ulysses_v3.warmup_centroids(query, key, self.layer_idx)
            elif _use_v2 and self.zero_step_kmeans_init:
                self.sparse_ulysses_v2.warmup_centroids(query, key, self.layer_idx)
            elif (not _use_v3) and (not _use_v2) and (not _use_su) and (not _use_standard) and self.zero_step_kmeans_init:
                video_length = self.num_frame * self.frame_size
                query_video = query[:, :, :video_length, :].contiguous()
                key_video = key[:, :, :video_length, :].contiguous()
                self.kmeans_clustering(query_video, key_video, self.layer_idx)

            output_hidden_states = self.flash_attention(query, key, value)
            return output_hidden_states.reshape(cfg, num_heads, seq_len, dim)

        # ── Sparse attention path ──────────────────────────────────
        # V3: unified Ulysses × Ring 2D parallelism (EAR variant)
        if _use_v3:
            result, _ = self._sparse_ulysses_v3_attention(query, key, value, timestep, is_ear=True)
            return result.reshape(cfg, num_heads, seq_len, dim)

        # V2: in-step two-phase rebalanced sparse Ulysses (EAR variant)
        if _use_v2:
            result, _ = self._sparse_ulysses_v2_attention(query, key, value, timestep, is_ear=True)
            return result.reshape(cfg, num_heads, seq_len, dim)

        # Standard: non-balanced baseline sparse Ulysses (EAR variant)
        if _use_standard:
            result, _ = self._sparse_ulysses_standard_attention(query, key, value, timestep, is_ear=True)
            return result.reshape(cfg, num_heads, seq_len, dim)

        # Legacy sparse Ulysses EAR branch
        if _use_su:
            result, timing = self._sparse_ulysses_sap_attention(query, key, value, timestep)
            return result.reshape(cfg, num_heads, seq_len, dim)

        # Original EAR (single-GPU) sparse path
        assert cfg == 1, "Batch size must be 1 for kmeans block sparse attention"

        q_perm, k_perm, v_perm, _, _, qc_sz_s, kc_sz_s, q_sorted_indices, qcentroids, kcentroids, vcentroids = self.semantic_aware_permutation(
            query, key, value
        )

        estimate_map = identify_dynamic_map_estimated(
            q_perm, k_perm, v_perm, qc_sz_s, kc_sz_s,
            qcentroids, kcentroids, vcentroids,
            top_p=self.top_p_kmeans, gamma=1, min_kc_ratio=0.05
        ).contiguous()

        output_permuted = dynamic_block_sparse_prune_fwd_flashinfer(
            q_perm, k_perm, v_perm, kcentroids, vcentroids,
            estimate_map, qc_sz_s, kc_sz_s, is_cpu=False
        )

        attn_output = apply_inverse_permutation_triton(output_permuted, q_sorted_indices, dim=2)

        if self.logging_file is not None:
            log_entry = {
                "timestep": timestep.item() if hasattr(timestep, 'item') else timestep,
                "layer": self.layer_idx,
                "avg_density": density_calculation(estimate_map, qc_sz_s, kc_sz_s).mean().item(),
            }

            with open(self.logging_file, "a") as f:
                f.write(json.dumps(log_entry) + "\n")

        return attn_output.reshape(cfg, num_heads, seq_len, dim)
