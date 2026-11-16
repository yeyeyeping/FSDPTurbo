# Copyright (c) 2023 DeepSeek
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
# FSDPTurbo modifications are covered by the repository's Apache-2.0 license.
#
# Adapted from DeepSeek-V4.1-Flash inference/model.py, revision
# dba1be0a40aa45a94ad051997016db3960a90277. The upstream portions retain
# the following license:
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Configuration fields for the DeepSeek-V4.1 reference architecture."""

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class LongSequenceChunkingPlan:
    """Per-model chunk sizes for DeepSeek training. Zero disables optional tiles."""

    enable_stream_indexer: bool = True
    max_dense_index_elements: int = 1 << 27
    index_query_tile: int = 256
    index_key_tile: int = 8192
    candidate_query_tile: int = 16
    attention_query_tile: int = 256
    shared_expert_chunk_size: int = 2048
    mhc_pre_sequence_tile_size: int = 2048

    def __post_init__(self) -> None:
        if not isinstance(self.enable_stream_indexer, bool):
            raise ValueError("enable_stream_indexer must be a boolean")
        for name in (
            "max_dense_index_elements",
            "index_query_tile",
            "index_key_tile",
            "candidate_query_tile",
            "attention_query_tile",
            "shared_expert_chunk_size",
            "mhc_pre_sequence_tile_size",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if (
            self.enable_stream_indexer
            and min(self.index_query_tile, self.index_key_tile, self.candidate_query_tile) == 0
        ):
            raise ValueError("stream indexer tile sizes must be positive")


@dataclass
class ModelArgs:
    """Field names are exactly the config JSON keys. The defaults are a small model that
    tests can instantiate, not the released shapes -- though the scale-independent
    values (norm_eps, score_func, hc_*, engram_*) do match it.
    """

    # runtime limits rather than model shape: they size the KV caches
    max_batch_size: int = 4
    max_seq_len: int = 4096
    temperature: float = 1
    dtype: Literal["bf16"] = "bf16"
    expert_dtype: None = None
    vocab_size: int = 129280
    dim: int = 1024
    moe_inter_dim: int = 1024
    n_layers: int = 5
    n_mtp_layers: int = 1  # extra draft layers appended after the backbone, indices n_layers..
    n_heads: int = 16
    # moe
    n_routed_experts: int = 8
    n_shared_experts: int = 1
    enable_shared_expert_overlap: bool = False
    n_activated_experts: int = 2
    score_func: Literal["softmax", "sigmoid", "sqrtsoftplus"] = "sqrtsoftplus"
    gate_temp: float = 1.0
    norm_topk_prob: bool = True
    route_scale: float = 1.0
    swiglu_limit: float = 0.0
    # attention: latent q/kv projections, plus a LoRA-factorised output projection over o_groups
    q_lora_rank: int = 256
    head_dim: int = 128
    rope_head_dim: int = 32
    norm_eps: float = 1e-20
    o_groups: int = 8
    o_lora_rank: int = 256
    # sparse attention: every layer attends over a sliding window, and may add compressed KV on top
    window_size: int = 128
    # one entry per layer, MTP layers included: 0 = sliding window only, r = KV compressed r-to-1
    compress_ratios: tuple[int, ...] = (0, 2, 2, 1, 1, 0)
    # layers sharing a ratio also share one compressed KV and one indexer, produced by the first
    kv_source_layers: tuple[int, ...] = (1, 3)
    index_source_layers: tuple[int, ...] = (1, 3)
    # rope, with YaRN extrapolation when original_seq_len > 0. Compressed KV rotates at its own
    # theta because one latent stands for compress_ratio tokens, so its positions are further apart.
    compress_rope_theta: float = 40000.0
    original_seq_len: int = 0
    rope_theta: float = 10000.0
    rope_factor: float = 40
    beta_fast: int = 32
    beta_slow: int = 1
    # the indexer: a small extra attention that scores compressed positions, so each query can keep
    # just `index_topk` of them. Names match DeepSeek-V3.2-Exp, where this mechanism first appeared.
    index_n_heads: int = 16
    index_head_dim: int = 64
    index_topk: int = 64
    # Dispatch attention to CANN SparseFlashMla/SparseFlashMlaGrad on NPU.
    use_sparse_flash_attn: bool = False
    # Enable the fused indexer on Ascend950DT. The 910B/910C/910_93
    # candidate implementation is reserved for future development.
    use_fused_lightning_indexer: bool = False
    use_fused_lightning_indexer_loss: bool = False
    indexer_loss_coeff: float = 0.0
    # Use the training-capable CANN Compressor/CompressorGrad operators.
    use_fused_compressor: bool = False
    # Fuse MHC projection/Sinkhorn/premix and post residual mixing on NPU.
    use_fused_mhc: bool = False
    # Optional per-operator TileKernels backends; missing switches are disabled.
    tilekernels: dict[str, bool] = field(default_factory=dict)
    use_fused_clipped_swiglu: bool = False
    use_triton_inplace_rope: bool = False
    use_deepgemm_wo_a: bool = False
    # Use CANN FlashAttentionScore/FlashAttentionScoreGrad in the vision tower.
    use_fused_vision_flash_attn: bool = False
    # Pack images into one TND FlashAttentionScore call per vision block.
    use_tnd_vision_flash_attn: bool = False
    # Use CANN InplacePartialRotaryMul/Grad for the large per-layer q/o RoPE.
    use_fused_partial_rotary: bool = False
    # Select reference, PyPTO-Pro or TileKernels Engram gating.
    engram_gate_impl: Literal["eager", "pypto", "tilekernels"] = "eager"
    lightning_indexer_page_size: int = 128
    # candidate pre-filtering: candidate_source_layer < 0 turns it off and the other two are unused
    candidate_source_layer: int = -1
    candidate_topk_blocks: int = 0
    candidate_block_size: int = 0
    # hyper-connections: the residual stream is carried as hc_mult parallel copies
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    # engram: n-gram hash lookups added into the residual stream at a few layers
    engram_layer_ids: tuple[int, ...] = ()
    engram_num_embeddings: tuple[int, ...] = ()  # unpadded table rows; Engram storage handles per-rank allocation
    engram_max_ngram_size: int = 1
    engram_vocab_size: int = 0  # bucket size each (n-gram size, head) starts searching primes from
    engram_n_heads: int = 0
    engram_head_dim: int = 0
    engram_pad_id: int = 2  # token that fills n-gram slots with no history; matches training
    # size of the compressed tokenizer vocab; every hash multiplier is derived from it
    engram_compressed_vocab_size: int = 0
    # Storage policy also selects the Engram table implementation.
    engram_storage_backend: Literal["host_offload", "elastic_buffer"] = "host_offload"
    # vision (VL); vision_n_layers == 0 disables the vision path
    vision_n_layers: int = 0
    vision_dim: int = 1024
    vision_n_heads: int = 16
    vision_inter_dim: int = 2816
    vision_patch_size: int = 14
    vision_rope_theta: float = 10000.0
    vision_downsample_ratio: int = 3
    vision_max_n_token: int = 1024
    vision_min_pixels: int = 544 * 544
    vision_max_wh_ratio: int | None = None
    # raw id of <｜deepseek_image｜>; every position of an image span carries this id in input_ids
    image_token_id: int = 129264
    # dspark draft head. Only the forward pass is implemented here -- nothing calls forward_spec,
    # so these are read but the speculative-decoding loop itself is out of scope for this repo.
    dspark_block_size: int = 0
    dspark_noise_token_id: int = 0
    dspark_target_layer_ids: tuple[int, ...] = ()
    dspark_markov_rank: int = 256
    dspark_n_routed_experts: int = 0
    dspark_n_activated_experts: int = 0

    enable_long_sequence_chunking: bool = False
    long_sequence_chunking_plan: LongSequenceChunkingPlan | dict[str, int | bool] = field(
        default_factory=LongSequenceChunkingPlan
    )

    def __post_init__(self) -> None:
        if not isinstance(self.enable_long_sequence_chunking, bool):
            raise ValueError("enable_long_sequence_chunking must be a boolean")
        plan = self.long_sequence_chunking_plan
        if isinstance(plan, dict):
            self.long_sequence_chunking_plan = LongSequenceChunkingPlan(**plan)
        elif not isinstance(plan, LongSequenceChunkingPlan):
            raise TypeError("long_sequence_chunking_plan must be a mapping or LongSequenceChunkingPlan")

    @property
    def vision_enabled(self) -> bool:
        return self.vision_n_layers > 0

    def get_moe_config(self, layer_id: int) -> tuple[int, int]:
        """Return the routed/activated expert counts for a given layer."""
        if layer_id < self.n_layers:
            return self.n_routed_experts, self.n_activated_experts
        return (
            self.dspark_n_routed_experts or self.n_routed_experts,
            self.dspark_n_activated_experts or self.n_activated_experts,
        )
