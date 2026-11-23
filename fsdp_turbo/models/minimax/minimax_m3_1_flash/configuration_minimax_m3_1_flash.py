# ruff: noqa: RUF012
# Copyright 2026 the MiniMax AI Team and HuggingFace Team. All rights reserved.
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
MiniMax-M3.1-Flash configuration, backported from transformers v5.12.0.

FSDPTraining pins transformers 5.2.0, which does not ship MiniMax-M3.1-Flash. Upstream
uses dataclass-style (``@strict``) configs; 5.2.0 configs are ``__init__``-based,
so the fields and defaults below follow upstream, rewritten in the 5.2.0 style.
"""

from dataclasses import dataclass, fields

from transformers import AutoConfig, PretrainedConfig


@dataclass
class MiniMaxPlanConfig:
    """Model-side overrides for MiniMax sparse attention and Lightning Indexer."""

    index_chunk_size: int = 2048
    enable_skip_fa_indexer: bool = False
    enable_fa_build_block_mask: bool = False
    enable_msa_fast_opt: bool = True
    enable_indexer_bf16: bool = False
    msa_direct_fwd_cache_layer_num: int = 0
    index_topk_blocks: int | None = None

    @classmethod
    def from_mapping(cls, value):
        """Parse and validate ``model.minimax_plan`` from the training YAML."""
        if value is None:
            return None
        if isinstance(value, cls):
            value.validate()
            return value
        if not isinstance(value, dict):
            raise ValueError("model.minimax_plan must be a mapping.")
        unknown_keys = set(value) - {field.name for field in fields(cls)}
        if unknown_keys:
            raise ValueError(f"Unknown model.minimax_plan keys: {sorted(unknown_keys)}")
        plan = cls(**value)
        plan.validate()
        return plan

    def validate(self) -> None:
        """Reject invalid option types and ranges before they reach the model."""
        if (
            isinstance(self.index_chunk_size, bool)
            or not isinstance(self.index_chunk_size, int)
            or self.index_chunk_size < 1
        ):
            raise ValueError("model.minimax_plan.index_chunk_size must be a positive integer.")
        for field_name in (
            "enable_skip_fa_indexer",
            "enable_fa_build_block_mask",
            "enable_msa_fast_opt",
            "enable_indexer_bf16",
        ):
            if not isinstance(getattr(self, field_name), bool):
                raise ValueError(f"model.minimax_plan.{field_name} must be a boolean.")
        if (
            isinstance(self.msa_direct_fwd_cache_layer_num, bool)
            or not isinstance(self.msa_direct_fwd_cache_layer_num, int)
            or self.msa_direct_fwd_cache_layer_num < 0
        ):
            raise ValueError("model.minimax_plan.msa_direct_fwd_cache_layer_num must be a non-negative integer.")
        if self.index_topk_blocks is not None and (
            isinstance(self.index_topk_blocks, bool)
            or not isinstance(self.index_topk_blocks, int)
            or self.index_topk_blocks < 1
        ):
            raise ValueError("model.minimax_plan.index_topk_blocks must be a positive integer or null.")


class MiniMaxM31FlashTextConfig(PretrainedConfig):
    model_type = "minimax_m3_1_flash_text"
    base_config_key = "text_config"
    keys_to_ignore_at_inference = ["past_key_values"]
    attribute_map = {
        "num_experts": "num_local_experts",
    }
    default_theta = 5000000.0

    def __init__(
        self,
        vocab_size=200064,
        hidden_size=6144,
        intermediate_size=3072,
        num_hidden_layers=60,
        num_attention_heads=64,
        num_key_value_heads=4,
        head_dim=128,
        hidden_act="silu",
        max_position_embeddings=524288,
        initializer_range=0.02,
        rms_norm_eps=1e-06,
        use_cache=True,
        pad_token_id=None,
        bos_token_id=200034,
        eos_token_id=200020,
        tie_word_embeddings=False,
        attention_dropout=0.0,
        num_experts_per_tok=4,
        num_local_experts=128,
        output_router_logits=False,
        router_aux_loss_coef=0.001,
        router_jitter_noise=0.0,
        rope_parameters=None,
        dense_intermediate_size=12288,
        shared_intermediate_size=3072,
        routed_scaling_factor=2.0,
        rotary_dim=64,
        swiglu_alpha=1.702,
        swiglu_limit=7.0,
        mlp_layer_types=None,
        index_n_heads=4,
        index_head_dim=128,
        index_block_size=128,
        index_topk_blocks=16,
        index_local_blocks=1,
        index_chunk_size=2048,
        enable_skip_fa_indexer=False,
        enable_fa_build_block_mask=False,
        enable_msa_fast_opt=True,
        enable_indexer_bf16=False,
        msa_direct_fwd_cache_layer_num=0,
        layer_types=None,
        **kwargs,
    ):
        sparse_cfg = kwargs.pop("sparse_attention_config", None) or {}
        moe_layer_freq = kwargs.pop("moe_layer_freq", None)

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        # Checkpoint declares "swigluoai", but the gate is computed inline from swiglu_alpha/limit; hidden_act
        # is only the pointwise fallback and must be a real ACT2FN key, so normalize it to silu.
        self.hidden_act = "silu"
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.tie_word_embeddings = tie_word_embeddings
        self.attention_dropout = attention_dropout
        self.num_experts_per_tok = num_experts_per_tok
        self.num_local_experts = num_local_experts
        self.output_router_logits = output_router_logits
        self.router_aux_loss_coef = router_aux_loss_coef
        self.router_jitter_noise = router_jitter_noise
        self.rope_parameters = rope_parameters
        self.dense_intermediate_size = dense_intermediate_size
        self.shared_intermediate_size = shared_intermediate_size
        self.routed_scaling_factor = routed_scaling_factor
        self.rotary_dim = rotary_dim
        self.swiglu_alpha = swiglu_alpha
        self.swiglu_limit = swiglu_limit
        self.index_n_heads = index_n_heads
        self.index_head_dim = index_head_dim
        self.index_block_size = index_block_size
        self.index_topk_blocks = index_topk_blocks
        self.index_local_blocks = index_local_blocks
        self.index_chunk_size = index_chunk_size
        self.enable_skip_fa_indexer = enable_skip_fa_indexer
        self.enable_fa_build_block_mask = enable_fa_build_block_mask
        self.enable_msa_fast_opt = enable_msa_fast_opt
        self.enable_indexer_bf16 = enable_indexer_bf16
        self.msa_direct_fwd_cache_layer_num = msa_direct_fwd_cache_layer_num

        for flat, legacy in {
            "index_n_heads": "sparse_num_index_heads",
            "index_head_dim": "sparse_index_dim",
            "index_block_size": "sparse_block_size",
            "index_topk_blocks": "sparse_topk_blocks",
            "index_local_blocks": "sparse_local_block",
        }.items():
            if legacy in sparse_cfg:
                setattr(self, flat, sparse_cfg[legacy])

        if (
            isinstance(self.index_chunk_size, bool)
            or not isinstance(self.index_chunk_size, int)
            or self.index_chunk_size < 1
        ):
            raise ValueError("index_chunk_size must be a positive integer.")
        if (
            isinstance(self.index_topk_blocks, bool)
            or not isinstance(self.index_topk_blocks, int)
            or self.index_topk_blocks < 1
        ):
            raise ValueError("index_topk_blocks must be a positive integer.")
        if (
            isinstance(self.msa_direct_fwd_cache_layer_num, bool)
            or not isinstance(self.msa_direct_fwd_cache_layer_num, int)
            or self.msa_direct_fwd_cache_layer_num < 0
        ):
            raise ValueError("msa_direct_fwd_cache_layer_num must be a non-negative integer.")

        # `layer_types` is the canonical per-layer attention dispatch: it tells
        # `DynamicCache(config=...)` which layers want the sparse cache and tells
        # `MiniMaxM31FlashAttention` which layers build a sparse Lightning Indexer.
        self.layer_types = layer_types
        if self.layer_types is None and "sparse_attention_freq" in sparse_cfg:
            self.layer_types = [
                "minimax_m3_sparse" if f else "full_attention" for f in sparse_cfg["sparse_attention_freq"]
            ]
        if self.layer_types is None:
            self.layer_types = ["full_attention"] * self.num_hidden_layers

        # `mlp_layer_types` is the per-layer MLP dispatch read by `MiniMaxM31FlashDecoderLayer`:
        self.mlp_layer_types = mlp_layer_types
        if self.mlp_layer_types is None and moe_layer_freq is not None:
            self.mlp_layer_types = ["sparse" if f else "dense" for f in moe_layer_freq]
        if self.mlp_layer_types is None:
            self.mlp_layer_types = ["sparse"] * self.num_hidden_layers

        super().__init__(**kwargs)


class MiniMaxM31FlashVisionConfig(PretrainedConfig):
    model_type = "minimax_m3_1_flash_vision"
    base_config_key = "vision_config"
    default_theta = 10000.0

    def __init__(
        self,
        hidden_size=1280,
        intermediate_size=5120,
        num_hidden_layers=32,
        num_attention_heads=16,
        num_channels=3,
        image_size=2016,
        patch_size=14,
        temporal_patch_size=2,
        spatial_merge_size=2,
        hidden_act="gelu",
        layer_norm_eps=1e-05,
        attention_dropout=0.0,
        rope_parameters=None,
        initializer_range=0.02,
        **kwargs,
    ):
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_channels = num_channels
        self.image_size = image_size
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.spatial_merge_size = spatial_merge_size
        self.hidden_act = hidden_act
        self.layer_norm_eps = layer_norm_eps
        self.attention_dropout = attention_dropout
        self.rope_parameters = rope_parameters
        self.initializer_range = initializer_range
        super().__init__(**kwargs)


class MiniMaxM31FlashConfig(PretrainedConfig):
    model_type = "minimax_m3_1_flash"
    sub_configs = {
        "text_config": MiniMaxM31FlashTextConfig,
        "vision_config": MiniMaxM31FlashVisionConfig,
    }
    attribute_map = {
        "image_token_id": "image_token_index",  # nosec B105 - config attribute name, not a secret
        "video_token_id": "video_token_index",  # nosec B105 - config attribute name, not a secret
    }

    def __init__(
        self,
        vision_config=None,
        text_config=None,
        image_token_index=200025,
        video_token_index=200026,
        projector_hidden_size=6144,
        tie_word_embeddings=False,
        **kwargs,
    ):
        if isinstance(vision_config, dict):
            vision_config = dict(vision_config)
            vision_config.pop("model_type", None)
            vision_config = MiniMaxM31FlashVisionConfig(**vision_config)
        elif vision_config is None:
            vision_config = MiniMaxM31FlashVisionConfig()

        if isinstance(text_config, dict):
            text_config = dict(text_config)
            text_config.pop("model_type", None)
            text_config = MiniMaxM31FlashTextConfig(**text_config)
        elif text_config is None:
            text_config = MiniMaxM31FlashTextConfig()

        self.vision_config = vision_config
        self.text_config = text_config
        self.image_token_index = image_token_index
        self.video_token_index = video_token_index
        self.projector_hidden_size = projector_hidden_size
        self.tie_word_embeddings = tie_word_embeddings or text_config.tie_word_embeddings

        # Channel dim after grouping `spatial_merge_size**2` projected patches, consumed by the
        # patch-merge MLP inside `MiniMaxM31FlashMultiModalProjector`.
        self.merged_hidden_size = text_config.hidden_size * (vision_config.spatial_merge_size**2)

        super().__init__(**kwargs)


class LegacyMiniMaxM3VLConfig(MiniMaxM31FlashConfig):
    """Compatibility config for released weights using the shared architecture type."""

    model_type = "minimax_m3_vl"


class LegacyMiniMaxM3VLTextConfig(MiniMaxM31FlashTextConfig):
    """Compatibility text config for released weights."""

    model_type = "minimax_m3_vl_text"


class LegacyMiniMaxM3VLVisionConfig(MiniMaxM31FlashVisionConfig):
    """Compatibility vision config for released weights."""

    model_type = "minimax_m3_vl_vision"


AutoConfig.register(MiniMaxM31FlashConfig.model_type, MiniMaxM31FlashConfig, exist_ok=True)
AutoConfig.register(MiniMaxM31FlashTextConfig.model_type, MiniMaxM31FlashTextConfig, exist_ok=True)
AutoConfig.register(MiniMaxM31FlashVisionConfig.model_type, MiniMaxM31FlashVisionConfig, exist_ok=True)

# Released MiniMax-M3.1-Flash checkpoints still declare the shared architecture
# model_type. Register these aliases so existing configs remain loadable.
LEGACY_MINIMAX_M3_VL_MODEL_TYPE = LegacyMiniMaxM3VLConfig.model_type
LEGACY_MINIMAX_M3_VL_TEXT_MODEL_TYPE = LegacyMiniMaxM3VLTextConfig.model_type
LEGACY_MINIMAX_M3_VL_VISION_MODEL_TYPE = LegacyMiniMaxM3VLVisionConfig.model_type
AutoConfig.register(LEGACY_MINIMAX_M3_VL_MODEL_TYPE, LegacyMiniMaxM3VLConfig, exist_ok=True)
AutoConfig.register(
    LEGACY_MINIMAX_M3_VL_TEXT_MODEL_TYPE,
    LegacyMiniMaxM3VLTextConfig,
    exist_ok=True,
)
AutoConfig.register(
    LEGACY_MINIMAX_M3_VL_VISION_MODEL_TYPE,
    LegacyMiniMaxM3VLVisionConfig,
    exist_ok=True,
)


__all__ = [
    "MiniMaxM31FlashConfig",
    "MiniMaxM31FlashTextConfig",
    "MiniMaxM31FlashVisionConfig",
]
