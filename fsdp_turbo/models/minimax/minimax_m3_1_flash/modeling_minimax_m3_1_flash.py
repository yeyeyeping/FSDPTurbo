# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Public MiniMax-M3.1-Flash modeling exports."""

from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .attention import MiniMaxM31FlashAttention, minimax_m3_msa_attention_forward
from .base import (
    MiniMaxM31FlashCausalLMOutputWithPast,
    MiniMaxM31FlashModelOutputWithPast,
    MiniMaxM31FlashPreTrainedModel,
)
from .configuration_minimax_m3_1_flash import (
    LEGACY_MINIMAX_M3_VL_MODEL_TYPE,
    LEGACY_MINIMAX_M3_VL_TEXT_MODEL_TYPE,
    LEGACY_MINIMAX_M3_VL_VISION_MODEL_TYPE,
    LegacyMiniMaxM3VLConfig,
    LegacyMiniMaxM3VLTextConfig,
    LegacyMiniMaxM3VLVisionConfig,
    MiniMaxM31FlashConfig,
    MiniMaxM31FlashTextConfig,
    MiniMaxM31FlashVisionConfig,
)
from .constants import MINIMAX_M3_MSA
from .decoder import MiniMaxM31FlashDecoderLayer
from .experts import (
    MiniMaxM31FlashExperts,
    MiniMaxM31FlashSparseMoeBlock,
    MiniMaxM31FlashTopKRouter,
)
from .indexer import MiniMaxM31FlashIndexer
from .layers import MiniMaxM31FlashRMSNorm, MiniMaxM31FlashRotaryEmbedding
from .model import (
    LegacyMiniMaxM31FlashForCausalLM,
    LegacyMiniMaxM31FlashSparseForConditionalGeneration,
    MiniMaxM31FlashForCausalLM,
    MiniMaxM31FlashModel,
    MiniMaxM31FlashSparseForConditionalGeneration,
    MiniMaxM31FlashTextModel,
)
from .vision import MiniMaxM31FlashMultiModalProjector, MiniMaxM31FlashVisionModel


def register_minimax_m3_1_flash() -> None:
    """Register MiniMax configs, modeling classes and the MSA attention with Transformers."""
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
    )

    ALL_ATTENTION_FUNCTIONS.register(MINIMAX_M3_MSA, minimax_m3_msa_attention_forward)

    AutoConfig.register(MiniMaxM31FlashConfig.model_type, MiniMaxM31FlashConfig, exist_ok=True)
    AutoConfig.register(MiniMaxM31FlashTextConfig.model_type, MiniMaxM31FlashTextConfig, exist_ok=True)
    AutoConfig.register(
        MiniMaxM31FlashVisionConfig.model_type,
        MiniMaxM31FlashVisionConfig,
        exist_ok=True,
    )
    AutoConfig.register(
        LEGACY_MINIMAX_M3_VL_MODEL_TYPE,
        LegacyMiniMaxM3VLConfig,
        exist_ok=True,
    )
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
    AutoModelForImageTextToText.register(
        MiniMaxM31FlashConfig,
        MiniMaxM31FlashSparseForConditionalGeneration,
        exist_ok=True,
    )
    AutoModelForImageTextToText.register(
        LegacyMiniMaxM3VLConfig,
        LegacyMiniMaxM31FlashSparseForConditionalGeneration,
        exist_ok=True,
    )
    AutoModelForCausalLM.register(
        MiniMaxM31FlashTextConfig,
        MiniMaxM31FlashForCausalLM,
        exist_ok=True,
    )
    AutoModelForCausalLM.register(
        LegacyMiniMaxM3VLTextConfig,
        LegacyMiniMaxM31FlashForCausalLM,
        exist_ok=True,
    )


__all__ = [
    "LegacyMiniMaxM31FlashForCausalLM",
    "LegacyMiniMaxM31FlashSparseForConditionalGeneration",
    "MiniMaxM31FlashAttention",
    "MiniMaxM31FlashCausalLMOutputWithPast",
    "MiniMaxM31FlashDecoderLayer",
    "MiniMaxM31FlashExperts",
    "MiniMaxM31FlashForCausalLM",
    "MiniMaxM31FlashIndexer",
    "MiniMaxM31FlashModel",
    "MiniMaxM31FlashModelOutputWithPast",
    "MiniMaxM31FlashMultiModalProjector",
    "MiniMaxM31FlashPreTrainedModel",
    "MiniMaxM31FlashRMSNorm",
    "MiniMaxM31FlashRotaryEmbedding",
    "MiniMaxM31FlashSparseForConditionalGeneration",
    "MiniMaxM31FlashSparseMoeBlock",
    "MiniMaxM31FlashTextModel",
    "MiniMaxM31FlashTopKRouter",
    "MiniMaxM31FlashVisionModel",
    "register_minimax_m3_1_flash",
]
