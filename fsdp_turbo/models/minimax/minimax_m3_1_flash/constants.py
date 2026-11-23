# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""MiniMax attention-mode constants."""

import inspect

from transformers.masking_utils import create_causal_mask

MINIMAX_M3_FLASH_ATTENTION = "flash_attention_2"
MINIMAX_M3_MSA = "minimax_m3_msa"
CAUSAL_MASK_TAKES_CACHE_POSITION = "cache_position" in inspect.signature(create_causal_mask).parameters

__all__ = [
    "CAUSAL_MASK_TAKES_CACHE_POSITION",
    "MINIMAX_M3_FLASH_ATTENTION",
    "MINIMAX_M3_MSA",
]
