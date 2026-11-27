# Copyright 2026 Huawei Technologies Co., Ltd.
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
