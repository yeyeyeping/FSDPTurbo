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

"""MiniMax-M3.1-Flash model integration."""

from .configuration_minimax_m3_1_flash import (
    MiniMaxM31FlashConfig,
    MiniMaxM31FlashTextConfig,
    MiniMaxM31FlashVisionConfig,
)
from .modeling_minimax_m3_1_flash import (
    MiniMaxM31FlashForCausalLM,
    MiniMaxM31FlashModel,
    MiniMaxM31FlashSparseForConditionalGeneration,
    MiniMaxM31FlashTextModel,
    MiniMaxM31FlashVisionModel,
    register_minimax_m3_1_flash,
)
from .processing_minimax_m3_1_flash import MiniMaxM31FlashImageProcessor

__all__ = [
    "MiniMaxM31FlashConfig",
    "MiniMaxM31FlashForCausalLM",
    "MiniMaxM31FlashImageProcessor",
    "MiniMaxM31FlashModel",
    "MiniMaxM31FlashSparseForConditionalGeneration",
    "MiniMaxM31FlashTextConfig",
    "MiniMaxM31FlashTextModel",
    "MiniMaxM31FlashVisionConfig",
    "MiniMaxM31FlashVisionModel",
    "register_minimax_m3_1_flash",
]
