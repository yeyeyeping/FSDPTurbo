# Copyright 2026 Huawei Technologies Co., Ltd.
# Copyright 2025 The MiniMax Team and The HuggingFace Team. All rights reserved.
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

"""Portable MiniMax-H3-Image structure aligned with diffusers PR #15230."""

from .modeling_minimax_h3_image import (
    MiniMaxH3ImageForTraining,
    MiniMaxH3ImageTrainingOutput,
    MiniMaxH3ImageTransformer2DModel,
    MiniMaxH3ImageTransformerBlock,
)

__all__ = [
    "MiniMaxH3ImageForTraining",
    "MiniMaxH3ImageTrainingOutput",
    "MiniMaxH3ImageTransformer2DModel",
    "MiniMaxH3ImageTransformerBlock",
]
