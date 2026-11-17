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

"""Portable MiniMax-H3 DiT structure and latent packing helpers."""

from .modeling_minimax_h3 import (
    MiniMaxH3DiT,
    MiniMaxH3ForTraining,
    MiniMaxH3TrainingOutput,
    MiniMaxH3DiTBlock,
    pack_audio,
    unpack_audio,
    patchify_video,
    unpatchify_video,
)

__all__ = [
    "MiniMaxH3ForTraining",
    "MiniMaxH3TrainingOutput",
    "MiniMaxH3DiT",
    "MiniMaxH3DiTBlock",
    "pack_audio",
    "unpack_audio",
    "patchify_video",
    "unpatchify_video",
]
