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

"""Constants of the MiniMax-H3-Image packed layout and flow-matching objective."""

MINIMAX_H3_MODALITY_NUM = 3
IMGVID_COND_NOISE_AUG = 0.999

# Six PDD heads are distilled on these sigma grid points. During training the
# head must be selected by the sampled sigma so each head stays bound to its
# step; inference selects the head for the matching sampling step.
MINIMAX_H3_IMAGE_SAMPLE_SIGMAS = (
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
)
