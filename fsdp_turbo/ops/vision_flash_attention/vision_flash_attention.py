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

"""Backend-dispatched entry point for vision FlashAttentionScore."""

import torch

from fsdp_turbo.ops.registry import dispatch_op
from . import vision_flash_attention_ascendc, vision_flash_attention_eager  # noqa: F401


def vision_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    sequence_ends: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Full bidirectional attention, isolated per image.

    Without ``sequence_ends``, inputs have shape [1,S,N,D] (BSND) or [S,N,D].
    Unbatched inputs retain the model's original three-dimensional SDPA call.
    Otherwise inputs are [T,N,D] (TND); ends are cumulative image token
    counts, without a leading zero. NPU uses one fused call for all images.
    """
    if query.shape != key.shape or query.shape != value.shape:
        raise ValueError("Vision attention requires identical Q/K/V shapes")
    if sequence_ends is None:
        if query.ndim != 3 and (query.ndim != 4 or query.shape[0] != 1):
            raise ValueError("Vision single-image attention expects [S,N,D] or [1,S,N,D] inputs")
    elif (
        query.ndim != 3
        or not sequence_ends
        or sequence_ends[-1] != query.shape[0]
        or any(end <= start for start, end in zip((0,) + sequence_ends, sequence_ends))
    ):
        raise ValueError("Vision TND attention requires increasing image ends covering all tokens")
    return dispatch_op(
        "vision_flash_attention",
        query,
        key,
        value,
        sequence_ends=sequence_ends,
    )
