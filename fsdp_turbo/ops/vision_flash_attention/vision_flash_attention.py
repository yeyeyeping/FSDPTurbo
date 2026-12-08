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
    """Full bidirectional attention, isolated per batch item or packed image.

    BSND inputs [B,S,N,D] allow different query and key/value lengths.
    Three-dimensional inputs require identical shapes: [S,N,D] for one image,
    or packed [T,N,D] with cumulative ``sequence_ends`` (no leading zero).
    """
    if query.ndim == 4:
        if sequence_ends is not None:
            raise ValueError("sequence_ends is only valid for packed [T,N,D] inputs")
        if (
            key.ndim != 4
            or key.shape != value.shape
            or query.shape[0] != key.shape[0]
            or query.shape[2:] != key.shape[2:]
        ):
            raise ValueError("BSND attention requires matching batch, heads and head_dim, and equal K/V shapes")
    elif query.ndim == 3:
        if query.shape != key.shape or query.shape != value.shape:
            raise ValueError("Vision attention requires identical Q/K/V shapes")
        if sequence_ends is not None and (
            not sequence_ends
            or sequence_ends[-1] != query.shape[0]
            or any(end <= start for start, end in zip((0,) + sequence_ends, sequence_ends))
        ):
            raise ValueError("Vision TND attention requires increasing image ends covering all tokens")
    else:
        raise ValueError("Vision attention expects [S,N,D] or [B,S,N,D] inputs")
    return dispatch_op(
        "vision_flash_attention",
        query,
        key,
        value,
        sequence_ends=sequence_ends,
    )
