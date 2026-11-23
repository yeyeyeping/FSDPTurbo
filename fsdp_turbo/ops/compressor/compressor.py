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

"""Semantic compressor interface; backends register themselves."""

from __future__ import annotations

import torch

from fsdp_turbo.ops.registry import dispatch_op

from . import compressor_ascendc, compressor_eager  # noqa: F401


def compressor(
    x: torch.Tensor,
    wkv: torch.Tensor,
    wgate: torch.Tensor,
    state_cache: torch.Tensor,
    state_block_table: torch.Tensor,
    ape: torch.Tensor,
    *,
    compress_ratio: int,
    start_pos: torch.Tensor,
) -> torch.Tensor:
    """Pool ``compress_ratio`` tokens into one gated KV latent.

    Args:
        x: Activations, shape ``[B, S, H]``; AscendC requires FP16/BF16.
        wkv: KV weights, shape ``[D, H]``; eager projects in FP32.
        wgate: Gate weights, shape ``[D, H]``; AscendC casts weights to x.dtype.
        state_cache: Per-block FP32 state, shape ``[1 + blocks, block_size, 2 * D]``.
        state_block_table: int32 cache block ids, shape ``[B, N]``; id 0 is reserved.
        ape: FP32 gate bias per compression slot, shape ``[ratio, D]``.
        compress_ratio: Tokens pooled per output slot.
        start_pos: int32 per-sample start offset, shape ``[B]``.

    Returns:
        Complete groups, shape ``[B, groups, D]``. Decode may finish a group
        started in an earlier call; all samples must yield the same group count.

    Backend selection and fallback follow :func:`dispatch_op`; every backend
    shares this signature. Cache writes are detached; gradients flow through
    the current chunk and projection weights, not earlier cached tokens.
    """
    return dispatch_op(
        "compressor",
        x,
        wkv,
        wgate,
        state_cache,
        state_block_table,
        ape,
        compress_ratio=compress_ratio,
        start_pos=start_pos,
    )
