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

"""QSA block-ID to attention-mask conversion with backend dispatch."""

from __future__ import annotations

import torch

from fsdp_turbo.ops.registry import dispatch_op
from . import qsa_id2mask_eager  # noqa: F401

try:
    from . import qsa_id2mask_triton  # noqa: F401
except ModuleNotFoundError as error:  # triton is optional; the eager path stays available
    if error.name != "triton":
        raise


def qsa_id2mask(
    selected_blocks: torch.Tensor,
    *,
    query_length: int,
    kv_length: int,
    token_budget: int,
    compress_ratio: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build a non-differentiable ``[batch, 1, query, kv]`` mask from block IDs.

    Args:
        selected_blocks: Integer block IDs, shape ``[batch, rows, topk]``.
        query_length: Number of queries covered by the mask.
        kv_length: Number of key/value positions.
        token_budget: Selected-token budget, divisible by ``compress_ratio``.
        compress_ratio: Keys per selected block.
        dtype: Output dtype, ``bool`` or a floating dtype (0 / finfo.min values).
    """
    return dispatch_op(
        "qsa_id2mask",
        selected_blocks,
        query_length=query_length,
        kv_length=kv_length,
        token_budget=token_budget,
        compress_ratio=compress_ratio,
        dtype=dtype,
    )
