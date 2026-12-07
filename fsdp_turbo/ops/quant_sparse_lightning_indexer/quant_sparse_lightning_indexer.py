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
"""Public quantized candidate-restricted CSA interface."""

import torch

from fsdp_turbo.ops.registry import dispatch_op
from . import quant_sparse_lightning_indexer_eager  # noqa: F401

try:
    from . import quant_sparse_lightning_indexer_ascendc  # noqa: F401
except ImportError:
    pass


def quant_sparse_lightning_indexer(
    query: torch.Tensor,
    key: torch.Tensor,
    head_weights: torch.Tensor,
    *,
    topk: int,
    compress_ratio: int,
    candidate_block_indices: torch.Tensor,
    candidate_block_length: torch.Tensor,
    candidate_block_size: int,
    index_offset: int = 0,
    attention_mask: torch.Tensor | None = None,
    page_size: int = 128,
    query_start: int | None = None,
    selection_tiles: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Select quantized CSA keys on the support supplied by candidate blocks.

    Floating Q/K/W use BSND/BKD/BSN; candidates use [B*S,1,C]/[B*S,1].
    Return int32[B,S,topk], padded with -1. The accelerated backend packs
    MXFP4; eager preserves floating reference semantics. Selection has no gradient.
    """
    return dispatch_op(
        "quant_sparse_lightning_indexer",
        query,
        key,
        head_weights,
        topk=topk,
        compress_ratio=compress_ratio,
        index_offset=index_offset,
        attention_mask=attention_mask,
        page_size=page_size,
        query_start=query_start,
        selection_tiles=selection_tiles,
        candidate_block_indices=candidate_block_indices,
        candidate_block_length=candidate_block_length,
        candidate_block_size=candidate_block_size,
    )
