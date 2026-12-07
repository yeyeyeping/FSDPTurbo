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
"""Public candidate-restricted CSA interface."""

import torch

from fsdp_turbo.ops.registry import dispatch_op
from . import sparse_lightning_indexer_eager  # noqa: F401

try:
    from . import sparse_lightning_indexer_ascendc  # noqa: F401
except ImportError:
    pass


def sparse_lightning_indexer(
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
    query_start: int | None = None,
    reference_decode: bool = False,
    reference_segment: bool = False,
    selection_tiles: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Return -1-padded int32[B,S,topk] restricted to per-query candidate blocks.

    Q/K/W use BSND/BKD/BSN. Candidates use [B*S,1,C] and lengths [B*S,1].
    Block IDs address compressed K before index_offset. Weights include scaling.
    query_start locates local Q within the document. Selection has no gradient.
    reference_decode preserves legacy non-CP eager decode selection semantics.
    reference_segment keeps eager segment TopK ties and visibility filtering
    while retaining the query_start causal offset; it disables score tiling.
    """
    return dispatch_op(
        "sparse_lightning_indexer",
        query,
        key,
        head_weights,
        topk=topk,
        compress_ratio=compress_ratio,
        index_offset=index_offset,
        attention_mask=attention_mask,
        query_start=query_start,
        reference_decode=reference_decode,
        reference_segment=reference_segment,
        selection_tiles=selection_tiles,
        candidate_block_indices=candidate_block_indices,
        candidate_block_length=candidate_block_length,
        candidate_block_size=candidate_block_size,
    )
