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

"""Backend-dispatched interface for compressed-key Lightning Indexer V2."""

import torch

from fsdp_turbo.ops.registry import dispatch_op

from . import lightning_indexer_v2_eager  # noqa: F401

try:
    from . import lightning_indexer_v2_ascendc  # noqa: F401
except ImportError:
    pass


def lightning_indexer_v2(
    query: torch.Tensor,
    compressed_kv: torch.Tensor,
    weights: torch.Tensor,
    *,
    topk: int,
    compress_ratio: int,
    layout: str = "BSND",
    index_offset: int = 0,
    attention_mask: torch.Tensor | None = None,
    query_start: int | None = None,
    reference_decode: bool = False,
    reference_segment: bool = False,
    candidate_topk_blocks: int = -1,
    candidate_block_size: int = -1,
    score_dtype: torch.dtype | None = torch.bfloat16,
    selection_tiles: tuple[int, int] | None = None,
    sort_by_position: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select CSA keys, optionally generating candidates for subsequent layers.

    Q[B,S,H,D], KV[B,K,D], W[B,S,H] produce int32[B,S,topk] with -1
    padding. With candidate_topk_blocks > 0, return a tuple with candidate
    IDs/lengths [B*S,1,C]/[B*S,1]. Otherwise retain the original tensor return.
    Weights include score scaling. query_start locates Q in its document;
    index_offset shifts valid output indices only. Selection has no gradient.
    score_dtype optionally casts Q/K before scoring. selection_tiles gives
    eager query/key tile sizes; native implementations manage their own tiling.
    Non-stable eager selection retains full-key TopK to preserve legacy ties;
    ordinary CSA retains 128-query tiles, other non-stable paths are untiled.
    sort_by_position controls eager output order; native order is preserved.
    reference_decode preserves legacy non-CP eager decode selection semantics.
    reference_segment keeps eager segment TopK ties and visibility filtering
    while retaining the query_start causal offset; it disables score tiling.
    """
    if layout != "BSND":
        raise NotImplementedError("Compressed-key selection currently implements only BSND")
    if topk < 0 or compress_ratio < 1:
        raise ValueError("topk must be non-negative and compress_ratio positive")
    return dispatch_op(
        "lightning_indexer_v2",
        query,
        compressed_kv,
        weights,
        topk,
        compress_ratio=compress_ratio,
        layout=layout,
        index_offset=index_offset,
        attention_mask=attention_mask,
        query_start=query_start,
        reference_decode=reference_decode,
        reference_segment=reference_segment,
        candidate_topk_blocks=candidate_topk_blocks,
        candidate_block_size=candidate_block_size,
        score_dtype=score_dtype,
        selection_tiles=selection_tiles,
        sort_by_position=sort_by_position,
    )
