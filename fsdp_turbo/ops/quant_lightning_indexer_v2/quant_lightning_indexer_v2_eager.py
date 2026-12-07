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
"""Floating-point reference for quantized CSA selection."""

import torch

from fsdp_turbo.ops.registry import register_op
from fsdp_turbo.ops.lightning_indexer_v2.lightning_indexer_v2_eager import select_compressed_keys


@register_op("quant_lightning_indexer_v2", "eager")
def quant_lightning_indexer_v2_eager(
    query: torch.Tensor,
    key: torch.Tensor,
    head_weights: torch.Tensor,
    *,
    topk: int,
    compress_ratio: int,
    index_offset: int = 0,
    attention_mask: torch.Tensor | None = None,
    page_size: int = 128,
    query_start: int | None = None,
    candidate_topk_blocks: int = -1,
    candidate_block_size: int = -1,
    selection_tiles: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Preserve the floating reference semantics of the quantized selector."""
    indices, candidates, lengths = select_compressed_keys(
        query,
        key,
        head_weights,
        topk=topk,
        compress_ratio=compress_ratio,
        index_offset=index_offset,
        attention_mask=attention_mask,
        query_start=query_start,
        candidate_topk_blocks=candidate_topk_blocks,
        candidate_block_size=candidate_block_size,
        selection_tiles=selection_tiles,
        stable=False,
    )
    if candidates is not None:
        candidates = candidates[..., :2048]
        candidates = torch.nn.functional.pad(candidates, (0, 2048 - candidates.shape[-1]), value=-1)
        lengths = lengths.clamp(max=2048)
    return indices, candidates, lengths
