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
"""Candidate-restricted CSA through ops_transformer."""

import torch
import torch.nn.functional as F

from fsdp_turbo.ops.registry import register_op
from fsdp_turbo.ops.lightning_indexer_v2.lightning_indexer_v2_ascendc import (
    _normalize_result,
    _validate_fused_inputs,
)
from fsdp_turbo.utils.model import canonical_contiguous

try:
    from cann_ops_transformer import sparse_lightning_indexer
except (ImportError, AttributeError) as error:
    raise ModuleNotFoundError("CANN sparse lightning indexer is unavailable") from error


@register_op("sparse_lightning_indexer", "ascendc", devices=("npu",))
def sparse_lightning_indexer_ascendc(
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
    """Consume candidates after padding their storage width to a multiple of 64."""
    _validate_fused_inputs(query, key, topk, compress_ratio, query_start)
    residual = (
        torch.full(
            (query.shape[0],),
            ((query_start or 0) + query.shape[1]) % compress_ratio,
            dtype=torch.int32,
            device=query.device,
        )
        if compress_ratio != 1
        else None
    )
    width = candidate_block_indices.shape[-1]
    slots = torch.arange(width, device=query.device)
    candidates = candidate_block_indices.masked_fill(slots >= candidate_block_length.unsqueeze(-1), -1)
    candidates = F.pad(candidates, (0, max(64, (width + 63) // 64 * 64) - width), value=-1)
    indices, _ = sparse_lightning_indexer(
        canonical_contiguous(query),
        canonical_contiguous(key.unsqueeze(2)),
        canonical_contiguous(head_weights.float()),
        topk,
        candidates.reshape(*query.shape[:2], 1, candidates.shape[-1]).contiguous(),
        candidate_block_length=None,
        candidate_block_size=candidate_block_size,
        seqused_k=None,
        cmp_residual_k=residual,
        metadata=None,
        max_seqlen_q=-1,
        layout_q="BSND",
        layout_k="BSND",
        mask_mode=3,
        cmp_ratio=compress_ratio,
    )
    return _normalize_result(indices, None, None, query, topk, index_offset, attention_mask)[0]
