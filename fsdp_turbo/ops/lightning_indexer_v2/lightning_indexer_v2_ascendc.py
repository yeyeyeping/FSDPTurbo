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

"""Compressed-key Lightning Indexer backed by CANN."""

from functools import lru_cache

import torch

from fsdp_turbo.ops.registry import register_op
from fsdp_turbo.utils.model import canonical_contiguous


try:
    from cann_ops_transformer import lightning_indexer_metadata, lightning_indexer
except (ImportError, AttributeError) as error:
    raise ModuleNotFoundError("CANN lightning indexer and metadata are unavailable") from error


@lru_cache(maxsize=8)
def _metadata(heads, dim, topk, batch, length, key_length, ratio, start, device, blocks, block_size):
    residual = torch.full((batch,), (start + length) % ratio, dtype=torch.int32, device=device) if ratio != 1 else None
    metadata = lightning_indexer_metadata(
        heads,
        1,
        dim,
        topk,
        batch_size=batch,
        max_seqlen_q=length,
        max_seqlen_k=key_length,
        layout_q="BSND",
        layout_k="BSND",
        mask_mode=3,
        cmp_ratio=ratio,
        cmp_residual_k=residual,
    )
    return metadata, residual


def _validate_fused_inputs(query, key, topk, compress_ratio, query_start):
    """Preserve the legacy floating fused indexer's input boundary."""
    if query_start is not None:
        raise NotImplementedError("The fused BSND CP indexer requires the quantized QLI/QSLI backend.")
    if not 0 < topk <= 2048:
        raise ValueError(f"Candidate lightning indexers require topk in [1, 2048], got {topk}")
    if compress_ratio < 1 or compress_ratio > 128 or compress_ratio & (compress_ratio - 1):
        raise ValueError("Candidate lightning indexers require a power-of-two compress_ratio in [1, 128]")
    expected_key_length = query.shape[1] // compress_ratio
    if key.shape[1] != expected_key_length:
        raise ValueError(
            "Candidate lightning indexers require the physical compressed K length "
            f"to equal floor(S/compress_ratio)={expected_key_length}, got {key.shape[1]}"
        )


def _normalize_result(indices, candidates, lengths, query, topk, index_offset, attention_mask):
    batch, sequence = query.shape[:2]
    indices = indices.reshape(batch, sequence, -1).int()
    indices = torch.nn.functional.pad(indices, (0, topk - indices.shape[-1]), value=-1)
    if index_offset:
        indices = torch.where(indices >= 0, indices + index_offset, indices)
    if candidates is not None:
        candidates = candidates.reshape(batch * sequence, 1, candidates.shape[-1]).int()
        valid = candidates >= 0
        order = torch.argsort((~valid).float(), dim=-1, stable=True)
        candidates = candidates.gather(-1, order)
        lengths = valid.sum(dim=-1).int()
    if attention_mask is not None:
        valid = attention_mask.to(device=query.device, dtype=torch.bool)
        indices = indices.masked_fill(~valid.unsqueeze(-1), -1)
        if candidates is not None:
            candidates = candidates.masked_fill(~valid.reshape(-1, 1, 1), -1)
            lengths = lengths.masked_fill(~valid.reshape(-1, 1), 0)
    return indices, candidates, lengths


@register_op("lightning_indexer_v2", "ascendc", devices=("npu",))
def lightning_indexer_v2_ascendc(
    query: torch.Tensor,
    compressed_kv: torch.Tensor,
    weights: torch.Tensor,
    topk: int,
    *,
    compress_ratio: int,
    layout: str,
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
    """Run CSA or CSA_with_candidate using the same native lightning_indexer API.

    Uncast inputs or candidate generation retain the legacy fused full-sequence
    contract; ordinary BF16 CSA retains its original short-key/empty behavior.
    """
    batch, length, heads, dim = query.shape
    legacy_fused = score_dtype is None or candidate_topk_blocks > 0
    if legacy_fused:
        _validate_fused_inputs(query, compressed_kv, topk, compress_ratio, query_start)
    width = topk if legacy_fused else min(topk, compressed_kv.shape[1])
    if not legacy_fused and (not width or not length):
        indices = torch.full((batch, length, topk), -1, dtype=torch.int32, device=query.device)
        if candidate_topk_blocks > 0:
            candidates = torch.full((batch * length, 1, 0), -1, dtype=torch.int32, device=query.device)
            return indices, candidates, torch.zeros((batch * length, 1), dtype=torch.int32, device=query.device)
        return indices
    dtype = query.dtype if score_dtype is None else score_dtype
    metadata, residual = _metadata(
        heads,
        dim,
        width,
        batch,
        length,
        compressed_kv.shape[1],
        compress_ratio,
        query_start or 0,
        query.device,
        candidate_topk_blocks,
        candidate_block_size,
    )
    candidate_kwargs = (
        dict(candidate_topk_blocks=candidate_topk_blocks, candidate_block_size=candidate_block_size)
        if candidate_topk_blocks > 0
        else {}
    )
    result = lightning_indexer(
        canonical_contiguous(query.to(dtype)),
        canonical_contiguous(compressed_kv.to(dtype).unsqueeze(2)),
        canonical_contiguous(weights.float()),
        width,
        metadata=metadata,
        cmp_residual_k=residual,
        layout_q=layout,
        layout_k=layout,
        mask_mode=3,
        cmp_ratio=compress_ratio,
        return_value=0 if legacy_fused else 1,
        **candidate_kwargs,
    )
    indices, _ = result[:2]
    candidates, lengths = result[2:] if candidate_topk_blocks > 0 else (None, None)
    result = _normalize_result(indices, candidates, lengths, query, topk, index_offset, attention_mask)
    return result if candidate_topk_blocks > 0 else result[0]
