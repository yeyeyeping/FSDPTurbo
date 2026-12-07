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

"""Portable reference for dense compressed-KV index selection."""

import torch

from fsdp_turbo.ops.registry import register_op


@register_op("lightning_indexer_v2", "eager")
def lightning_indexer_v2_eager(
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
    """Select compressed keys and optionally publish candidate block IDs."""
    if selection_tiles is None and score_dtype is not None and not sort_by_position:
        key_tile = max(1, compressed_kv.shape[1])
        if candidate_topk_blocks > 0:
            key_tile = ((key_tile + candidate_block_size - 1) // candidate_block_size) * candidate_block_size
        selection_tiles = (128, key_tile)
    result = select_compressed_keys(
        query,
        compressed_kv,
        weights,
        topk=topk,
        compress_ratio=compress_ratio,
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
    return result if candidate_topk_blocks > 0 else result[0]


def _candidate_blocks(score, visible, topk_blocks, block_size, stable):
    """Select candidate blocks, retaining the newest visible block."""
    batch_size, sequence_length, key_length = score.shape
    if not key_length:
        return (
            score.new_empty((batch_size * sequence_length, 1, 0), dtype=torch.int32),
            score.new_zeros((batch_size * sequence_length, 1), dtype=torch.int32),
        )
    padded = torch.nn.functional.pad(score, (0, -key_length % block_size), value=-torch.inf)
    block_scores = padded.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = block_scores.shape[-1]
    last = (visible - 1) // block_size
    block_scores = block_scores.masked_fill(
        torch.arange(num_blocks, device=score.device) == last.unsqueeze(-1), torch.inf
    )
    count = min(topk_blocks, num_blocks)
    chosen = (
        block_scores.argsort(dim=-1, descending=True, stable=True)[..., :count]
        if stable
        else block_scores.topk(count, dim=-1).indices
    )
    keep = torch.zeros_like(block_scores, dtype=torch.bool).scatter_(
        -1, chosen, block_scores.gather(-1, chosen) > -torch.inf
    )
    lengths = keep.sum(dim=-1).reshape(batch_size * sequence_length, 1).int()
    block_ids = torch.arange(num_blocks, device=score.device).expand_as(keep)
    indices = block_ids.masked_fill(~keep, num_blocks).sort(dim=-1).values
    indices = indices.masked_fill(indices == num_blocks, -1).int()
    return indices.reshape(batch_size * sequence_length, 1, num_blocks), lengths


def _candidate_mask(score, candidate_block_indices, candidate_block_length, block_size):
    """Boolean key mask for the blocks a row selected, as the consumer expects."""
    batch_size, sequence_length, key_length = score.shape
    flat_indices = candidate_block_indices.reshape(batch_size * sequence_length, candidate_block_indices.shape[-1])
    lengths = candidate_block_length.reshape(batch_size * sequence_length).long()
    num_blocks = (key_length + block_size - 1) // block_size
    valid = torch.arange(flat_indices.shape[-1], device=score.device) < lengths[:, None]
    valid = valid & (flat_indices >= 0) & (flat_indices < num_blocks)
    mask = torch.zeros(batch_size * sequence_length, num_blocks + 1, dtype=torch.bool, device=score.device)
    mask.scatter_(-1, flat_indices.long().masked_fill(~valid, num_blocks), True)
    return (
        mask[:, :num_blocks]
        .repeat_interleave(block_size, dim=-1)[:, :key_length]
        .reshape(batch_size, sequence_length, key_length)
    )


def select_compressed_keys(
    query: torch.Tensor,
    key: torch.Tensor,
    head_weights: torch.Tensor,
    *,
    topk: int,
    compress_ratio: int,
    index_offset: int,
    attention_mask: torch.Tensor | None,
    query_start: int | None = None,
    reference_decode: bool = False,
    reference_segment: bool = False,
    candidate_topk_blocks: int = -1,
    candidate_block_size: int = -1,
    candidate_block_indices: torch.Tensor | None = None,
    candidate_block_length: torch.Tensor | None = None,
    score_dtype: torch.dtype | None = None,
    selection_tiles: tuple[int, int] | None = None,
    stable: bool | None = None,
    sort_by_position: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Causal compressed top-k, the eager semantics of QuantLightningIndexer.

    ``query`` is ``[B, S, H, D]``, ``key`` is ``[B, K, D]``, ``head_weights`` is
    ``[B, S, H]``. Returns ``[B, S, topk]`` with valid indices before ``-1``;
    with candidate blocks it also returns block ids and lengths.
    Position-sorted, uncast calls with implicit stability and an explicit
    query start or reference flag retain model semantics without row masking
    or top-k padding. Full-sequence calls with no reference flags retain the
    fused fallback's row mask, padded width and candidate-score validity.
    """
    batch_size, sequence_length, _, _ = query.shape
    model_reference = (
        stable is None
        and score_dtype is None
        and sort_by_position
        and (query_start is not None or reference_decode or reference_segment)
    )
    if model_reference:
        attention_mask = None
        topk = min(topk, key.shape[1])
        if query_start is None or reference_decode or reference_segment:
            # The original non-CP model selected over the entire key pool.
            selection_tiles = None
    if stable is None:
        stable = query_start is not None and not (reference_decode or reference_segment)
    if not stable and selection_tiles is not None:
        # Full-pool TopK preserves the legacy tie choices, including candidate masking.
        selection_tiles = (
            None
            if sort_by_position or candidate_topk_blocks > 0 or candidate_block_indices is not None
            else (128, max(1, key.shape[1]))
        )
    if score_dtype is not None:
        query, key = query.to(score_dtype), key.to(score_dtype)
    if selection_tiles is not None:
        return _select_tiled(
            query,
            key,
            head_weights,
            topk,
            compress_ratio,
            index_offset,
            attention_mask,
            query_start or 0,
            candidate_topk_blocks,
            candidate_block_size,
            candidate_block_indices,
            candidate_block_length,
            selection_tiles,
            stable,
            sort_by_position,
        )
    score = torch.einsum("bshd,btd->bsht", query.float(), key.float())
    score = (score.relu_() * head_weights.float().unsqueeze(-1)).sum(dim=2)
    visible = (
        ((torch.arange(1, sequence_length + 1, device=query.device) + (query_start or 0)) // compress_ratio)
        .unsqueeze(0)
        .unsqueeze(-1)
    )
    if model_reference and reference_decode:
        visible = torch.full_like(visible, key.shape[1])
    score = score.masked_fill(torch.arange(key.shape[1], device=query.device) >= visible, -torch.inf)
    valid_rows = (
        torch.ones(batch_size, sequence_length, dtype=torch.bool, device=query.device)
        if attention_mask is None
        else attention_mask.to(torch.bool)
    )
    score = score.masked_fill(~valid_rows.unsqueeze(-1), -torch.inf)
    candidates = candidate_lengths = None
    if candidate_block_indices is not None:
        block_mask = _candidate_mask(score, candidate_block_indices, candidate_block_length, candidate_block_size)
        score = score.masked_fill(~block_mask, -torch.inf)
    elif candidate_topk_blocks > 0:
        candidates, candidate_lengths = _candidate_blocks(
            score,
            visible.squeeze(-1).expand(batch_size, sequence_length),
            candidate_topk_blocks,
            candidate_block_size,
            stable,
        )
        candidates = candidates.masked_fill(~valid_rows.reshape(-1, 1, 1), -1)
        candidate_lengths = candidate_lengths.masked_fill(~valid_rows.reshape(-1, 1), 0)
    width = min(topk, key.shape[1])
    selected = (
        score.argsort(dim=-1, descending=True, stable=True)[..., :width]
        if stable
        else score.topk(width, dim=-1, sorted=not sort_by_position).indices
    )
    if sort_by_position:
        selected = selected.sort(dim=-1).values
    valid = (
        selected < visible
        if model_reference and (query_start is None or reference_decode or reference_segment)
        else score.gather(-1, selected) > -torch.inf
    )
    selected = torch.where(valid, selected + index_offset, -1)
    selected = selected.masked_fill(~valid_rows.unsqueeze(-1), -1)
    order = torch.argsort(selected < 0, dim=-1, stable=True)
    selected = selected.gather(-1, order)
    indices = torch.nn.functional.pad(selected, (0, topk - width), value=-1)
    return indices.int(), candidates, candidate_lengths


def _merge_topk(scores, positions, new_scores, new_positions, count, stable=True):
    if scores is not None:
        new_scores = torch.cat((scores, new_scores), dim=-1)
        new_positions = torch.cat((positions, new_positions), dim=-1)
    order = (
        new_scores.argsort(dim=-1, descending=True, stable=True)[..., :count]
        if stable
        else new_scores.topk(min(count, new_scores.shape[-1]), dim=-1).indices
    )
    return new_scores.gather(-1, order), new_positions.gather(-1, order)


@torch.no_grad()
def _select_tiled(
    query,
    key,
    weights,
    topk,
    ratio,
    offset,
    mask,
    start,
    blocks,
    block_size,
    candidates,
    lengths,
    tiles,
    stable,
    sort_by_position,
):
    batch, length = query.shape[:2]
    key_count = key.shape[1]
    count = min(topk, key_count)
    query_tile, key_tile = tiles
    if query_tile <= 0 or key_tile <= 0:
        raise ValueError("selection_tiles must be positive")
    if blocks > 0 and key_tile % block_size:
        raise ValueError("key tile must be divisible by candidate_block_size")
    block_count = min(blocks, (key_count + block_size - 1) // block_size) if blocks > 0 else 0
    selected_parts, candidate_parts = [], []
    if candidates is not None:
        candidates = candidates.reshape(batch, length, candidates.shape[-1])
        lengths = lengths.reshape(batch, length, 1)
    for begin in range(0, length, query_tile):
        end = min(begin + query_tile, length)
        local_q, local_w = query[:, begin:end], weights[:, begin:end]
        visible = (torch.arange(start + begin + 1, start + end + 1, device=query.device) // ratio).view(1, -1, 1)
        if candidates is not None and key_count:
            block_ids = candidates[:, begin:end]
            positions = (block_ids.unsqueeze(-1) * block_size + torch.arange(block_size, device=query.device)).flatten(
                -2
            )
            valid_blocks = torch.arange(block_ids.shape[-1], device=query.device) < lengths[:, begin:end]
            valid_blocks = valid_blocks & (block_ids >= 0)
            valid = valid_blocks.repeat_interleave(block_size, dim=-1) & (positions < key_count) & (positions < visible)
            safe = positions.clamp(0, key_count - 1).long()
            selected_k = key[torch.arange(batch, device=query.device).view(batch, 1, 1), safe]
            per_head = torch.einsum("bshd,bstd->bsht", local_q.float(), selected_k.float())
            scores = (per_head.relu_() * local_w.float().unsqueeze(-1)).sum(2).masked_fill(~valid, -torch.inf)
            values, selected = _merge_topk(None, None, scores, positions, min(count, scores.shape[-1]), stable)
        else:
            values = selected = block_scores = block_positions = None
            for key_start in range(0, key_count, key_tile):
                key_end = min(key_start + key_tile, key_count)
                scores = torch.einsum("bshd,btd->bsht", local_q.float(), key[:, key_start:key_end].float())
                scores = (scores.relu_() * local_w.float().unsqueeze(-1)).sum(2)
                positions = torch.arange(key_start, key_end, device=query.device).view(1, 1, -1)
                scores = scores.masked_fill(positions >= visible, -torch.inf)
                values, selected = _merge_topk(values, selected, scores, positions.expand_as(scores), count, stable)
                if blocks > 0:
                    pooled = torch.nn.functional.pad(scores, (0, -(key_end - key_start) % block_size), value=-torch.inf)
                    pooled = pooled.unflatten(-1, (-1, block_size)).amax(-1)
                    block_ids = torch.arange(
                        key_start // block_size, key_start // block_size + pooled.shape[-1], device=query.device
                    ).view(1, 1, -1)
                    pooled = pooled.masked_fill(block_ids == (visible - 1) // block_size, torch.inf)
                    block_scores, block_positions = _merge_topk(
                        block_scores, block_positions, pooled, block_ids.expand_as(pooled), block_count, stable
                    )
            if blocks > 0:
                chosen = (
                    torch.where(block_scores > -torch.inf, block_positions, -1)
                    if block_scores is not None
                    else query.new_empty((batch, end - begin, 0), dtype=torch.int32)
                )
                chosen = chosen.masked_fill(chosen < 0, key_count).sort(-1).values
                candidate_parts.append(chosen.masked_fill(chosen == key_count, -1).int())
        if selected is None:
            selected = query.new_empty((batch, end - begin, 0), dtype=torch.int32)
        else:
            selected = torch.where(values > -torch.inf, selected + offset, -1)
        if sort_by_position:
            padding = torch.iinfo(torch.int32).max
            selected = selected.masked_fill(selected < 0, padding).sort(-1).values
            selected = selected.masked_fill(selected == padding, -1)
        selected_parts.append(torch.nn.functional.pad(selected, (0, topk - selected.shape[-1]), value=-1).int())
    indices = (
        torch.cat(selected_parts, dim=1) if selected_parts else query.new_empty((batch, 0, topk), dtype=torch.int32)
    )
    candidate_ids = candidate_lengths = None
    if blocks > 0:
        candidate_ids = (
            torch.cat(candidate_parts, dim=1).reshape(batch * length, 1, block_count)
            if candidate_parts
            else query.new_empty((0, 1, block_count), dtype=torch.int32)
        )
        candidate_lengths = (candidate_ids >= 0).sum(-1).int()
    if mask is not None:
        indices = indices.masked_fill(~mask.bool().unsqueeze(-1), -1)
        if candidate_ids is not None:
            candidate_ids = candidate_ids.masked_fill(~mask.bool().reshape(-1, 1, 1), -1)
            candidate_lengths = candidate_lengths.masked_fill(~mask.bool().reshape(-1, 1), 0)
    return indices, candidate_ids, candidate_lengths
