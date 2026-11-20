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
"""Contiguous BSND KV-AllGather training for DeepSeek-V4.1.

Q and hidden states stay local. Original KV, compressed KV and index K use
global sequence coordinates. Window-only BSND attention crops raw KV after gathering.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from fsdp_turbo.distributed.context_parallel.kv_allgather.utils import kv_allgather
from fsdp_turbo.ops.lightning_indexer import fused_lightning_indexer
from fsdp_turbo.ops.sparse_attention import indexed_sparse_attention
from fsdp_turbo.ops.sparse_indexer_loss import record_indexer_gradient
from .indexer import _compute_index_score, canonical_index_order
from .layers import apply_rotary_emb
from .runtime import ContextParallelAttentionState

if TYPE_CHECKING:
    from .adapter import DeepseekV41ForCausalLMAdapter
    from .attention import Attention
    from .image_processor import ImageInput
    from .model_args import ModelArgs


def validate_sequence_length(length: int, cp_size: int, args: ModelArgs) -> None:
    """Require equal contiguous shards aligned with each layer's compression ratio."""
    if cp_size < 1 or length <= 0 or length > args.max_seq_len or length % cp_size:
        raise ValueError("DeepSeek-V4.1 CP requires a non-empty sequence <= max_seq_len divisible by CP size.")
    if any(ratio > 1 and (length // cp_size) % ratio for ratio in args.compress_ratios[: args.n_layers]):
        raise ValueError("DeepSeek-V4.1 CP local sequence length must be divisible by every compression ratio.")


def prepare_cp_inputs(
    adapter: DeepseekV41ForCausalLMAdapter,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    labels: torch.Tensor | None,
    images: list[list[ImageInput]] | None,
    token_types: torch.Tensor | None,
) -> tuple[torch.Tensor, slice, torch.Tensor, torch.Tensor | None]:
    """Validate all ranks before data collectives and return Engram hash inputs.

    Text inputs are contiguous shards. Image batches retain complete token IDs,
    image coordinates and token types until fusion in the backbone. Labels are
    always complete and unshifted. Returns the hash input ids, the local row
    slice into their hashed output, the complete padding mask for labels and a
    hash mask aligned one-to-one with the hash inputs (``None`` when Engram
    hashing is disabled). Invalid rank metadata raises before collectives that
    require matching sequence shapes.

    For text shards the hash inputs carry only the left neighbour's n-gram halo
    instead of the fully gathered sequence, so the hash mask prepends a halo
    column rather than spanning the complete sequence.
    """
    group = adapter._kv_cp_group
    size, rank = dist.get_world_size(group), dist.get_rank(group)
    # A fixed-size collective also detects unequal shards before all_gather(KV).
    shape = tuple(input_ids.shape)
    batch, length = shape if len(shape) == 2 else (-1, -1)
    complete = images is not None
    total = length if complete else length * size
    local_length = total // size
    valid = batch > 0 and length > 0 and total % size == 0
    valid = valid and (token_types is None if not complete else token_types.shape == input_ids.shape)
    if complete:
        valid = valid and len(images) == batch
    if attention_mask is not None:
        valid = valid and attention_mask.shape == input_ids.shape
        valid = valid and bool(((attention_mask == 0) | (attention_mask == 1)).all())
        if complete:
            valid = valid and not bool((~attention_mask[:, :-1].bool() & attention_mask[:, 1:].bool()).any())
    if position_ids is not None:
        start = 0 if complete else rank * max(length, 0)
        expected = torch.arange(start, start + max(length, 0), device=input_ids.device)
        valid = valid and position_ids.ndim == 2 and position_ids.shape[0] in (1, batch)
        valid = valid and position_ids.shape[-1] == length and bool((position_ids == expected).all())
    valid = valid and (labels is None or tuple(labels.shape) == (batch, total))
    status = torch.tensor(
        [batch, length, int(valid), int(labels is not None), int(attention_mask is not None), int(complete)],
        device=input_ids.device,
    )
    statuses = [torch.empty_like(status) for _ in range(size)]
    dist.all_gather(statuses, status, group=group)
    if any(not torch.equal(item, status) for item in statuses) or not valid:
        raise ValueError(
            "DeepSeek-V4.1 CP requires equal text shards or complete image batches, global contiguous "
            "position_ids and complete unshifted labels on every rank."
        )
    validate_sequence_length(total, size, adapter.model_args)
    if not adapter.training:
        raise ValueError("DeepSeek-V4.1 KV-AllGather currently supports training mode only.")
    local_mask = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
    if complete:
        full_mask = local_mask
    else:
        masks = [torch.empty_like(local_mask) for _ in range(size)]
        dist.all_gather(masks, local_mask.contiguous(), group=group)
        full_mask = torch.cat(masks, dim=1)
    if not complete and bool((~full_mask[:, :-1] & full_mask[:, 1:]).any()):
        raise ValueError("DeepSeek-V4.1 CP supports right padding only; left padding and mask holes are unsupported.")
    hash_state = adapter.model.engram_hash
    if hash_state is None:
        return input_ids, slice(None), full_mask, None
    if complete:
        # Image batches carry the complete token sequence on every rank, so no
        # boundary exchange is needed; token_types masks out image spans.
        hash_mask = local_mask if token_types is None else local_mask & (token_types < 0)
        return input_ids, slice(rank * local_length, (rank + 1) * local_length), full_mask, hash_mask
    # An n-gram ending in this shard looks back at most max_ngram_size-1 tokens,
    # so exchanging the left neighbour's halo replaces the full sequence
    # all-gather. Right-only padding was validated above, which makes every
    # halo token from the left neighbour valid; rank 0 fills its halo with the
    # Engram pad id and keeps it unmasked, hashing like a regular pad token.
    halo_size = hash_state.layout.max_ngram_size - 1
    hash_input_ids, hash_slice = exchange_cp_hash_inputs_halo(
        input_ids, halo_size, adapter.model_args.engram_pad_id, group
    )
    halo_mask = input_ids.new_ones((batch, halo_size), dtype=torch.bool)
    hash_mask = torch.cat((halo_mask, local_mask), dim=1)
    return hash_input_ids, hash_slice, full_mask, hash_mask


def exchange_cp_hash_inputs_halo(
    input_ids: torch.Tensor, halo_size: int, pad_id: int, group: dist.ProcessGroup
) -> tuple[torch.Tensor, slice]:
    """Exchange only the left-neighbour boundary tokens before Engram n-gram hashing.

    Each rank sends the last ``halo_size`` ids of its shard to rank + 1 in one
    variable all-to-all and prepends the received halo to its local shard.
    Rank 0 has no left neighbour and fills its halo with ``pad_id``, the same
    token ``NgramHashState`` substitutes when a look-back crosses the start of
    the sequence. Hashing ``[halo | local]`` and slicing the local rows is
    therefore bitwise equal to hashing the fully gathered sequence, while the
    exchanged payload stays at ``halo_size`` ids regardless of CP size.

    Args:
        input_ids: Local contiguous shard, shape ``[batch, local_length]``.
        halo_size: Boundary token count, ``max_ngram_size - 1``.
        pad_id: Raw Engram pad token id; the hash state maps it to its compressed id.
        group: Contiguous CP group whose group rank equals the shard order.

    Returns:
        ``(hash_input_ids, local_slice)`` with ``hash_input_ids`` shaped
        ``[batch, halo_size + local_length]`` and the slice selecting local rows.
    """
    size, rank = dist.get_world_size(group), dist.get_rank(group)
    batch, length = input_ids.shape
    send_sizes = [0] * size
    recv_sizes = [0] * size
    if rank + 1 < size:
        send_sizes[rank + 1] = batch * halo_size
    if rank > 0:
        recv_sizes[rank - 1] = batch * halo_size
    if rank + 1 < size:
        boundary = input_ids[:, -halo_size:].reshape(-1).contiguous()
    else:
        boundary = input_ids.new_empty(0)
    halo_flat = input_ids.new_empty(sum(recv_sizes))
    dist.all_to_all_single(
        halo_flat,
        boundary,
        output_split_sizes=recv_sizes,
        input_split_sizes=send_sizes,
        group=group,
    )
    if rank == 0:
        halo = input_ids.new_full((batch, halo_size), pad_id)
    else:
        halo = halo_flat.view(batch, halo_size)
    return torch.cat((halo, input_ids), dim=1), slice(halo_size, halo_size + length)


def _topk_by_position(scores: torch.Tensor, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Select CP keys by score, breaking exact ties by ascending global position."""
    indices = scores.argsort(dim=-1, descending=True, stable=True)[..., :count]
    return scores.gather(-1, indices), indices


def _select_candidate_blocks(
    logits: torch.Tensor, visible: torch.Tensor, topk_blocks: int, block_size: int
) -> torch.Tensor:
    """Select CP candidate blocks with deterministic ties and discard masked blocks."""
    width = logits.size(-1)
    scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    newest = (visible - 1) // block_size
    scores = scores.masked_fill(torch.arange(scores.size(-1), device=logits.device) == newest, torch.inf)
    values, indices = _topk_by_position(scores, min(topk_blocks, scores.size(-1)))
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, indices, values > -torch.inf)
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


def _merge_index_topk(
    scores: torch.Tensor | None,
    positions: torch.Tensor | None,
    new_scores: torch.Tensor,
    new_positions: torch.Tensor,
    count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep exact score order with ascending global position breaking ties."""
    if scores is not None:
        new_scores = torch.cat((scores, new_scores), dim=-1)
        new_positions = torch.cat((positions, new_positions), dim=-1)
    order = new_scores.argsort(dim=-1, descending=True, stable=True)[..., :count]
    return new_scores.gather(-1, order), new_positions.gather(-1, order)


@torch.no_grad()
def _stream_indexer_forward(indexer, q, index_k, weights, start, total, candidates):
    """Select local CP rows without materializing local-query x global-key scores.

    Candidate source layers return compact block IDs rather than a dense mask.
    The consumer expands only its current query tile's candidate blocks.
    """
    batch, length = q.shape[:2]
    ratio = indexer.compress_ratio
    key_count = total // ratio
    top_count = min(indexer.index_topk, key_count)
    block_size = indexer.candidate_block_size
    candidate_count = (
        min(indexer.candidate_topk_blocks, (key_count + block_size - 1) // block_size)
        if indexer.is_candidate_source
        else 0
    )
    plan = indexer.chunking_plan
    query_tile = plan.candidate_query_tile if indexer.uses_candidates else plan.index_query_tile
    selected_parts = []
    candidate_parts = []

    for query_start in range(0, length, query_tile):
        query_end = min(query_start + query_tile, length)
        local_q = q[:, query_start:query_end]
        local_weights = weights[:, query_start:query_end]
        visible = (torch.arange(start + query_start + 1, start + query_end + 1, device=q.device) // ratio).view(
            1, -1, 1
        )

        if indexer.uses_candidates:
            block_ids = candidates[:, query_start:query_end]
            positions = (block_ids.unsqueeze(-1) * block_size + torch.arange(block_size, device=q.device)).flatten(-2)
            valid = (block_ids.unsqueeze(-1) >= 0).expand(-1, -1, -1, block_size).flatten(-2)
            valid = valid & (positions < key_count) & (positions < visible)
            safe_positions = positions.clamp(0, key_count - 1).long()
            batch_ids = torch.arange(batch, device=q.device).view(batch, 1, 1)
            selected_k = index_k[batch_ids, safe_positions]
            per_head = torch.einsum("bshd,bstd->bsht", local_q.float(), selected_k.float())
            local_scores = (per_head.relu_() * local_weights.float().unsqueeze(-1)).sum(dim=2)
            local_scores.masked_fill_(~valid, -torch.inf)
            selected_scores, order = _topk_by_position(local_scores, min(top_count, local_scores.shape[-1]))
            selected_positions = positions.gather(-1, order)
            selected_positions = torch.where(selected_scores > -torch.inf, selected_positions + total, -1)
            if selected_positions.shape[-1] < top_count:
                selected_positions = F.pad(selected_positions, (0, top_count - selected_positions.shape[-1]), value=-1)
        else:
            best_scores = best_positions = None
            block_scores = block_positions = None
            for key_start in range(0, key_count, plan.index_key_tile):
                key_end = min(key_start + plan.index_key_tile, key_count)
                tile_scores = _compute_index_score(local_q, index_k[:, key_start:key_end], local_weights)
                key_positions = torch.arange(key_start, key_end, device=q.device).view(1, 1, -1)
                tile_scores.masked_fill_(key_positions >= visible, -torch.inf)
                key_positions = key_positions.expand(batch, query_end - query_start, -1)
                best_scores, best_positions = _merge_index_topk(
                    best_scores, best_positions, tile_scores, key_positions, top_count
                )
                if indexer.is_candidate_source:
                    padded = F.pad(tile_scores, (0, -(key_end - key_start) % block_size), value=-torch.inf)
                    tile_blocks = padded.unflatten(-1, (-1, block_size)).amax(dim=-1)
                    block_ids = torch.arange(
                        key_start // block_size, key_start // block_size + tile_blocks.shape[-1], device=q.device
                    ).view(1, 1, -1)
                    newest = (visible - 1) // block_size
                    tile_blocks.masked_fill_(block_ids == newest, torch.inf)
                    block_ids = block_ids.expand(batch, query_end - query_start, -1)
                    block_scores, block_positions = _merge_index_topk(
                        block_scores, block_positions, tile_blocks, block_ids, candidate_count
                    )
            selected_positions = torch.where(best_scores > -torch.inf, best_positions + total, -1)
            if indexer.is_candidate_source:
                candidate_parts.append(
                    torch.where(block_scores > -torch.inf, block_positions, -1).sort(dim=-1).values.int()
                )

        selected_parts.append(canonical_index_order(selected_positions).int())

    if indexer.is_candidate_source:
        candidates = torch.cat(candidate_parts, dim=1)
    return torch.cat(selected_parts, dim=1), candidates


def _indexer_forward(
    indexer,
    hidden_states,
    query_latent,
    latent,
    rotary_freqs,
    start,
    total,
    group,
    index_k,
    candidates,
    *,
    attention_mask=None,
):
    ratio, rope_head_dim = indexer.compress_ratio, indexer.rope_head_dim
    length = hidden_states.shape[1]
    if indexer.owns_k:
        k = indexer.k_norm(indexer.wk(latent))
        apply_rotary_emb(k[..., -rope_head_dim:], rotary_freqs[start : start + length : ratio])
        index_k = kv_allgather(k, group, gather_dim=1)
    q = indexer.wq_b(query_latent).unflatten(-1, (indexer.n_local_heads, indexer.index_head_dim))
    apply_rotary_emb(q[..., -rope_head_dim:], rotary_freqs[start : start + length])
    weights = indexer.weights_proj(hidden_states) * (indexer.softmax_scale * indexer.n_heads**-0.5)
    if indexer.use_fused_lightning_indexer:
        candidate_ids, candidate_lengths = candidates if indexer.uses_candidates else (None, None)
        # The quantized kernel right-aligns local Q to this prefix. Its output addresses
        # [original KV | compressed KV], so the output offset is the global sequence length.
        indices, block_ids, block_lengths = fused_lightning_indexer(
            q,
            index_k[:, : (start + length) // ratio],
            weights,
            query_start=start,
            topk=indexer.index_topk,
            compress_ratio=ratio,
            index_offset=total,
            attention_mask=attention_mask,
            page_size=indexer.lightning_indexer_page_size,
            candidate_topk_blocks=indexer.candidate_topk_blocks if indexer.is_candidate_source else -1,
            candidate_block_size=(
                indexer.candidate_block_size if indexer.is_candidate_source or indexer.uses_candidates else -1
            ),
            candidate_block_indices=candidate_ids,
            candidate_block_length=candidate_lengths,
        )
        if attention_mask is not None:
            indices = indices.masked_fill(~attention_mask.bool().unsqueeze(-1), -1)
            if block_lengths is not None:
                block_lengths = block_lengths.masked_fill(~attention_mask.bool().reshape_as(block_lengths), 0)
        if indexer.is_candidate_source:
            candidates = (block_ids, block_lengths)
        # SparseFlashMla already canonicalizes each query tile at its call boundary.
        return indices, index_k, candidates, (q, index_k, weights)
    if (
        indexer.stream_indexer_enabled
        and q.shape[0] * length * indexer.n_local_heads * total > indexer.chunking_plan.max_dense_index_elements
    ):
        indices, candidates = _stream_indexer_forward(indexer, q, index_k, weights, start, total, candidates)
        return indices, index_k, candidates, (q, index_k, weights)
    scores = _compute_index_score(q, index_k, weights)
    visible = (torch.arange(start + 1, start + length + 1, device=hidden_states.device) // ratio).unsqueeze(-1)
    scores.masked_fill_(torch.arange(total // ratio, device=hidden_states.device) >= visible, -torch.inf)
    if indexer.is_candidate_source:
        candidates = _select_candidate_blocks(
            scores, visible, indexer.candidate_topk_blocks, indexer.candidate_block_size
        )
    elif indexer.uses_candidates:
        scores = scores.masked_fill(~candidates, -torch.inf)
    selected_scores, indices = _topk_by_position(scores, min(indexer.index_topk, total // ratio))
    indices = torch.where(selected_scores > -torch.inf, indices + total, -1)
    return canonical_index_order(indices).int(), index_k, candidates, (q, index_k, weights)


def _bsnd_kv_slice(kv, start, end):
    rows = kv.narrow(1, start, end - start).contiguous()
    # At B=1 contiguous() can keep the full sequence batch stride; CANN reads the literal stride.
    return rows.view(rows.shape)


def _bsnd_cp_flash_attention(attention, query, kv, window_indices, compress_kv, topk_idxs, prefix_end, *, kv_start=0):
    """Right-align Q and raw KV at global prefix_end; kv starts at global kv_start."""
    ratio = attention.compress_ratio or 1
    compressed_length = prefix_end // ratio if compress_kv is not None else 0
    window_start = 0
    if not attention.compress_ratio:
        window_start = max(0, prefix_end - query.size(1) - attention.window_size + 1)
        if window_start:
            # The eager backend uses explicit indices into this tile's KV.
            window_indices = (window_indices - window_start).clamp_min_(-1)
    relative_indices = None
    if compressed_length:
        # CP top-k addresses [original KV | compressed KV]; the kernel indexes compressed KV alone.
        relative_indices = canonical_index_order(torch.where(topk_idxs >= 0, topk_idxs - kv.size(1), -1))
    return indexed_sparse_attention(
        query.contiguous(),
        _bsnd_kv_slice(kv, window_start - kv_start, prefix_end - kv_start),
        attention.attn_sink,
        window_indices,
        attention.softmax_scale,
        use_sparse_flash_attn=True,
        window_size=attention.window_size,
        compressed_key_value=_bsnd_kv_slice(compress_kv, 0, compressed_length) if compressed_length else None,
        compressed_topk_indices=relative_indices,
        compress_ratio=ratio if compressed_length else 1,
    )


def _tiled_indexed_attention(
    attention, query_latent, kv, indices, rotary_freqs, *, shard_start=0, compress_kv=None, topk_idxs=None
):
    """Recompute Q, attention and output projection per tile from the compact query latent."""
    batch, length = query_latent.shape[:2]
    tile_size = attention.query_tile_size or length
    kv_start = 0
    if attention.use_sparse_flash_attn and not attention.compress_ratio:
        # Share one slice of the gathered KV so only its backward expands to global length.
        kv_start = max(0, shard_start - attention.window_size + 1)
        kv = kv.narrow(1, kv_start, shard_start + length - kv_start)

    def forward_tile(local_latent, local_indices, local_freqs, raw_kv, compressed_kv, compressed_indices, prefix_end):
        local_q = attention.wq_b(local_latent).unflatten(-1, (attention.n_local_heads, attention.head_dim))
        apply_rotary_emb(local_q[..., -attention.rope_head_dim :], local_freqs)
        if attention.use_sparse_flash_attn:
            tile = _bsnd_cp_flash_attention(
                attention,
                local_q,
                raw_kv,
                local_indices,
                compressed_kv,
                compressed_indices,
                prefix_end,
                kv_start=kv_start,
            )
        else:
            tile = indexed_sparse_attention(
                local_q, raw_kv, attention.attn_sink, local_indices, attention.softmax_scale
            )
        tile = tile.clone()
        apply_rotary_emb(tile[..., -attention.rope_head_dim :], local_freqs, True)
        tile = tile.reshape(batch, local_q.shape[1], attention.n_local_groups, -1)
        weight = attention.wo_a.weight.view(attention.n_local_groups, attention.o_lora_rank, -1)
        return attention.wo_b(torch.einsum("bsgd,grd->bsgr", tile, weight).flatten(2))

    if attention.query_tile_size == 0:
        return forward_tile(query_latent, indices, rotary_freqs, kv, compress_kv, topk_idxs, shard_start + length)

    tile_outputs = []
    for start in range(0, length, tile_size):
        end = min(start + tile_size, length)
        tile_output = checkpoint(
            forward_tile,
            query_latent[:, start:end],
            indices[:, start:end],
            rotary_freqs[start:end],
            # Explicit input lets an enclosing block checkpoint release and
            # recompute KV instead of retaining it in this function's closure.
            kv,
            compress_kv,
            topk_idxs[:, start:end] if topk_idxs is not None else None,
            shard_start + end,
            use_reentrant=False,
            preserve_rng_state=False,
        )
        tile_outputs.append(tile_output)
    return torch.cat(tile_outputs, dim=1)


def compute_context_parallel_attention(
    attention: Attention,
    hidden_states: torch.Tensor,
    start_pos: int,
    group: dist.ProcessGroup,
    state: ContextParallelAttentionState | None = None,
    attention_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ContextParallelAttentionState]:
    """Compute local rows and return immutable cross-layer state for checkpoint replay."""
    if start_pos != 0 or not attention.training:
        raise ValueError("DeepSeek-V4.1 CP attention is training-only; decode/cache is unsupported.")
    batch, length, _ = hidden_states.shape
    size, rank = dist.get_world_size(group), dist.get_rank(group)
    start, total = rank * length, size * length
    compress_kv, index_k, topk_idxs, candidates, indexer_inputs = (
        state if state is not None else ContextParallelAttentionState()
    )
    rope_head_dim = attention.rope_head_dim
    rotary_freqs = attention.freqs_cis[start : start + length]
    query_latent = attention.q_norm(attention.wq_a(hidden_states))
    kv = attention.kv_norm(attention.wkv(hidden_states))
    apply_rotary_emb(kv[..., -rope_head_dim:], rotary_freqs)
    kv = kv_allgather(kv, group, gather_dim=1)
    # Build only local rows, in the same order as the non-CP prefill implementation.
    end = torch.arange(start, start + length, device=hidden_states.device).unsqueeze(1)
    indices = (end - attention.window_size + 1).clamp_min(0) + torch.arange(
        min(total, attention.window_size), device=hidden_states.device
    )
    indices = torch.where(indices > end, -1, indices).int().unsqueeze(0).expand(batch, -1, -1)
    if attention.compress_ratio:
        latent = attention.compressor(hidden_states, 0) if attention.is_kv_source else None
        if attention.is_index_source:
            topk_idxs, index_k, candidates, indexer_inputs = _indexer_forward(
                attention.indexer,
                hidden_states,
                query_latent,
                latent,
                attention.freqs_cis,
                start,
                total,
                group,
                index_k,
                candidates,
                **({"attention_mask": attention_mask} if attention.indexer.use_fused_lightning_indexer else {}),
            )
        if latent is not None:
            # Index K was computed from the unrotated latent above. Clone before
            # RoPE so autograd's saved indexer input is never modified in place.
            latent = latent.clone()
            apply_rotary_emb(
                latent[..., -rope_head_dim:], attention.freqs_cis[start : start + length : attention.compress_ratio]
            )
            compress_kv = kv_allgather(latent, group, gather_dim=1)
        if attention.indexer_loss_coeff and torch.is_grad_enabled():
            # The auxiliary indexer teacher needs Q; regular CP attention projects Q per tile.
            with torch.no_grad():
                q = attention.wq_b(query_latent).unflatten(-1, (attention.n_local_heads, attention.head_dim))
                apply_rotary_emb(q[..., -rope_head_dim:], rotary_freqs)
            # CANN's BSND mask counts from query position zero; local CP rows have a global offset.
            relative = torch.where(topk_idxs >= 0, topk_idxs - total, -1)
            record_indexer_gradient(
                q,
                kv,
                compress_kv,
                indices,
                relative,
                indexer_inputs,
                attention.attn_sink,
                attention.softmax_scale,
                attention.compress_ratio,
                False,
                attention_mask,
            )
        else:
            indexer_inputs = None
        if not attention.use_sparse_flash_attn:
            kv = torch.cat((kv, compress_kv), dim=1)
            indices = torch.cat((indices, topk_idxs), dim=-1)
    fused_compressed = attention.use_sparse_flash_attn and attention.compress_ratio
    output = _tiled_indexed_attention(
        attention,
        query_latent,
        kv,
        indices,
        rotary_freqs,
        shard_start=start,
        compress_kv=compress_kv if fused_compressed else None,
        topk_idxs=topk_idxs if fused_compressed else None,
    )
    return output, ContextParallelAttentionState(compress_kv, index_k, topk_idxs, candidates, indexer_inputs)
