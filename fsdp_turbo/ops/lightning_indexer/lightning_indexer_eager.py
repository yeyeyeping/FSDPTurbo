# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Portable eager implementations for the lightning indexer operators."""

import torch

from fsdp_turbo.ops.registry import register_op


def _selected_mask(indices: torch.Tensor, key_length: int) -> torch.Tensor:
    """Decode -1-padded key indices into a shared boolean mask."""
    selected = torch.zeros((*indices.shape[:-1], key_length + 1), device=indices.device, dtype=torch.bool)
    selected.scatter_(-1, indices.long().masked_fill(indices < 0, key_length), True)
    return selected[..., :key_length]


@register_op("lightning_indexer_topk", "eager")
def lightning_indexer_topk_eager(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    topk: int,
    cu_seqlens: torch.Tensor | None = None,
    *,
    position_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    return_scores: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Return document-local causal top-k indices for BSND or unpadded TND."""
    if cu_seqlens is not None:
        if position_ids is not None or attention_mask is not None or return_scores:
            raise ValueError("TND top-k does not support the prefix/mask/score extensions.")
        boundaries = cu_seqlens.tolist()
        return torch.cat(
            [
                lightning_indexer_topk_eager(
                    query[start:end].unsqueeze(0), key[start:end].unsqueeze(0), weights[start:end].unsqueeze(0), topk
                ).squeeze(0)
                for start, end in zip(boundaries[:-1], boundaries[1:])
            ]
        )
    key = key.squeeze(2) if key.dim() == 4 and key.shape[2] == 1 else key
    if position_ids is not None or attention_mask is not None or return_scores:
        return _lightning_indexer_topk_reference(query, key, weights, topk, position_ids, attention_mask, return_scores)
    scores = torch.einsum("bshd,bnd->bshn", query.float(), key.float()).relu()
    scores = torch.einsum("bsh,bshn->bsn", weights.float(), scores)
    sequence, key_length = query.shape[1], key.shape[1]
    visible = (
        torch.arange(sequence, device=query.device)[:, None] >= torch.arange(key_length, device=query.device)[None, :]
    )
    scores = scores.masked_fill(~visible, -torch.inf)
    indices = torch.argsort(scores, dim=-1, descending=True, stable=True)[..., : min(topk, key_length)]
    selected = visible[None, :, :].expand_as(scores).gather(-1, indices)
    indices = indices.masked_fill(~selected, -1).to(torch.int32)
    return torch.nn.functional.pad(indices, (0, topk - indices.shape[-1]), value=-1).unsqueeze(2)


def _lightning_indexer_topk_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    topk: int,
    position_ids: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    return_scores: bool,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Select prefix-aware top-k keys and optionally return their scores.

    ``key`` is [B, T, D]; ``query``/``weights`` are [B, S, H, D]/[B, S, H].
    ``position_ids`` gives each query its global causal bound, and a 2-D or
    additive mask masks padded or otherwise invisible keys.
    """
    index_scores = torch.matmul(query.float(), key.float().transpose(-1, -2).unsqueeze(1)).relu()
    index_scores = torch.matmul(weights.float().unsqueeze(-2), index_scores).squeeze(-2)  # [B, S, T]
    if position_ids is None:
        position_ids = torch.arange(index_scores.shape[1], device=index_scores.device).expand(index_scores.shape[0], -1)
    key_positions = torch.arange(index_scores.shape[-1], device=index_scores.device)
    causal = key_positions[None, None, :] > position_ids[:, :, None]
    index_scores = index_scores.masked_fill(causal, float("-inf"))
    if attention_mask is not None:
        if attention_mask.dim() == 2:
            padding = attention_mask if attention_mask.dtype == torch.bool else attention_mask > 0
            index_scores = index_scores.masked_fill(~padding[:, None, :], float("-inf"))
        else:
            mask = attention_mask[:, 0] if attention_mask.dim() == 4 else attention_mask
            index_scores = index_scores + mask
    width = min(topk, index_scores.shape[-1])
    topk_score, topk_indices = index_scores.topk(width, dim=-1)
    if width < topk:
        pad = topk - width
        topk_indices = torch.nn.functional.pad(topk_indices, (0, pad), value=-1)
        topk_score = torch.nn.functional.pad(topk_score, (0, pad), value=float("-inf"))
    indices = topk_indices.to(torch.int32).unsqueeze(-2)
    scores = topk_score.unsqueeze(-2)
    return (indices, scores) if return_scores else indices


# Keep the dense reference for lengths whose intermediates fit; larger score
# tensors switch to the row-chunked path (same value and gradients).
_DENSE_KL_LIMIT_BYTES = 4 * 1024**3
# Transient-memory budget (fp32 gathered keys) per chunk row-block.
_KL_CHUNK_BYTES = 512 * 1024 * 1024


@register_op("lightning_indexer_kl_loss", "eager")
def lightning_indexer_kl_loss_eager(
    query_index: torch.Tensor,
    key_index: torch.Tensor,
    weights: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    query_rope: torch.Tensor | None,
    key_rope: torch.Tensor | None,
    indices: torch.Tensor,
    maximum: torch.Tensor | None,
    denominator: torch.Tensor | None,
    scale: float,
    cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean sparse teacher KL for BSND/TND; only indexer features receive gradients."""
    if cu_seqlens is not None:
        boundaries = cu_seqlens.tolist()
        tensors = (query_index, key_index, weights, query, key, query_rope, key_rope, indices, maximum, denominator)
        return (
            sum(
                lightning_indexer_kl_loss_eager(
                    *(
                        tensor[start:end].unsqueeze(0) if isinstance(tensor, torch.Tensor) else tensor
                        for tensor in tensors
                    ),
                    scale,
                )
                * (end - start)
                for start, end in zip(boundaries[:-1], boundaries[1:])
            )
            / query_index.shape[0]
        )
    key = key.squeeze(2) if key.dim() == 4 and key.shape[2] == 1 else key
    key_index = key_index.squeeze(2) if key_index.dim() == 4 and key_index.shape[2] == 1 else key_index
    indices = indices.squeeze(-2) if indices.dim() == 4 and indices.shape[-2] == 1 else indices
    if key_rope is not None and key_rope.dim() == 4 and key_rope.shape[2] == 1:
        key_rope = key_rope.squeeze(2)
    dense_bytes = (
        max(
            query.shape[0] * query.shape[1] * query.shape[2] * key.shape[1],
            query_index.shape[0] * query_index.shape[1] * query_index.shape[2] * key.shape[1],
        )
        * 4
    )
    args = (query_index, key_index, weights, query, key, query_rope, key_rope, indices, scale)
    if dense_bytes <= _DENSE_KL_LIMIT_BYTES:
        return _kl_loss_dense(*args)
    return _kl_loss_chunked(*args)


def _kl_loss_dense(
    query_index: torch.Tensor,
    key_index: torch.Tensor,
    weights: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    query_rope: torch.Tensor | None,
    key_rope: torch.Tensor | None,
    indices: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Dense masked-support KL reference over the selected top-k positions."""
    selected = _selected_mask(indices, key.shape[1])
    row_valid = selected.any(-1, keepdim=True)
    with torch.no_grad():
        teacher_scores = torch.einsum("bshd,bnd->bshn", query.float(), key.float())
        if query_rope is not None and key_rope is not None:
            teacher_scores = teacher_scores + torch.einsum("bshr,bnr->bshn", query_rope.float(), key_rope.float())
        teacher_scores = teacher_scores * scale
        teacher = teacher_scores.masked_fill(~selected.unsqueeze(2), -torch.inf).softmax(-1).mean(2)
        teacher = torch.where(row_valid, teacher, torch.zeros_like(teacher))
    scores = torch.einsum("bshd,bnd->bshn", query_index.float(), key_index.float()).relu()
    scores = torch.einsum("bsh,bshn->bsn", weights.float(), scores)
    log_probability = scores.masked_fill(~selected, -torch.inf).log_softmax(-1).masked_fill(~selected, 0)
    log_probability = torch.where(row_valid, log_probability, torch.zeros_like(log_probability))
    return (teacher * (teacher.clamp_min(1e-30).log() - log_probability)).sum(-1).mean()


def _kl_loss_chunked(
    query_index: torch.Tensor,
    key_index: torch.Tensor,
    weights: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    query_rope: torch.Tensor | None,
    key_rope: torch.Tensor | None,
    indices: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Row-chunked masked-support KL, equal to :func:`_kl_loss_dense`."""
    seq_len = query_index.shape[1]
    rows_per_chunk = _kl_chunk_rows(indices.shape[-1], key.shape[-1])
    needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query_index, key_index, weights))
    loss_rows = []
    for start in range(0, seq_len, rows_per_chunk):
        rows = slice(start, min(seq_len, start + rows_per_chunk))
        args = (
            query_index[:, rows],
            key_index,
            weights[:, rows],
            indices[:, rows],
            query[:, rows],
            key,
            key_rope,
            query_rope[:, rows] if query_rope is not None else None,
            scale,
        )
        if needs_grad:
            loss_rows.append(torch.utils.checkpoint.checkpoint(_kl_loss_chunk, *args, use_reentrant=False))
        else:
            loss_rows.append(_kl_loss_chunk(*args))
    return torch.cat(loss_rows, dim=1).mean()


def _kl_loss_chunk(
    query_index_rows: torch.Tensor,
    key_index: torch.Tensor,
    weights_rows: torch.Tensor,
    indices_rows: torch.Tensor,
    query_rows: torch.Tensor,
    key: torch.Tensor,
    key_rope: torch.Tensor | None,
    query_rope_rows: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    """Masked-support KL rows for one query chunk, summed over the top-k dim -> [B, C]."""
    batch, rows, topk_size = indices_rows.shape
    valid = (indices_rows >= 0) & (indices_rows < key.shape[1])
    safe = indices_rows.clamp_min(0).long()
    row_valid = valid.any(-1, keepdim=True)
    with torch.no_grad():
        key_width = key.shape[-1]
        flat = safe.reshape(batch, rows * topk_size, 1).expand(batch, rows * topk_size, key_width)
        key_topk = torch.gather(key, 1, flat).reshape(batch, rows, topk_size, key_width).float()
        main_scores = torch.matmul(query_rows.float(), key_topk.transpose(-1, -2))
        if query_rope_rows is not None and key_rope is not None:
            rope_width = key_rope.shape[-1]
            rope_flat = safe.reshape(batch, rows * topk_size, 1).expand(batch, rows * topk_size, rope_width)
            rope_topk = torch.gather(key_rope, 1, rope_flat).reshape(batch, rows, topk_size, rope_width).float()
            main_scores = main_scores + torch.matmul(query_rope_rows.float(), rope_topk.transpose(-1, -2))
        main_scores = main_scores * scale
        teacher = main_scores.masked_fill(~valid.unsqueeze(2), -torch.inf).softmax(-1).mean(2)
        teacher = torch.where(row_valid, teacher, torch.zeros_like(teacher))
    index_width = key_index.shape[-1]
    index_flat = safe.reshape(batch, rows * topk_size, 1).expand(batch, rows * topk_size, index_width)
    key_index_topk = torch.gather(key_index, 1, index_flat).reshape(batch, rows, topk_size, index_width).float()
    index_scores = torch.matmul(query_index_rows.float(), key_index_topk.transpose(-1, -2)).relu()
    index_scores = torch.matmul(weights_rows.float().unsqueeze(-2), index_scores).squeeze(-2)
    log_probability = index_scores.masked_fill(~valid, -torch.inf).log_softmax(-1).masked_fill(~valid, 0)
    log_probability = torch.where(row_valid, log_probability, torch.zeros_like(log_probability))
    return (teacher * (teacher.clamp_min(1e-30).log() - log_probability)).sum(-1)


def _kl_chunk_rows(topk_size: int, key_width: int) -> int:
    rows = _KL_CHUNK_BYTES // (topk_size * key_width * 4)
    return max(1, rows)


@register_op("lightning_indexer_compressed_topk", "eager")
def lightning_indexer_compressed_topk_eager(
    query: torch.Tensor,
    compressed_kv: torch.Tensor,
    weights: torch.Tensor,
    topk: int,
    *,
    compress_ratio: int,
    layout: str,
) -> torch.Tensor:
    """Score visible compressed keys in query blocks and pad invalid indices."""
    batch, length = query.shape[:2]
    key_length = compressed_kv.shape[1]
    width = min(topk, key_length)
    if not width or not length:
        return torch.full((batch, length, topk), -1, dtype=torch.int32, device=query.device)

    key = compressed_kv.to(torch.bfloat16).float()
    key_positions = torch.arange(key_length, device=query.device)
    blocks = []
    for start in range(0, length, 128):
        stop = min(start + 128, length)
        query_block = query[:, start:stop].to(torch.bfloat16).float()
        scores = torch.einsum("bshd,bkd->bshk", query_block, key).relu_()
        scores = (scores * weights[:, start:stop].float().unsqueeze(-1)).sum(dim=2)
        visible = torch.arange(start + 1, stop + 1, device=query.device) // compress_ratio
        allowed = key_positions < visible.unsqueeze(-1)
        indices = scores.masked_fill(~allowed, -torch.inf).topk(width).indices
        blocks.append(indices.masked_fill(~allowed.expand_as(scores).gather(-1, indices), -1).int())
    return torch.nn.functional.pad(torch.cat(blocks, dim=1), (0, topk - width), value=-1)
