# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Ascend C implementations for the lightning indexer operators."""

from functools import lru_cache

import torch

import torch_npu  # allowed: NPU implementation backend of this operator
from fsdp_turbo.ops.registry import register_op
from fsdp_turbo.utils.model import canonical_contiguous


def _cann_ops():
    try:
        from cann_ops_transformer import ops
    except ImportError as error:
        raise ModuleNotFoundError("CANN Lightning Indexer is unavailable") from error
    return ops


def _to_op_layout(compressed_kv, batch_size):
    """Materialize the compressed keys as a [B, T, 1, D] bf16 tensor the op accepts.

    Batch-1 prefix slices of a larger gathered buffer keep stride(0) of the
    full buffer: torch ignores strides of size-1 dimensions, so ``contiguous()``
    would be a no-op and the operator tiling rejects that layout. Flattening to
    2-D first forces a copy whenever the strides are non-standard, and stays a
    free view otherwise.
    """
    compressed_length, head_dim = compressed_kv.shape[1], compressed_kv.shape[2]
    flattened = compressed_kv.reshape(batch_size * compressed_length, head_dim)
    return flattened.view(batch_size, compressed_length, 1, head_dim).to(torch.bfloat16)


@lru_cache(maxsize=8)
def _cached_indexer_metadata(
    num_heads,
    head_dim,
    top_k,
    tail_length,
    batch_size,
    sequence_length,
    compressed_kv_length,
    device,
    *,
    mask_mode,
    compress_rate,
    layout,
):
    """Describe the (B, T, D) key pool and per-batch uncompressed tail lengths.

    ``tail_length`` is the leftover of the uncompressed KV span that the
    compressed pool does not cover (``uncompressed_kv_length % compress_rate``);
    the operator uses it to align each query row to the end of the KV span.
    """
    tail_lengths = torch.full((batch_size,), tail_length, dtype=torch.int32, device=device)
    return _cann_ops().lightning_indexer_metadata(
        num_heads,
        1,
        head_dim,
        top_k,
        batch_size=batch_size,
        max_seqlen_q=sequence_length,
        max_seqlen_k=compressed_kv_length,
        layout_q=layout,
        layout_k=layout,
        mask_mode=mask_mode,
        cmp_ratio=compress_rate,
        cmp_residual_k=tail_lengths,
    )


@register_op("lightning_indexer_compressed_topk", "ascendc", devices=("npu",))
def lightning_indexer_compressed_topk_ascendc(
    query: torch.Tensor,
    compressed_kv: torch.Tensor,
    weights: torch.Tensor,
    topk: int,
    *,
    compress_ratio: int,
    layout: str,
) -> torch.Tensor:
    """Select full-sequence causal compressed-KV indices with CANN."""
    mask_mode = 3
    backend = _cann_ops()
    batch_size, sequence_length = query.shape[0], query.shape[1]
    num_heads, head_dim = query.shape[2], query.shape[3]
    compressed_kv_length = compressed_kv.shape[1]

    effective_top_k = min(topk, compressed_kv_length)
    if not effective_top_k or not sequence_length:
        return torch.full((batch_size, sequence_length, topk), -1, dtype=torch.int32, device=query.device)
    tail_length = sequence_length % compress_ratio
    tail_lengths = torch.full((batch_size,), tail_length, dtype=torch.int32, device=query.device)

    query_input = query.contiguous().to(torch.bfloat16)
    key_input = _to_op_layout(compressed_kv, batch_size)

    metadata = _cached_indexer_metadata(
        num_heads,
        head_dim,
        effective_top_k,
        tail_length,
        batch_size,
        sequence_length,
        compressed_kv_length,
        query.device,
        mask_mode=mask_mode,
        compress_rate=compress_ratio,
        layout=layout,
    )

    sparse_indices, _ = backend.lightning_indexer(
        query_input,
        key_input,
        weights,
        effective_top_k,
        metadata=metadata,
        cmp_residual_k=tail_lengths,
        layout_q=layout,
        layout_k=layout,
        mask_mode=mask_mode,
        cmp_ratio=compress_ratio,
        return_value=1,
    )
    indices = sparse_indices.view(batch_size, sequence_length, effective_top_k)
    return torch.nn.functional.pad(indices, (0, topk - effective_top_k), value=-1)


@register_op("lightning_indexer_topk", "ascendc", devices=("npu",))
def lightning_indexer_topk_ascendc(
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
    """Select causal keys through TorchNPU LI; weights contain the full score scale.

    Uses the installed AscendC operator without a local C++ extension.
    Optional int32 ``cu_seqlens=[0,...,T]`` selects TND and local key indices.
    ``position_ids`` is implicit: ``sparse_mode=3`` aligns the query block with
    the causal key suffix. A padding mask has no kernel input, so it raises
    ``ModuleNotFoundError`` and the caller falls back to the reference path.
    """
    if attention_mask is not None:
        raise ModuleNotFoundError("lightning_indexer_topk has no attention_mask kernel input")
    del position_ids
    if key.dim() == 4 and key.shape[2] == 1:
        # Densify batch-1 prefix slices before squeezing: CANN rejects the
        # size-1 batch stride that PyTorch still reports as contiguous.
        key = canonical_contiguous(key).squeeze(2)
    if return_scores:
        query = canonical_contiguous(query).to(torch.bfloat16)
        key = key.to(torch.bfloat16)
        weights = canonical_contiguous(weights).to(torch.bfloat16)
    layout = "BSND" if cu_seqlens is None else "TND"
    endpoints = None if cu_seqlens is None else cu_seqlens[1:].contiguous()
    indices, scores = torch_npu.npu_lightning_indexer(
        query.contiguous(),
        key.unsqueeze(-2).contiguous(),
        weights.contiguous(),
        actual_seq_lengths_query=endpoints,
        actual_seq_lengths_key=endpoints,
        sparse_count=topk,
        sparse_mode=3,
        layout_query=layout,
        layout_key=layout,
        return_value=return_scores,
    )
    return (indices.to(torch.int32), scores) if return_scores else indices


class _AscendCIndexerKLLoss(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query_index,
        key_index,
        weights,
        query,
        key,
        query_rope,
        key_rope,
        indices,
        maximum,
        denominator,
        scale,
        cu_seqlens,
    ):
        layout = "BSND" if cu_seqlens is None else "TND"
        endpoints = None if cu_seqlens is None else cu_seqlens[1:].tolist()
        stats_dimension = 1 if cu_seqlens is None else 0
        query_grad, key_grad, weight_grad, loss = torch_npu.npu_sparse_lightning_indexer_grad_kl_loss(
            query.detach().contiguous(),
            key.detach().contiguous(),
            query_index.contiguous(),
            key_index.unsqueeze(-2).contiguous(),
            weights.contiguous(),
            indices.contiguous(),
            maximum.unsqueeze(stats_dimension).contiguous(),
            denominator.unsqueeze(stats_dimension).contiguous(),
            scale,
            query_rope=query_rope.detach().contiguous(),
            key_rope=key_rope.detach().contiguous(),
            actual_seq_qlen=endpoints,
            actual_seq_klen=endpoints,
            layout=layout,
            sparse_mode=3,
            pre_tokens=1048576,
            next_tokens=0,
        )
        ctx.save_for_backward(query_grad, key_grad.squeeze(-2), weight_grad)
        ctx.query_count = query_index.numel() // (query_index.shape[-2] * query_index.shape[-1])
        return loss.squeeze(0) / ctx.query_count

    @staticmethod
    def backward(ctx, upstream):
        query_grad, key_grad, weight_grad = ctx.saved_tensors
        scale = upstream / ctx.query_count
        return (
            query_grad * scale,
            key_grad * scale,
            weight_grad * scale,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


@register_op("lightning_indexer_kl_loss", "ascendc", devices=("npu",))
def lightning_indexer_kl_loss_ascendc(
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
    """Fuse sparse teacher KL and indexer gradients; the teacher is detached.

    Uses the installed TorchNPU LIG binding. Training must enable
    ``torch.use_deterministic_algorithms(True)`` for deterministic LIG.
    Optional ``cu_seqlens=[0,...,T]`` selects TND; loss and gradients are
    normalized by T once, independent of the number of documents.

    ``key_index``/``indices`` accept the ``[B,S,D]``/``[B,S,K]`` and singleton
    ``[B,S,1,D]``/``[B,S,1,K]`` layouts; statistics may carry a singleton KV
    head. The kernel needs the RoPE tensors and softmax statistics and supports
    query head counts 32/48/64/96/128; anything else raises ``ModuleNotFoundError``
    so the caller uses the reference path.
    """
    if query_rope is None or key_rope is None or maximum is None or denominator is None:
        raise ModuleNotFoundError("lightning_indexer_kl_loss kernel requires rope tensors and softmax statistics")
    if query.shape[2] not in (32, 48, 64, 96, 128):
        raise ModuleNotFoundError(f"lightning_indexer_kl_loss kernel does not support {query.shape[2]} query heads")
    if key_index.dim() == 4:
        key_index = canonical_contiguous(key_index)
        if key_index.shape[2] == 1:
            key_index = key_index.squeeze(2)
    indices = indices.unsqueeze(-2) if indices.dim() == 3 else indices
    maximum = canonical_contiguous(maximum)
    denominator = canonical_contiguous(denominator)
    if maximum.dim() == 4 and maximum.shape[2] == 1:
        maximum = maximum.squeeze(2)
        denominator = denominator.squeeze(2)
    return _AscendCIndexerKLLoss.apply(
        canonical_contiguous(query_index),
        key_index,
        canonical_contiguous(weights),
        canonical_contiguous(query),
        canonical_contiguous(key),
        canonical_contiguous(query_rope),
        canonical_contiguous(key_rope),
        indices,
        maximum,
        denominator,
        scale,
        cu_seqlens,
    )
