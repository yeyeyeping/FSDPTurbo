# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Portable sparse Flash MLA forward and explicit derivatives."""

import torch

from fsdp_turbo.ops.cpu.sparse_attention import indexed_sparse_attention_torch
from fsdp_turbo.ops.registry import register_op
from fsdp_turbo.ops.sparse_indexer_loss import _teacher


@register_op("sparse_flash_mla", "eager")
def sparse_flash_mla_eager(
    query: torch.Tensor,
    key_value: torch.Tensor,
    attention_sink: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    *,
    compressed_key_value: torch.Tensor,
    compressed_topk_indices: torch.Tensor,
    compress_ratio: int = 4,
    window_size: int = 128,
    layout: str = "BSND",
    operation: str = "forward",
    grad_output: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    softmax_lse: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Dispatch portable attention or explicit derivatives using one backend."""
    if operation == "backward":
        return sparse_flash_mla_backward_eager(
            query,
            key_value,
            attention_sink,
            topk_indices,
            softmax_scale,
            compressed_key_value=compressed_key_value,
            compressed_topk_indices=compressed_topk_indices,
            grad_output=grad_output,
            output=output,
            softmax_lse=softmax_lse,
            compress_ratio=compress_ratio,
            window_size=window_size,
            layout=layout,
        )
    output = indexed_sparse_attention_torch(
        query,
        key_value,
        attention_sink,
        topk_indices,
        softmax_scale,
        compressed_key_value=compressed_key_value,
        compressed_topk_indices=compressed_topk_indices,
        compress_ratio=compress_ratio,
        window_size=window_size,
        layout=layout,
    )
    indices = torch.cat(
        (
            topk_indices,
            torch.where(
                compressed_topk_indices >= 0,
                compressed_topk_indices + key_value.shape[1],
                compressed_topk_indices,
            ),
        ),
        dim=-1,
    )
    combined = torch.cat((key_value, compressed_key_value), dim=1)
    batch = torch.arange(query.shape[0], device=query.device).view(-1, 1, 1)
    selected = combined[batch, indices.clamp_min(0).long()]
    logits = torch.einsum("bshd,bskd->bshk", query.float(), selected.float()) * softmax_scale
    logits = logits.masked_fill(indices.unsqueeze(2) < 0, -torch.inf)
    sinks = attention_sink.float().view(1, 1, -1, 1).expand(*logits.shape[:-1], 1)
    return output, torch.cat((logits, sinks), dim=-1).logsumexp(-1)


def sparse_flash_mla_backward_eager(
    query: torch.Tensor,
    key_value: torch.Tensor,
    attention_sink: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    *,
    compressed_key_value: torch.Tensor,
    compressed_topk_indices: torch.Tensor,
    grad_output: torch.Tensor,
    output: torch.Tensor,
    softmax_lse: torch.Tensor,
    compress_ratio: int = 4,
    window_size: int = 128,
    layout: str = "BSND",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Recompute the portable attention graph and its detached head-mean teacher."""
    del output, softmax_lse
    with torch.enable_grad():
        inputs = tuple(t.detach().requires_grad_() for t in (query, key_value, compressed_key_value, attention_sink))
        local_query, local_raw, local_compressed, local_sinks = inputs
        result = indexed_sparse_attention_torch(
            local_query,
            local_raw,
            local_sinks,
            topk_indices,
            softmax_scale,
            compressed_key_value=local_compressed,
            compressed_topk_indices=compressed_topk_indices,
            compress_ratio=compress_ratio,
            window_size=window_size,
            layout=layout,
        )
        gradients = torch.autograd.grad(result, inputs, grad_output)
    teacher = (
        _teacher(
            query,
            key_value,
            compressed_key_value,
            topk_indices,
            compressed_topk_indices,
            attention_sink,
            softmax_scale,
        )
        / query.shape[2]
    )
    return *gradients, teacher
