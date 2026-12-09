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

"""PyTorch fallback for block-sparse attention."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from fsdp_turbo.ops.registry import register_op

if TYPE_CHECKING:
    from .block_sparse_attention import _TndArguments


def _reference_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
    counts: torch.Tensor,
    scale: float,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if query.shape[0] == 0:
        empty_output = query + (key[:0].sum() + value[:0].sum()).to(query.dtype)
        return empty_output, query.new_empty(query.shape[:2], dtype=torch.float32)
    query_start = key.shape[0] - query.shape[0]
    heads_per_group = query.shape[1] // key.shape[1]
    outputs = []
    logsumexp = []
    for local_position in range(query.shape[0]):
        absolute_position = query_start + local_position
        group_outputs = []
        group_lse = []
        for group in range(key.shape[1]):
            selected_tokens = [
                token
                for region in indices[group, local_position, : int(counts[group, local_position])].tolist()
                for token in range(region * block_size, min((region + 1) * block_size, absolute_position + 1))
                if region >= 0
            ]
            if (absolute_position + 1) % block_size:
                selected_tokens.extend(range(absolute_position // block_size * block_size, absolute_position + 1))
            selected_tokens = sorted(set(selected_tokens))
            selected_key = key[selected_tokens, group].float()
            selected_value = value[selected_tokens, group].float()
            head_start = group * heads_per_group
            head_end = head_start + heads_per_group
            scores = query[local_position, head_start:head_end].float() @ selected_key.T * scale
            probabilities = scores.softmax(dim=-1)
            group_outputs.append((probabilities @ selected_value).to(query.dtype))
            group_lse.append(scores.logsumexp(dim=-1))
        outputs.append(torch.cat(group_outputs, dim=0))
        logsumexp.append(torch.cat(group_lse, dim=0))
    return torch.stack(outputs), torch.stack(logsumexp)


def _packed_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
    counts: torch.Tensor,
    cu_q: torch.Tensor,
    cu_kv: torch.Tensor,
    scale: float,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    query_offsets, key_offsets = cu_q.tolist(), cu_kv.tolist()
    outputs, logsumexp = [], []
    for batch_index, (q_start, q_stop, kv_start, kv_stop) in enumerate(
        zip(query_offsets, query_offsets[1:], key_offsets, key_offsets[1:])
    ):
        if indices.ndim == 4:
            sample_indices = indices[batch_index, :, : q_stop - q_start]
            sample_counts = counts[batch_index, :, : q_stop - q_start]
        else:
            sample_indices = indices[:, q_start:q_stop]
            sample_counts = counts[:, q_start:q_stop]
        if q_stop - q_start > kv_stop - kv_start:
            raise ValueError("GBSA query length cannot exceed KV length within a sample")
        output, lse = _reference_attention(
            query[q_start:q_stop],
            key[kv_start:kv_stop],
            value[kv_start:kv_stop],
            sample_indices,
            sample_counts,
            scale,
            block_size,
        )
        outputs.append(output)
        logsumexp.append(lse)
    return torch.cat(outputs), torch.cat(logsumexp)


@register_op("block_sparse_attention_tnd", "eager")
def block_sparse_attention_tnd_eager(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
    scale: float,
    block_size: int,
    tnd: _TndArguments,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute packed selected-region attention or its gradients with PyTorch."""
    counts, cu_q, cu_kv, _, _, backward = tnd
    if backward is None:
        return _packed_attention(query, key, value, indices, counts, cu_q, cu_kv, scale, block_size)
    grad_output, _, _ = backward
    with torch.enable_grad():
        q = query.detach().requires_grad_()
        k = key.detach().requires_grad_()
        v = value.detach().requires_grad_()
        result, _ = _packed_attention(q, k, v, indices, counts, cu_q, cu_kv, scale, block_size)
        return torch.autograd.grad(result, (q, k, v), grad_output)


@register_op("block_sparse_attention", "eager")
def block_sparse_attention_eager(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_indices: torch.Tensor,
    softmax_scale: float,
    block_size: int,
    topk_blocks: int,
    enable_fast_opt: bool = True,
) -> torch.Tensor:
    """Apply block-sparse attention with explicit causal masking."""
    del topk_blocks, enable_fast_opt
    batch, query_heads, query_length, head_dim = query.shape
    key_heads, key_length = key.shape[1], key.shape[2]
    if query_heads % key_heads:
        raise ValueError("Query heads must be divisible by KV heads")
    repeat = query_heads // key_heads
    key = key.repeat_interleave(repeat, dim=1)
    value = value.repeat_interleave(repeat, dim=1)

    block_ids = block_indices.to(device=query.device, dtype=torch.long)
    offsets = torch.arange(block_size, device=query.device)
    selected_positions = block_ids.unsqueeze(-1) * block_size + offsets
    valid = (block_ids.unsqueeze(-1) >= 0) & (selected_positions < key_length)
    selected_positions = selected_positions.clamp(0, key_length - 1).flatten(2)
    valid = valid.flatten(2)

    gather_index = selected_positions[:, None, :, :, None].expand(
        batch, query_heads, query_length, selected_positions.shape[-1], head_dim
    )
    selected_key = torch.gather(
        key[:, :, None, :, :].expand(-1, -1, query_length, -1, -1),
        3,
        gather_index,
    )
    selected_value = torch.gather(
        value[:, :, None, :, :].expand(-1, -1, query_length, -1, -1),
        3,
        gather_index,
    )

    query_positions = torch.arange(key_length - query_length, key_length, device=query.device).view(
        1, 1, query_length, 1
    )
    valid = valid[:, None, :, :] & (selected_positions[:, None, :, :] <= query_positions)
    scores = torch.einsum("bhsd,bhstd->bhst", query.float(), selected_key.float())
    scores = scores * softmax_scale
    scores = scores.masked_fill(~valid, -torch.inf)
    probabilities = torch.softmax(scores, dim=-1).to(selected_value.dtype)
    output = torch.einsum("bhst,bhstd->bhsd", probabilities, selected_value)
    return output.transpose(1, 2).contiguous()


__all__ = ["block_sparse_attention_eager"]
