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

import torch

from fsdp_turbo.ops.registry import register_op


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
