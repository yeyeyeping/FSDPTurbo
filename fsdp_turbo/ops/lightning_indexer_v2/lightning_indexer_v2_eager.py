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
