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

from __future__ import annotations

import torch

from fsdp_turbo.ops.registry import register_op


@register_op("qsa_id2mask", "eager")
def qsa_id2mask_eager(
    selected_blocks: torch.Tensor,
    *,
    query_length: int,
    kv_length: int,
    token_budget: int,
    compress_ratio: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build a non-differentiable mask from QSA block IDs (portable reference).

    Dense prefix rows see every cached position up to their own position; later
    rows additionally require the key to sit in a selected block or in the
    incomplete tail block that holds the row's own position.
    """
    if selected_blocks.ndim != 3 or selected_blocks.dtype not in (torch.int32, torch.int64):
        raise ValueError("selected_blocks must be int32/int64 [batch, sparse_rows, topk]")
    if not 0 <= query_length <= kv_length or compress_ratio <= 0 or token_budget <= 0:
        raise ValueError("Invalid QSA lengths, compression ratio or token budget")
    if token_budget % compress_ratio:
        raise ValueError("token_budget must be divisible by compress_ratio")
    prefix = min(query_length, max(0, token_budget + compress_ratio - 1 - (kv_length - query_length)))
    batch, sparse_rows, _ = selected_blocks.shape
    if (sparse_rows, selected_blocks.shape[2]) != (query_length - prefix, token_budget // compress_ratio):
        raise ValueError("selected_blocks shape does not match the complete-block output")
    device = selected_blocks.device
    num_blocks = (kv_length + compress_ratio - 1) // compress_ratio
    keys = torch.arange(kv_length, device=device)
    output = torch.empty((batch, 1, query_length, kv_length), device=device, dtype=dtype)
    masked_value = 0 if dtype == torch.bool else torch.finfo(dtype).min
    for index in range(batch):
        table = torch.zeros((max(1, sparse_rows), num_blocks + 1), dtype=torch.bool, device=device)
        if sparse_rows:
            ids = selected_blocks[index].to(torch.int64)
            valid = (ids >= 0) & (ids < num_blocks)
            safe_ids = torch.where(valid, ids, num_blocks)
            table.scatter_(1, safe_ids, valid)
        for query in range(query_length):
            position = query + kv_length - query_length
            if query < prefix:
                allow = keys <= position
            else:
                row = table[query - prefix]
                selected = row[(keys // compress_ratio).clamp(max=num_blocks - 1)]
                tail = (((position + 1) % compress_ratio) != 0) & (
                    keys // compress_ratio == (position + 1) // compress_ratio
                )
                allow = (keys <= position) & (selected | tail)
            output[index, 0, query] = allow if dtype == torch.bool else torch.where(allow, 0, masked_value)
    return output
