# Copyright 2026 Huawei Technologies Co., Ltd.
#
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

"""Portable causal region attention logsumexp reference."""

import torch

from fsdp_turbo.ops.registry import register_op


@register_op("region_attention_logsumexp", "eager")
def region_attention_logsumexp_eager(
    query: torch.Tensor,
    region_keys: torch.Tensor,
    query_start: int,
) -> torch.Tensor:
    """Reduce region tiles with torch, bounding fallback temporary memory."""
    query_count, group_count, head_count, _ = query.shape
    region_count, region_size = region_keys.shape[:2]
    scores = torch.full(
        (query_count, group_count, region_count),
        -float("inf"),
        device=query.device,
        dtype=torch.float32,
    )
    if not query_count or not region_count:
        return scores
    elements_per_region = query_count * group_count * head_count * region_size
    region_chunk = max(1, min(region_count, (16 * 1024 * 1024) // elements_per_region))
    float_query = query.float()
    float_keys = region_keys.float()
    for start in range(0, region_count, region_chunk):
        stop = min(start + region_chunk, region_count)
        scores[:, :, start:stop] = torch.einsum("cghd,rtgd->cghrt", float_query, float_keys[start:stop]).logsumexp(
            dim=(2, 4)
        )
    query_positions = query_start + torch.arange(query.size(0), device=query.device)
    region_positions = torch.arange(region_keys.size(0), device=query.device)
    visible = region_positions[None, :] < (query_positions[:, None] // region_keys.size(1))
    return scores.masked_fill(~visible[:, None, :], float("-inf"))
