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

"""PyTorch reference for the continuous, causal IndexerRegionScore ABI."""

import torch

from fsdp_turbo.ops.registry import register_op


@register_op("select_indexer_regions", "eager")
def select_indexer_regions_eager(
    query: torch.Tensor,
    weights: torch.Tensor,
    key_summary: torch.Tensor,
    query_start: int,
    region_size: int,
    topk: int,
) -> torch.Tensor:
    """Select causal regions using the FP32 score and per-row TopK reference."""
    count = min(topk, key_summary.shape[0])
    if count == 0:
        return torch.full((query.shape[1], query.shape[0], topk), -1, dtype=torch.int32, device=query.device)
    proxy, summaries, head_weights = query.float(), key_summary.float(), weights.float()
    scores = torch.einsum("tghd,rd->tghr", proxy, summaries).relu()
    scores = (scores * head_weights[..., None]).sum(dim=2)
    positions = torch.arange(query_start, query_start + query.shape[0], device=query.device)
    regions = torch.arange(key_summary.shape[0], device=query.device)
    visible_regions = positions // region_size
    valid = regions[None, :] < visible_regions[:, None]
    scores.masked_fill_(~valid[:, None, :] | ~(scores > -1e29), -torch.inf)
    top_values, selected = scores.topk(count, dim=-1, sorted=False)
    cutoff = top_values.amin(dim=-1, keepdim=True)
    # Batched TopK can choose different tied rows than the per-query reference.
    ambiguous = (cutoff.squeeze(-1) > -1e29) & ((scores == cutoff).sum(dim=-1) > (top_values == cutoff).sum(dim=-1))
    for local_query, group in ambiguous.nonzero(as_tuple=False).tolist():
        visible = (query_start + local_query) // region_size
        scalar_scores = torch.einsum("hd,rd->hr", proxy[local_query, group], summaries[:visible]).relu()
        scalar_scores = (scalar_scores * head_weights[local_query, group, :, None]).sum(dim=0)
        selected[local_query, group] = scalar_scores.topk(count, sorted=False).indices
    selected_valid = scores.gather(-1, selected) > -1e29
    # Sort valid IDs before padding; sorting -1 directly would move it to the front.
    selected = selected.masked_fill(~selected_valid, key_summary.shape[0]).sort(dim=-1).values
    selected = selected.masked_fill(selected == key_summary.shape[0], -1).to(torch.int32)
    return torch.nn.functional.pad(selected.permute(1, 0, 2), (0, topk - count), value=-1).contiguous()
