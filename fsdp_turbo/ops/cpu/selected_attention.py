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
"""Portable reference for selected-support attention."""

import torch

from fsdp_turbo.ops.registry import register_op


@register_op("selected_attention", "cpu")
def selected_attention_cpu(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return BSND values and B1SH max/sum using FP32 reference arithmetic."""
    scores = torch.einsum("bqhd,bkhd->bhqk", query.float(), key.float()) * scale
    scores = scores.masked_fill(mask, float("-inf"))
    maximum = scores.amax(-1)
    total = (scores - maximum[..., None]).exp().sum(-1)
    output = torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), value.float()).to(query.dtype)
    statistics = tuple(tensor.transpose(1, 2).unsqueeze(1).contiguous() for tensor in (maximum, total))
    return output.contiguous(), *statistics
