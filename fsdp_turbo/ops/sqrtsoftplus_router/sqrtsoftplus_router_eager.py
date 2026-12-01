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

"""Torch reference for the optional sqrtsoftplus router backend."""

import torch
import torch.nn.functional as F

from fsdp_turbo.ops.registry import register_op


@register_op("sqrtsoftplus_router", "eager")
def sqrtsoftplus_router(
    logits: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    route_scale: float,
    bias_vl: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use Gate's torch equations and topk ordering; biases select experts only."""
    scores = F.softplus(logits).sqrt()
    if image_mask is not None:
        bias = torch.where(image_mask.unsqueeze(-1), bias_vl, bias)
    indices = (scores + bias).topk(topk, dim=-1)[1]
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    return weights * route_scale, indices
