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

"""Semantic sqrtsoftplus router interface with backend dispatch."""

import torch

from fsdp_turbo.ops.registry import dispatch_op

from . import sqrtsoftplus_router_eager, sqrtsoftplus_router_tilekernels  # noqa: F401


def sqrtsoftplus_router(
    logits: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    route_scale: float,
    bias_vl: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Route FP32 logits [tokens, experts], returning FP32 weights and int64 indices.

    Biases affect selection only and receive no gradients. An image mask (True
    selects bias_vl) must be supplied together with bias_vl. The selected unbiased
    sqrt(softplus) scores are normalized with sum + 1e-20 and scaled.
    TileKernels supports first-order logits gradients on Ascend 950; eager is
    the portable torch reference. Select implementations with ops.sqrtsoftplus_router; unavailable
    backends follow registry fallback. Gate projection and fixed-router replacement are outside this op.
    """
    if logits.ndim != 2 or logits.dtype != torch.float32:
        raise ValueError("sqrtsoftplus router requires FP32 logits shaped [tokens, experts].")
    if not 1 < topk <= logits.shape[1]:
        raise ValueError("sqrtsoftplus router requires 1 < topk <= num_experts.")
    if (bias_vl is None) != (image_mask is None):
        raise ValueError("sqrtsoftplus router requires bias_vl and image_mask together.")
    if any(tensor.device != logits.device for tensor in (bias, bias_vl, image_mask) if tensor is not None):
        raise ValueError("sqrtsoftplus router inputs must be on the same device.")
    return dispatch_op(
        "sqrtsoftplus_router",
        logits,
        bias,
        topk,
        route_scale,
        bias_vl,
        image_mask,
    )
