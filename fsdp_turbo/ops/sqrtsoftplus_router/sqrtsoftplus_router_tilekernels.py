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

"""Lazy TileKernels sqrtsoftplus router autograd adapter for Ascend 950."""

from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable

from fsdp_turbo.ops.registry import register_op


@lru_cache(maxsize=None)
def _validate_device(device: torch.device) -> None:
    if "950" not in torch.accelerator.get_device_name(device):
        raise ModuleNotFoundError("TileKernels router currently requires Ascend 950.")


class _TileKernelsSqrtSoftplusRouterFunction(torch.autograd.Function):
    """Connect the raw forward/backward kernels without differentiating top-k."""

    @staticmethod
    def forward(ctx, logits, bias, topk, route_scale, bias_vl, image_mask, needs_backward):
        try:
            from tile_kernels.moe import moe_topk_gate_backward, moe_topk_gate_forward
        except ImportError as error:
            raise ModuleNotFoundError(
                "TileKernels router requires matching tile-kernels and TileLang packages "
                "for Ascend 950. Set ops.sqrtsoftplus_router to eager to use PyTorch."
            ) from error
        ctx.backward_kernel = moe_topk_gate_backward
        scores = torch.empty_like(logits) if needs_backward else None
        indices, weights = moe_topk_gate_forward(
            logits,
            num_topk=topk,
            use_shared_as_routed=False,
            num_shared_experts=0,
            routed_scaling_factor=route_scale,
            ep_rank=0,
            scoring_func="sqrtsoftplus",
            bias=bias,
            image_bias=bias_vl,
            image_token_mask=image_mask,
            scores=scores,
        )
        ctx.mark_non_differentiable(indices)
        if needs_backward:
            ctx.save_for_backward(scores, indices, weights)
            ctx.route_scale = route_scale
        return weights, indices

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_weights, grad_indices):
        scores, indices, weights = ctx.saved_tensors
        grad_logits = ctx.backward_kernel(
            scores,
            indices,
            weights,
            grad_weights.contiguous(),
            routed_scaling_factor=ctx.route_scale,
            scoring_func="sqrtsoftplus",
        )
        return grad_logits, None, None, None, None, None, None


@register_op("sqrtsoftplus_router", "tilekernels", devices=("npu",))
def sqrtsoftplus_router(
    logits: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    route_scale: float,
    bias_vl: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Adapt layouts and BF16 biases to FP32; return weights before indices.

    Biases are detached because they only affect discrete selection. Logits
    copies remain differentiable. Scores are saved whenever logits need a
    gradient, including training forwards later discarded by fixed_router.
    Missing dependencies and unsupported devices allow dispatch fallback;
    kernel execution errors propagate.
    """
    _validate_device(logits.device)
    if topk > 32:
        raise ValueError("TileKernels router requires topk <= 32.")
    needs_backward = torch.is_grad_enabled() and logits.requires_grad
    return _TileKernelsSqrtSoftplusRouterFunction.apply(
        logits.contiguous(),
        bias.detach().float().contiguous(),
        topk,
        route_scale,
        None if bias_vl is None else bias_vl.detach().float().contiguous(),
        None if image_mask is None else image_mask.contiguous(),
        needs_backward,
    )
