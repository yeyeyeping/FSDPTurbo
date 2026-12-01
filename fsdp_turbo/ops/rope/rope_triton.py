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

"""Triton rotation of trailing head channels with fixed-coefficient autograd."""

import torch

from fsdp_turbo.ops.registry import register_op
from .rope_ascendc import _partial_coefficient_pairs


try:
    from mindspeed_ops.api.triton.inplace_rope import inplace_rope as triton_inplace_rope
except ImportError:
    triton_inplace_rope = None


class _FixedCoefficientInplaceRope(torch.autograd.Function):
    """Use the public Triton rotation without retaining its rotary input."""

    @staticmethod
    def forward(ctx, value, cos, sin):
        ctx.save_for_backward(cos, sin)
        return triton_inplace_rope(value, cos, sin)

    @staticmethod
    def backward(ctx, grad_output):
        cos, sin = ctx.saved_tensors
        # The kernel mutates its input; a contiguous gradient can still be shared.
        private_grad = grad_output.clone(memory_format=torch.contiguous_format)
        return triton_inplace_rope(private_grad, cos, -sin), None, None


@register_op("inplace_rope", "triton", devices=("npu",))
def inplace_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    interleaved: bool = False,
    inverse: bool = False,
    inplace: bool = False,
) -> torch.Tensor:
    """Use Triton in-place rotation, rejecting unsupported inputs or dependencies.

    The in-place kernel returns a new autograd edge over x's storage; callers
    must consume the return value. No other fused implementation is attempted.
    """
    if not (inplace and interleaved and x.is_contiguous()) or x.numel() == 0:
        raise ValueError("Triton RoPE requires inplace=True, interleaved=True and a non-empty contiguous input")
    if x.ndim == 4 and cos.ndim == 3:
        cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
    if cos.ndim == 4 and cos.shape[2] != 1:
        raise ValueError("Triton RoPE requires coefficients shared across heads")
    if triton_inplace_rope is None:
        raise RuntimeError("Triton RoPE requires mindspeed_ops.api.triton.inplace_rope")
    if cos.ndim == 4:
        cos, sin = cos.squeeze(2), sin.squeeze(2)
    if inverse:
        sin = -sin
    x4 = x if x.ndim == 4 else x.unsqueeze(-2)
    cos4 = cos.expand(x4.size(0), x4.size(1), cos.size(-1)).contiguous()
    sin4 = sin.expand(x4.size(0), x4.size(1), sin.size(-1)).contiguous()
    if torch.is_grad_enabled() and x4.requires_grad and not (cos4.requires_grad or sin4.requires_grad):
        rotated = _FixedCoefficientInplaceRope.apply(x4, cos4, sin4)
    else:
        rotated = triton_inplace_rope(x4, cos4, sin4)
    return rotated if x.ndim == 4 else rotated.squeeze(-2)


@register_op("partial_rope", "triton", devices=("npu",))
def partial_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    inverse: bool = False,
    inplace: bool = True,
) -> torch.Tensor:
    """Use the same q/o Triton path as the previous inplace_rope model option."""
    pairs = _partial_coefficient_pairs(cos, sin, x.shape[1])
    if not x.is_contiguous():
        raise ValueError("Triton partial RoPE requires a contiguous input")
    value = x if inplace else x.clone()
    return inplace_rope(value, *pairs, interleaved=True, inverse=inverse, inplace=True)
