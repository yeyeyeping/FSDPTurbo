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

from functools import lru_cache
from collections.abc import Callable

import torch

from fsdp_turbo.ops.registry import register_op
from .rope_ascendc import _partial_coefficient_pairs, inplace_rope as _rotary_mul_inplace_rope
from .rope_eager import inplace_rope as _eager_inplace_rope


@lru_cache(maxsize=1)
def _get_inplace_rope() -> Callable:
    try:
        from mindspeed_ops.api.triton.inplace_rope import inplace_rope as triton_inplace_rope
    except ImportError as error:
        raise ModuleNotFoundError("Triton RoPE requires mindspeed_ops.api.triton.inplace_rope.") from error
    return triton_inplace_rope


class _FixedCoefficientInplaceRope(torch.autograd.Function):
    """Use the public Triton rotation without retaining its rotary input."""

    @staticmethod
    def forward(ctx, value, cos, sin):
        ctx.save_for_backward(cos, sin)
        return _get_inplace_rope()(value, cos, sin)

    @staticmethod
    def backward(ctx, grad_output):
        cos, sin = ctx.saved_tensors
        # The kernel mutates its input; a contiguous gradient can still be shared.
        private_grad = grad_output.clone(memory_format=torch.contiguous_format)
        return _FixedCoefficientInplaceRope.apply(private_grad, cos, -sin), None, None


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
    """Preserve the original Triton path and its RotaryMul layout fallback.

    The in-place kernel returns a new autograd edge over x's storage; callers
    must consume the return value. Unsupported layouts retain RotaryMul.
    """
    try:
        kernel = _get_inplace_rope()
    except ModuleNotFoundError:
        kernel = None
    if kernel is not None and inplace and interleaved and x.is_contiguous():
        if inverse:
            sin = -sin
        x4 = x if x.ndim == 4 else x.unsqueeze(-2)
        cos4 = cos.expand(x4.size(0), x4.size(1), cos.size(-1)).contiguous()
        sin4 = sin.expand(x4.size(0), x4.size(1), sin.size(-1)).contiguous()
        if torch.is_grad_enabled() and x4.requires_grad and not (cos4.requires_grad or sin4.requires_grad):
            rotated = _FixedCoefficientInplaceRope.apply(x4, cos4, sin4)
        else:
            rotated = kernel(x4, cos4, sin4)
        return rotated if x.ndim == 4 else rotated.squeeze(-2)
    # Keep the selected path's FP32 fallback; CANN partial uses input-dtype coefficients.
    try:
        return _rotary_mul_inplace_rope(x, cos, sin, interleaved=interleaved, inverse=inverse, inplace=inplace)
    except ModuleNotFoundError:
        return _eager_inplace_rope(x, cos, sin, interleaved=interleaved, inverse=inverse, inplace=inplace)


@register_op("partial_rope", "triton", devices=("npu",))
def partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, inverse: bool = False) -> torch.Tensor:
    """Use the same q/o Triton path as the previous inplace_rope model option."""
    pairs = _partial_coefficient_pairs(cos, sin, x.shape[1])
    if pairs is None:
        return _eager_inplace_rope(x, cos, sin, interleaved=True, inverse=inverse, inplace=True)
    return inplace_rope(x, *pairs, interleaved=True, inverse=inverse, inplace=True)
