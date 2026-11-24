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
"""Differentiable PyTorch RoPE reference; also usable on accelerators."""

import torch

from fsdp_turbo.ops.registry import register_op


@register_op("rope", "eager")
def rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    interleaved: bool = False,
    inverse: bool = False,
    inplace: bool = False,
) -> torch.Tensor:
    """Rotate in FP32 and retain the input dtype and optional storage alias."""
    value = x.float()
    cos, sin = cos.float(), sin.float()
    if inverse:
        sin = -sin
    if interleaved:
        left, right = value[..., ::2], value[..., 1::2]
    else:
        left, right = value.chunk(2, -1)
    real = left * cos - right * sin
    imag = right * cos + left * sin
    if interleaved:
        output = torch.stack((real, imag), dim=-1).flatten(-2)
    else:
        output = torch.cat((real, imag), dim=-1)
    result = output.to(x.dtype)
    return x.copy_(result) if inplace else result


@register_op("inplace_rope", "eager")
def inplace_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    interleaved: bool = False,
    inverse: bool = False,
    inplace: bool = False,
) -> torch.Tensor:
    """Rotate the trailing block of a full [nope | rope] head; reference fallback."""
    rotary_dim = 2 * cos.shape[-1]
    rope_x = x[..., -rotary_dim:]
    if cos.ndim == 2:
        # Normalize sequence coefficients for batch/head broadcasting.
        coeff_shape = (1, cos.shape[0], *([1] if rope_x.ndim == 4 else []), cos.shape[-1])
        cos = cos.reshape(coeff_shape)
        sin = sin.reshape(coeff_shape)
    rotated = rope(rope_x, cos, sin, interleaved=interleaved, inverse=inverse)
    if inplace:
        x[..., -rotary_dim:] = rotated
        return x
    out = x.clone()
    out[..., -rotary_dim:] = rotated
    return out


@register_op("partial_rope", "eager")
def partial_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    """Device-agnostic fallback for ``partial_rope``; the reference semantics."""
    return inplace_rope(x, cos, sin, interleaved=True, inverse=inverse, inplace=True)


@register_op("rotary_mul", "eager")
def rotary_mul(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply half rotation with full-width coefficients in the operand dtype."""
    left = x[..., : x.shape[-1] // 2]
    right = x[..., x.shape[-1] // 2 :]
    return (x * cos) + (torch.cat((-right, left), dim=-1) * sin)
