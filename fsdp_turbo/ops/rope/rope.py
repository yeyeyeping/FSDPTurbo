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
"""Backend-dispatched RoPE interfaces for full and trailing rotary subspaces."""

import torch

from fsdp_turbo.ops.registry import dispatch_op
from . import rope_ascendc, rope_eager, rope_triton  # noqa: F401


def _prepare_fixed_coefficients(x, cos, sin):
    if not cos.is_floating_point() or not sin.is_floating_point():
        raise TypeError("RoPE cos/sin must be real floating-point tensors")
    if cos.requires_grad or sin.requires_grad:
        raise ValueError("RoPE cos/sin must be fixed positional coefficients")
    if cos.ndim == 2:
        shape = (1, cos.shape[0], *([1] if x.ndim == 4 else []), cos.shape[-1])
        cos, sin = cos.reshape(shape), sin.reshape(shape)
    target = (*x.shape[:-1], x.shape[-1] // 2)
    try:
        broadcast = torch.broadcast_shapes(cos.shape, target)
    except RuntimeError as error:
        raise ValueError("RoPE cos/sin do not broadcast to the rotary input") from error
    if tuple(broadcast) != target:
        raise ValueError("RoPE cos/sin must not expand the input shape")
    return cos, sin


def rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    interleaved: bool = False,
    inverse: bool = False,
    inplace: bool = False,
) -> torch.Tensor:
    """Rotate [B,S,D] or [B,S,H,D], retaining FP32 compute and x.dtype output.

    cos/sin are fixed D/2-wide coefficients. [S,D/2] is expanded over
    batch/heads; other shapes must broadcast to x[..., :D/2]. Interleaved
    mode pairs adjacent elements, otherwise the two halves are paired.
    inverse negates sin. Pass a view for partial RoPE. inplace uses copy_
    and retains normal autograd restrictions on writing to leaf tensors.
    Select the implementation through ops.rope using standard dispatch.
    Fused implementations reject unsupported inputs or missing dependencies.
    """
    if x.ndim not in (3, 4) or x.shape[-1] == 0 or x.shape[-1] % 2:
        raise ValueError("RoPE requires 3-D/4-D x with a positive even last dimension")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("RoPE x must be FP16, BF16 or FP32")
    if cos.shape != sin.shape or cos.ndim == 0 or cos.shape[-1] != x.shape[-1] // 2:
        raise ValueError("RoPE cos/sin must have equal shapes ending in D/2")
    if cos.device != x.device or sin.device != x.device:
        raise ValueError("RoPE x/cos/sin must be on the same device")
    cos, sin = _prepare_fixed_coefficients(x, cos, sin)
    return dispatch_op(
        "rope",
        x,
        cos,
        sin,
        interleaved=interleaved,
        inverse=inverse,
        inplace=inplace,
    )


def inplace_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    interleaved: bool = False,
    inverse: bool = False,
    inplace: bool = False,
) -> torch.Tensor:
    """Rotate the trailing rotary block of a full [nope | rope] head.

    cos/sin are ``rotary_dim // 2``-wide coefficients, so the rotated block is the
    last ``rotary_dim = 2 * cos.shape[-1]`` columns and any leading nope columns
    are left untouched. Accepts [B,S,D] and [B,S,H,D].
    Full-width rotation requires fixed real floating-point coefficients
    broadcastable to the input without expanding it. Select via ops.inplace_rope.
    Unsupported fused inputs or unavailable dependencies raise directly.

    When the triton kernel runs it mutates x's storage in place yet returns a
    fresh autograd-tracked tensor, so always use the return value
    (``x = inplace_rope(x, ...)``) or the rotary block's gradient will be dropped.
    """
    if x.ndim not in (3, 4) or x.shape[-1] == 0:
        raise ValueError("RoPE requires 3-D/4-D x with a non-empty last dimension")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("RoPE x must be FP16, BF16 or FP32")
    if cos.shape != sin.shape or cos.ndim == 0 or cos.shape[-1] == 0:
        raise ValueError("RoPE cos/sin must have equal shapes ending in rotary_dim/2")
    if cos.device != x.device or sin.device != x.device:
        raise ValueError("RoPE x/cos/sin must be on the same device")
    rotary_dim = 2 * cos.shape[-1]
    if rotary_dim > x.shape[-1]:
        raise ValueError("RoPE rotary block must not exceed the head dimension")
    if rotary_dim == x.shape[-1]:
        _prepare_fixed_coefficients(x, cos, sin)
    return dispatch_op(
        "inplace_rope",
        x,
        cos,
        sin,
        interleaved=interleaved,
        inverse=inverse,
        inplace=inplace,
    )


def partial_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    inverse: bool = False,
    inplace: bool = True,
) -> torch.Tensor:
    """Rotate the trailing rope block of q/o, optionally preserving the input.

    Equivalent to ``inplace_rope(x, cos, sin, interleaved=True, inverse=inverse,
    inplace=inplace)`` but with its own ops.partial_rope selection, so tuning q/o
    cannot move the path taken by kv/latent/indexer/context-parallel callers.
    Unsupported fused layouts or missing kernel packages raise directly.
    Select eager explicitly to use PyTorch small ops.
    Always consume the returned tensor to preserve the Triton autograd edge.
    """
    return dispatch_op("partial_rope", x, cos, sin, inverse=inverse, inplace=inplace)


def rotary_mul(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Compute half rotation with full-width coefficients using standard dispatch."""
    return dispatch_op("rotary_mul", x, cos, sin)
