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

"""Autograd adapter for CANN ClippedSwiglu / ClippedSwigluGrad."""

from functools import lru_cache
from importlib import import_module
from types import SimpleNamespace

import torch
from torch.autograd.function import once_differentiable

from fsdp_turbo.ops.registry import register_op

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@lru_cache(maxsize=1)
def _get_clipped_swiglu_ops():
    try:
        ops = import_module("cann_ops_nn")
        # Resolve both lazy exports before the first forward, so a package
        # without backward support fails before starting training.
        return SimpleNamespace(forward=ops.clipped_swiglu, backward=ops.clipped_swiglu_grad)
    except (ImportError, AttributeError) as error:
        raise ModuleNotFoundError(
            "Fused clipped SwiGLU requires cann_ops_nn.clipped_swiglu and "
            "cann_ops_nn.clipped_swiglu_grad from a compatible CANN package"
        ) from error


def _operator_args(limit, alpha=1.0, bias=0.0, dim=-1):
    # CANN defaults describe GPT-OSS, whereas DeepSeek uses ordinary SiLU
    # (alpha=1.0, bias=0.0) and MiniMax uses alpha=1.702, bias=1.0 with
    # contiguous halves and clipping before activation.
    return dict(
        group_index=None,
        dim=int(dim),
        alpha=float(alpha),
        limit=float(limit),
        bias=float(bias),
        interleaved=False,
        clamp_mode=0,
    )


class _ClippedSwiglu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, limit, alpha=1.0, bias=0.0, dim=-1):
        ops = _get_clipped_swiglu_ops()
        ctx.save_for_backward(x)
        ctx.limit = limit
        ctx.alpha = alpha
        ctx.bias = bias
        ctx.dim = dim
        return ops.forward(x, **_operator_args(limit, alpha=alpha, bias=bias, dim=dim))

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        ops = _get_clipped_swiglu_ops()
        grad_y = grad_output.contiguous()
        kwargs = _operator_args(ctx.limit, alpha=ctx.alpha, bias=ctx.bias, dim=ctx.dim)
        try:
            grad_x = ops.backward(grad_y, x, **kwargs)
        except TypeError as error:
            # Some CANN packages register a positional schema against a
            # keyword-only Python kernel. Use that same CANN kernel directly;
            # unrelated binding or execution errors must still propagate.
            if "_clipped_swiglu_grad() takes 2 positional arguments" not in str(error):
                raise
            module = import_module("cann_ops_nn.ops.activation.clipped_swiglu_grad.clipped_swiglu_grad")
            implementation = module._clipped_swiglu_grad
            grad_x = implementation(grad_y, x, **kwargs)
            ops.backward = implementation
        return grad_x, None, None, None, None


@register_op("clipped_swiglu", "ascendc", devices=("npu",))
def clipped_swiglu_ascendc(
    x: torch.Tensor, limit: float, alpha: float = 1.0, bias: float = 0.0, dim: int = -1
) -> torch.Tensor:
    """Use CANN clipping and SwiGLU with an unclipped input saved for backward."""
    if x.device.type != "npu" or x.dtype not in _SUPPORTED_DTYPES:
        raise ValueError("Fused clipped SwiGLU requires FP16, BF16 or FP32 NPU tensors")
    # Keep the original, unclipped input for the backward clamp masks.
    return _ClippedSwiglu.apply(x.contiguous(), limit, alpha, bias, dim)
