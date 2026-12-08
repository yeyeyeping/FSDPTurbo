# Copyright 2025 Huawei Technologies Co., Ltd.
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
"""TileKernels RMSNorm training adapter for Ascend NPU."""

import logging

import torch

from fsdp_turbo.ops.registry import register_op
from fsdp_turbo.utils.log import log_warning_once

logger = logging.getLogger(__name__)


class _TileKernelsRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        try:
            from tile_kernels.quant.norm_forward_kernel import norm_forward
            from tile_kernels.quant.norm_backward_kernel import norm_backward
        except ImportError as error:
            raise ModuleNotFoundError("TileKernels RMSNorm requires forward and backward kernels.") from error

        ctx.norm_backward = norm_backward

        original_shape = x.shape
        hidden = original_shape[-1]

        x_2d = x.reshape(-1, hidden).contiguous()

        output, rstd, saved_input = norm_forward(
            x_2d,
            weight,
            eps,
            with_rstd=True,
        )

        ctx.save_for_backward(saved_input, weight, rstd)
        ctx.original_shape = original_shape

        return output.reshape(original_shape)

    @staticmethod
    def backward(ctx, grad_output):
        saved_input, weight, rstd = ctx.saved_tensors

        grad_2d = grad_output.reshape(saved_input.shape).contiguous()
        grad_2d = grad_2d.to(saved_input.dtype)

        grad_x, grad_weight = ctx.norm_backward(
            grad_2d,
            saved_input,
            weight,
            rstd,
        )

        return (
            grad_x.reshape(ctx.original_shape),
            grad_weight,
            None,
        )


def _supports_tilekernels_rms_norm(x: torch.Tensor, weight: torch.Tensor | None) -> bool:
    """Check the supported Ascend RMSNorm training contract."""
    if x.device.type != "npu":
        return False

    if x.ndim < 2 or x.numel() == 0:
        return False

    hidden = x.shape[-1]

    if hidden <= 0 or hidden > 7168 or hidden % 128 != 0:
        return False

    if x.dtype not in (torch.bfloat16, torch.float32):
        return False

    if weight is None or weight.shape != (hidden,):
        return False

    if weight.dtype not in (torch.bfloat16, torch.float32):
        return False

    if weight.device != x.device:
        return False

    return True


@register_op("rms_norm", "tilekernels", devices=("npu",))
def rms_norm_tilekernels(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Run TileKernels RMSNorm; unsupported inputs use the native NPU backend.

    Cast the scale to x.dtype without changing activation precision or parameters.
    Missing dependencies follow registry fallback; other kernel errors propagate.
    """
    if not _supports_tilekernels_rms_norm(x, weight):
        from .rms_norm_ascendc import rms_norm_ascendc

        log_warning_once(logger, "TileKernels RMSNorm input unsupported; using native NPU.")
        return rms_norm_ascendc(x, weight, eps)

    # Cast only the scale; activation precision and parameter gradients are preserved.
    original_dtype = x.dtype

    if x.dtype != weight.dtype:
        weight = weight.to(x.dtype)

    output = _TileKernelsRMSNorm.apply(
        x,
        weight.contiguous(),
        eps,
    )

    return output.to(original_dtype).clone()
