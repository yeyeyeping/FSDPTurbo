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

"""Lazy TileKernels mHC post autograd adapter for Ascend 950."""

from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable

from fsdp_turbo.ops.registry import register_op


@lru_cache(maxsize=None)
def _validate_device(device: torch.device) -> None:
    if "950" not in torch.accelerator.get_device_name(device):
        raise ValueError("TileKernels mHC post currently requires Ascend 950.")


class _TileKernelsMhcPostFunction(torch.autograd.Function):
    """Bind raw kernels so loss.backward() invokes the kernel backward."""

    @staticmethod
    def forward(ctx, x, residual, post, comb):
        # The raw forward kernel does not register its backward with autograd.
        try:
            from tile_kernels.mhc import mhc_post_bwd, mhc_post_fwd
        except ImportError as error:
            raise ModuleNotFoundError(
                "TileKernels mHC post requires matching tile-kernels and TileLang "
                "packages for Ascend 950. Set ops.mhc_post to eager to use PyTorch."
            ) from error
        # Resolve both kernels before forward so missing backward can fall back.
        ctx.backward_kernel = mhc_post_bwd
        ctx.save_for_backward(x, residual, post, comb)
        return mhc_post_fwd(x, residual, post.unsqueeze(-1), comb)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        x, residual, post, comb = ctx.saved_tensors
        grad_x, grad_residual, grad_post, grad_comb = ctx.backward_kernel(
            x, residual, post.unsqueeze(-1), comb, grad_output.contiguous()
        )
        return grad_x, grad_residual, grad_post.squeeze(-1), grad_comb


@register_op("mhc_post", "tilekernels", devices=("npu",))
def mhc_post(
    h_out: torch.Tensor,
    residual: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
) -> torch.Tensor:
    """Run BF16 streams and FP32 mixes, adapting strides without shape routing.

    Contiguous copies and mix casts remain in the autograd graph. All four
    input gradients are returned in input order. Only first-order gradients
    are supported; kernel input errors propagate without native fallback.
    """
    _validate_device(residual.device)
    return _TileKernelsMhcPostFunction.apply(
        h_out.contiguous(), residual.contiguous(), h_post.float().contiguous(), h_res.float().contiguous()
    )
