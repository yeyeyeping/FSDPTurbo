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

import logging
from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable

from fsdp_turbo.ops.registry import register_op
from fsdp_turbo.utils.log import log_warning_once

logger = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _validate_device(device: torch.device) -> None:
    if "950" not in torch.accelerator.get_device_name(device):
        raise ModuleNotFoundError("TileKernels mHC post currently requires Ascend 950.")


@lru_cache(maxsize=1)
def _disable_callee_allocated_outputs() -> None:
    """Configure caller-owned outputs once if TileLang exposes the required APIs."""
    try:
        from tilelang import disable_cache
        from tilelang.ascend.backend import BACKEND
        from tilelang.env import env

        get_backend = getattr(env, "get_default_execution_backend", None)
        if not callable(get_backend) or not callable(disable_cache):
            raise AttributeError("TileLang execution backend or cache API is unavailable")
        if get_backend() == "cython":
            return
        backends = getattr(BACKEND, "execution_backends", None)
        if backends is None:
            raise AttributeError("TileLang execution_backends is unavailable")
        targets = []
        for backend in backends:
            name = getattr(backend, "name", None)
            if name is None:
                raise AttributeError("TileLang execution backend name is unavailable")
            if name == "tvm_ffi":
                capability = getattr(backend, "supports_callee_allocated_outputs", None)
                if capability is None:
                    raise AttributeError("TileLang supports_callee_allocated_outputs is unavailable")
                if capability:
                    targets.append(backend)
    except (ImportError, AttributeError) as error:
        log_warning_once(
            logger,
            "Skipping the TileKernels mHC post caller-owned-output workaround: "
            f"TileLang internal APIs are unavailable ({error}). "
            "mHC post will continue with the installed backend's output allocation policy.",
        )
        return

    if targets:
        # Caller-owned outputs avoid the mixed CANN backward DLPack crash.
        # Disable caching because allocation capabilities are absent from cache keys.
        disable_cache()
        for backend in targets:
            # Mutate the shared frozen spec so compilation and adapters see the change.
            object.__setattr__(backend, "supports_callee_allocated_outputs", False)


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
        _disable_callee_allocated_outputs()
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
    The first call disables TileLang caching and callee-owned TVM-FFI outputs
    process-wide when supported; missing workaround APIs warn and are skipped.
    Start a fresh process after changing backends.
    """
    _validate_device(residual.device)
    return _TileKernelsMhcPostFunction.apply(
        h_out.contiguous(), residual.contiguous(), h_post.float().contiguous(), h_res.float().contiguous()
    )
