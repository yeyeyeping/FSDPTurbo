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

"""Lazy TileKernels Engram gate autograd adapter for Ascend 950."""

import logging
from functools import lru_cache
from importlib import import_module

import torch
from torch.autograd.function import once_differentiable

from fsdp_turbo.ops.registry import register_op
from fsdp_turbo.utils.log import print_rank

logger = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _validate_device(device: torch.device) -> None:
    if "950" not in torch.accelerator.get_device_name(device):
        raise ValueError("TileKernels Engram gate currently requires Ascend 950.")


@lru_cache(maxsize=1)
def _load_kernels():
    try:
        forward = import_module("tile_kernels.engram.engram_gate_fwd_kernel").engram_gate_fwd
        backward = import_module("tile_kernels.engram.engram_gate_bwd_kernel").engram_gate_bwd
    except (ImportError, AttributeError) as error:
        raise RuntimeError(
            "TileKernels Engram gate requires matching tile-kernels and TileLang packages. "
            "Set model.engram_gate_impl to 'eager' to restore the original backend."
        ) from error
    print_rank(logger.info, "Using TileKernels Engram gate forward/backward")
    return forward, backward


class _TileKernelsEngramGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, kv, query_weight, key_weight, eps, clamp_value, token_mask):
        forward, _ = _load_kernels()
        copies, hidden_size = hidden.shape[-2:]
        states = hidden.reshape(-1, copies, hidden_size).contiguous()
        packed_kv = kv.reshape(-1, copies + 1, hidden_size).contiguous()
        query_dtype = query_weight.dtype
        key_dtype = key_weight.dtype
        query_weight = query_weight.float().contiguous()
        key_weight = key_weight.float().contiguous()
        weight = query_weight * key_weight
        image_mask = None if token_mask is None else (~token_mask).reshape(-1).contiguous()
        output, *statistics = forward(
            states,
            packed_kv,
            weight,
            eps,
            clamp_value,
            image_token_mask=image_mask,
            inplace=False,
        )
        ctx.save_for_backward(
            states,
            packed_kv,
            query_weight,
            key_weight,
            weight,
            *statistics,
            *(() if image_mask is None else (image_mask,)),
        )
        ctx.has_mask = image_mask is not None
        ctx.clamp_value = clamp_value
        ctx.hidden_shape = hidden.shape
        ctx.kv_shape = kv.shape
        ctx.query_dtype = query_dtype
        ctx.key_dtype = key_dtype
        return output.reshape(hidden.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        _, backward = _load_kernels()
        states, packed_kv, query_weight, key_weight, weight, *statistics = ctx.saved_tensors
        image_mask = statistics.pop() if ctx.has_mask else None
        grad_states, grad_kv, partial_weight = backward(
            grad_output.reshape_as(states).contiguous(),
            states,
            packed_kv,
            weight,
            *statistics,
            ctx.clamp_value,
            image_token_mask=image_mask,
        )
        grad_weight = partial_weight.sum(dim=0)
        return (
            grad_states.reshape(ctx.hidden_shape),
            grad_kv.reshape(ctx.kv_shape),
            (grad_weight * key_weight).to(ctx.query_dtype),
            (grad_weight * query_weight).to(ctx.key_dtype),
            None,
            None,
            None,
        )


@register_op("tilekernels_engram_gate", "npu")
def tilekernels_engram_gate_npu(
    hidden: torch.Tensor,
    kv: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    eps: float,
    clamp_value: float,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fuse Engram residual gating and return ordinary first-order gradients."""
    _validate_device(hidden.device)
    copies, hidden_size = hidden.shape[-2:]
    if hidden.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16 or copies != 4 or hidden_size % 256:
        raise ValueError(
            "TileKernels Engram gate requires BF16 hidden/KV, four copies and hidden size divisible by 256."
        )
    return _TileKernelsEngramGate.apply(
        hidden,
        kv,
        query_weight,
        key_weight,
        eps,
        clamp_value,
        token_mask,
    )
