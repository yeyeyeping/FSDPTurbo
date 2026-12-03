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

"""MX grouped GEMM quantization and weight reuse within each chunk pair."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torchao.mxfp8 import MXFP8LinearConfig


_MX_WEIGHT_CACHE: ContextVar[dict | None] = ContextVar("mx_weight_cache", default=None)


@contextmanager
def reuse_mx_quant_weights() -> Iterator[None]:
    """Share contiguous MX weight preparations within one chunk pair, including replay."""
    token = _MX_WEIGHT_CACHE.set({})
    try:
        yield
    finally:
        _MX_WEIGHT_CACHE.reset(token)


def mx_quant_weight_reuse_enabled() -> bool:
    """Whether this call is inside a chunk-pair weight preparation scope."""
    return _MX_WEIGHT_CACHE.get() is not None


def _prepare_mxfp8_weight(
    weight: torch.Tensor,
    local_weight: torch.Tensor,
    num_experts: int,
    in_features: int,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare forward/backward weight layouts, reusing them within the current chunk pair."""
    from fsdp_turbo.ops.quantize import dynamic_mx_quant_with_dual_axis
    from fsdp_turbo.utils.gmm_layout import to_gmm_3d

    cache = _MX_WEIGHT_CACHE.get({})
    key = (weight, weight._version, num_experts, in_features, dtype)
    cached = cache.get(key)
    if cached is not None:
        return cached

    if local_weight.dtype == torch.float32:
        local_weight = local_weight.to(torch.bfloat16)
    weight_3d = to_gmm_3d(local_weight, num_experts, k=in_features)
    weight_bwd, scale_bwd, weight_fwd, scale_fwd = dynamic_mx_quant_with_dual_axis(weight_3d, dst_type=dtype)
    prepared = (
        weight_fwd,
        scale_fwd,
        weight_bwd.transpose(1, 2).contiguous(),
        scale_bwd.transpose(1, 2).contiguous(),
    )
    cache[key] = prepared
    return prepared


def mx_quant_group_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    group_list: torch.Tensor,
    config: MXFP8LinearConfig,
    grad_enabled: bool = True,
    group_list_type: int = 0,
    weight_owner: torch.nn.Module | None = None,
    weight_attr: str | None = None,
) -> torch.Tensor:
    """Quantize inputs and weights before the MX grouped matrix multiplication.

    ``group_list_type`` is 0 for cumulative token counts and 1 for counts.
    Weights may be plain tensors or torchao-ascend's LP-AG tensor subclasses.
    ``weight_owner`` and ``weight_attr`` identify the live weight for backward
    after recomputation replaces an all-gathered weight.
    """
    from torchao_ascend import distributed, mxfp8

    from fsdp_turbo.ops.quantize import (
        dynamic_mx_quant,
        mx_grouped_matmul,
        mx_to_block_mx_quant,
    )
    from fsdp_turbo.utils.gmm_layout import to_gmm_3d

    x_fp8, x_scale = dynamic_mx_quant(x, axis=-1, dst_type=config.get_key_dtype("inputs"))
    x_fp8 = mxfp8.view_as_n_dim(x_fp8, 2)

    weight_unwrapped = weight.data if isinstance(weight, torch.nn.Parameter) else weight
    if isinstance(weight_unwrapped, distributed.PreQuantWeight):
        weight_unwrapped = weight_unwrapped._tensor
    if hasattr(weight_unwrapped, "to_local"):
        weight_unwrapped = weight_unwrapped.to_local()

    is_post_quant = isinstance(weight_unwrapped, distributed.PostQuantWeight)
    weight_shape = weight_unwrapped.shape
    num_experts = len(group_list)
    if is_post_quant:
        weight_fwd, weight_scale_fwd = weight_unwrapped.get_forward_pair()
        weight_bwd = weight_scale_bwd = None
        weight_fwd = to_gmm_3d(weight_fwd, num_experts, k=x.shape[1])
    elif not grad_enabled:
        if weight_unwrapped.dtype == torch.float32:
            weight_unwrapped = weight_unwrapped.to(torch.bfloat16)
        weight_3d = to_gmm_3d(weight_unwrapped, num_experts, k=x.shape[1])
        weight_fwd, weight_scale_fwd = dynamic_mx_quant(weight_3d, axis=-2, dst_type=config.get_key_dtype("weight"))
        weight_bwd = torch.empty(0, device=weight_unwrapped.device)
        weight_scale_bwd = torch.empty(0, device=weight_unwrapped.device)
    elif config.quant_format == "W4A8":
        if weight_unwrapped.dtype == torch.float32:
            weight_unwrapped = weight_unwrapped.to(torch.bfloat16)
        weight_3d = to_gmm_3d(weight_unwrapped, num_experts, k=x.shape[1])
        weight_mxfp4, weight_mxscale_mxfp4 = dynamic_mx_quant(
            weight_3d,
            axis=-1,
            round_mode="rint",
            dst_type=mxfp8.float4_dtype(),
            block_size=32,
            scale_alg=0,
        )
        # GMM forward contracts on axis -2; backward uses the transposed axis -1 scales.
        weight_fwd, weight_scale_bwd_raw, weight_scale_fwd = mx_to_block_mx_quant(
            weight_mxfp4,
            weight_mxscale_mxfp4,
            dst_type=torch.float8_e4m3fn,
            x_type=mxfp8.float4_dtype(),
        )
        weight_bwd = weight_fwd.transpose(1, 2).contiguous()
        weight_scale_bwd = weight_scale_bwd_raw.transpose(1, 2).contiguous()
    else:
        weight_fwd, weight_scale_fwd, weight_bwd, weight_scale_bwd = _prepare_mxfp8_weight(
            weight, weight_unwrapped, num_experts, x.shape[1], config.get_key_dtype("weight")
        )

    return mx_grouped_matmul(
        x,
        weight,
        x_fp8,
        x_scale,
        weight_fwd,
        weight_scale_fwd,
        weight_bwd,
        weight_scale_bwd,
        weight_shape,
        config.get_key_dtype("grads"),
        config.get_key_dtype("inputs"),
        x.dtype,
        group_list,
        group_list_type,
        weight_owner,
        weight_attr,
    )
