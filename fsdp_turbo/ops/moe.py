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
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from fsdp_turbo.ops import dispatch_op

if TYPE_CHECKING:
    from torchao.mxfp8 import MXFP8LinearConfig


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
    from torchao_npu import distributed, mxfp8

    from fsdp_turbo.ops.quantize import (
        dynamic_mx_quant,
        dynamic_mx_quant_with_dual_axis,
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
    if weight_unwrapped.dtype == torch.float32:
        weight_unwrapped = weight_unwrapped.to(torch.bfloat16)

    num_experts = len(group_list)
    if is_post_quant:
        weight_fwd, weight_scale_fwd = weight_unwrapped.get_forward_pair()
        weight_bwd = weight_scale_bwd = None
        weight_fwd = to_gmm_3d(weight_fwd, num_experts, k=x.shape[1])
    else:
        weight_3d = to_gmm_3d(weight_unwrapped, num_experts, k=x.shape[1])
        if grad_enabled:
            if config.quant_format == "W4A8":
                weight_mxfp4, weight_mxscale_mxfp4 = dynamic_mx_quant(
                    weight_3d,
                    axis=-1,
                    round_mode="rint",
                    dst_type=mxfp8.float4_dtype(),
                    block_size=32,
                    scale_alg=0,
                )
                # The operator returns scales for axes -1, -2 in that order.
                # GMM forward contracts on axis -2, the reverse of Linear.
                weight_fwd, weight_scale_bwd_raw, weight_scale_fwd = mx_to_block_mx_quant(
                    weight_mxfp4,
                    weight_mxscale_mxfp4,
                    dst_type=torch.float8_e4m3fn,
                    x_type=mxfp8.float4_dtype(),
                )
                weight_bwd = weight_fwd.transpose(1, 2).contiguous()
                weight_scale_bwd = weight_scale_bwd_raw.transpose(1, 2).contiguous()
            else:
                weight_bwd_raw, weight_scale_bwd_raw, weight_fwd, weight_scale_fwd = dynamic_mx_quant_with_dual_axis(
                    weight_3d, dst_type=config.get_key_dtype("weight")
                )
                weight_bwd = weight_bwd_raw.transpose(1, 2).contiguous()
                weight_scale_bwd = weight_scale_bwd_raw.transpose(1, 2).contiguous()
        else:
            weight_fwd, weight_scale_fwd = dynamic_mx_quant(weight_3d, axis=-2, dst_type=config.get_key_dtype("weight"))
            weight_bwd = torch.empty(0, device=weight_unwrapped.device)
            weight_scale_bwd = torch.empty(0, device=weight_unwrapped.device)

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


def grouped_matmul(inputs, m_split, weights, use_eager=False, weights_layout="linear"):
    """
    Grouped matrix multiplication with automatic device dispatch.

    Args:
        inputs: Input tensor
        m_split: Group sizes
        weights: Weight tensor
        use_eager: If False, use fused (optimized) implementation for current device.
                   If True, use CPU implementation.
        weights_layout: ``"linear"`` (default) expects ``[num_groups, out_dim,
                   in_dim]``; ``"input_major"`` expects ``[num_groups, in_dim,
                   out_dim]`` (the NPU fused layout). The layout is explicit
                   because shape-based detection is ambiguous for square
                   expert weights.

    Returns:
        Result of grouped matrix multiplication
    """
    if weights_layout not in ("linear", "input_major"):
        raise ValueError(f"weights_layout must be 'linear' or 'input_major'; got {weights_layout!r}.")
    device_type = 'cpu' if use_eager else None  # Use CPU implementation if not fused
    return dispatch_op(
        'grouped_matmul',
        inputs,
        m_split,
        weights,
        weights_layout=weights_layout,
        device_type=device_type,
    )


def all2all_grouped_matmul(
    inputs,
    weights,
    group,
    send_counts,
    recv_counts,
    shared_inputs=None,
    shared_weight=None,
    use_eager=False,
    group_list_device=None,
):
    """
    All-to-all communication followed by grouped matrix multiplication.

    Args:
        inputs: Input tensor
        weights: Weight tensor
        group: Process group for distributed communication
        send_counts: Counts of elements to send to each rank
        recv_counts: Counts of elements to receive from each rank
        shared_inputs: Optional shared expert inputs
        shared_weight: Optional shared expert weight
        use_eager: If False, use fused (optimized) implementation for current device.
                   If True, use CPU implementation.
        group_list_device: Optional per-expert token totals ([E_local] int64, device)
                           for backward wgrad group_list, avoiding pageable H2D sync.

    Returns:
        Output tensor(s) - expert output and optionally shared expert output
    """
    device_type = 'cpu' if use_eager else None  # Use CPU implementation if not fused
    return dispatch_op(
        'all2all_grouped_matmul',
        inputs,
        weights,
        group,
        send_counts,
        recv_counts,
        shared_inputs,
        shared_weight,
        group_list_device,
        device_type=device_type,
    )


def grouped_matmul_all2all(
    inputs,
    weights,
    group,
    send_counts,
    recv_counts,
    shared_inputs=None,
    shared_weight=None,
    use_eager=False,
    group_list_device=None,
):
    """
    Grouped matrix multiplication followed by all-to-all communication.

    Args:
        inputs: Input tensor
        weights: Weight tensor
        group: Process group for distributed communication
        send_counts: Counts of elements to send to each rank
        recv_counts: Counts of elements to receive from each rank
        shared_inputs: Optional shared expert inputs
        shared_weight: Optional shared expert weight
        use_eager: If False, use fused (optimized) implementation for current device.
                   If True, use CPU implementation.
        group_list_device: Optional per-expert token totals ([E_local] int64, device)
                           for backward wgrad group_list, avoiding pageable H2D sync.

    Returns:
        Output tensor(s) - expert output and optionally shared expert output
    """
    device_type = 'cpu' if use_eager else None  # Use CPU implementation if not fused
    return dispatch_op(
        'grouped_matmul_all2all',
        inputs,
        weights,
        group,
        send_counts,
        recv_counts,
        shared_inputs,
        shared_weight,
        group_list_device,
        device_type=device_type,
    )


def permute(tokens, indices, num_out_tokens=None, use_eager=False):
    """
    Token permutation for MoE (Mixture of Experts).

    Args:
        tokens: Input tokens tensor [num_tokens, hidden_dim]
        indices: Expert indices tensor [num_tokens] or [num_tokens, topk]
        use_eager: If False, use fused (optimized) implementation for current device.
                   If True, use CPU implementation.

    Returns:
        permuted_tokens: Permuted tokens
        sorted_indices: Indices for unpermutation
    """
    device_type = 'cpu' if use_eager else None  # Use CPU implementation if not fused
    return dispatch_op('permute', tokens, indices, num_out_tokens, device_type=device_type)


def unpermute(permuted_tokens, sorted_indices, probs=None, restore_shape=None, use_eager=False):
    """
    Token unpermutation for MoE (Mixture of Experts).

    Args:
        permuted_tokens: Permuted tokens tensor
        sorted_indices: Indices from permutation operation
        probs: Optional probability weights [num_tokens, topk]
        use_eager: If False, use fused (optimized) implementation for current device.
                   If True, use CPU implementation.

    Returns:
        unpermuted_tokens: Unpermuted tokens
    """
    device_type = 'cpu' if use_eager else None  # Use CPU implementation if not fused
    # if permuted_tokens.size(0) != sorted_indices.numel():
    #     raise AssertionError(f'permuted tokens({permuted_tokens.size(0)}) != sorted indices({sorted_indices.size()})')
    return dispatch_op('unpermute', permuted_tokens, sorted_indices, probs, restore_shape, device_type=device_type)


def swiglu(inputs, dim=-1, fused=True):
    """
    SwiGLU activation function.

    Args:
        inputs: Input tensor
        dim: Dimension along which to split the tensor
        fused: If True, use fused (optimized) implementation for current device.
               If False, use CPU implementation.

    Returns:
        Output tensor after applying SwiGLU activation
    """
    device_type = 'cpu' if not fused else inputs.device.type  # CPU tensors dispatch to the CPU implementation
    return dispatch_op('swiglu', inputs, dim, device_type=device_type)


def clamp_swiglu(inputs, dim=-1, fused=True, limit=0.0):
    y1, y2 = torch.chunk(inputs, 2, dim=-1)
    if limit > 0:
        y1 = y1.clamp(min=None, max=limit)
        y2 = y2.clamp(min=-limit, max=limit)
    return swiglu(torch.cat([y1, y2], dim=-1), dim=dim, fused=fused)


def eager_clipped_swiglu(inputs, dim=-1, swiglu_alpha=1.702, swiglu_limit=7.0):
    """MiniMax clipped SwiGLU eager"""
    if dim < 0:
        dim = inputs.dim() + dim
    if inputs.numel() == 0 or inputs.shape[dim] % 2 != 0:
        raise ValueError("clipped_swiglu input dim must be even and non-empty")
    if swiglu_limit < 0:
        raise ValueError(f"swiglu_limit must be >= 0, got {swiglu_limit}")

    gate, up = torch.chunk(inputs, 2, dim=dim)
    gate = gate.clamp(max=swiglu_limit)
    up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
    return (up + 1.0) * gate * torch.sigmoid(gate * swiglu_alpha)


def clipped_swiglu(inputs, dim=-1, fused=True, swiglu_alpha=1.702, swiglu_limit=7.0):
    return eager_clipped_swiglu(inputs, dim=dim, swiglu_alpha=swiglu_alpha, swiglu_limit=swiglu_limit)
