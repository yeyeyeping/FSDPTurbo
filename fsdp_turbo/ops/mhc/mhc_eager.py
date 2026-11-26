# Copyright 2026 Huawei Technologies Co., Ltd.
# Copyright (c) 2026, The HuggingFace Inc. Team. All rights reserved.
# Copyright (c) 2026 NVIDIA CORPORATION AFFILIATES. All rights reserved.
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

"""Portable PyTorch mHC implementations with autograd."""

import torch
import torch.nn.functional as F

from fsdp_turbo.ops.registry import register_op


def _hc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute coefficients locally, preserving the reference dtype contract."""
    output_dtype = mixes.dtype
    compute_dtype = torch.float32 if output_dtype in (torch.float16, torch.bfloat16) else output_dtype
    mixes = mixes.to(compute_dtype)
    hc_scale = hc_scale.to(compute_dtype)
    hc_base = hc_base.to(compute_dtype)
    hc = hc_mult
    pre_w, post_w, comb_w = mixes.split([hc, hc, hc * hc], dim=-1)
    pre_b, post_b, comb_b = hc_base.split([hc, hc, hc * hc])
    pre_scale, post_scale, comb_scale = hc_scale.unbind(0)
    pre = torch.sigmoid(pre_w * pre_scale + pre_b) + eps
    post = 2 * torch.sigmoid(post_w * post_scale + post_b)

    comb_logits = comb_w.view(*comb_w.shape[:-1], hc, hc) * comb_scale + comb_b.view(hc, hc)
    comb = torch.softmax(comb_logits, dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)

    return pre.to(output_dtype), post.to(output_dtype), comb.to(output_dtype)


def _project_sinkhorn(
    x: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    hc_mult: int,
    num_iters: int,
    hc_eps: float,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    flat_x = x.flatten(-2).float()
    inv_rms = torch.rsqrt(flat_x.square().mean(dim=-1, keepdim=True) + norm_eps)
    mixes = F.linear(flat_x, phi.float()) * inv_rms
    return _hc_split_sinkhorn(mixes, alpha, bias, hc_mult=hc_mult, sinkhorn_iters=num_iters, eps=hc_eps)


@register_op("mhc_pre_sinkhorn", "eager")
def mhc_pre_sinkhorn(
    x: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    *,
    hc_mult: int = 4,
    num_iters: int = 20,
    hc_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    sequence_tile_size: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collapse with current pre weights; sequence tiling applies to AscendC."""
    h_pre, h_post, h_res = _project_sinkhorn(x, phi, alpha, bias, hc_mult, num_iters, hc_eps, norm_eps)
    h_in = torch.sum(h_pre.unsqueeze(-1) * x.float(), dim=-2).to(x.dtype)
    return h_in, h_post, h_res


@register_op("mhc_pre_sinkhorn_premix", "eager")
def mhc_pre_sinkhorn_premix(
    x: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    premix: torch.Tensor,
    *,
    hc_mult: int = 4,
    num_iters: int = 20,
    hc_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    sequence_tile_size: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Match reference arithmetic; sequence_tile_size applies only to AscendC."""
    h_pre, h_post, h_res = _project_sinkhorn(x, phi, alpha, bias, hc_mult, num_iters, hc_eps, norm_eps)
    h_in = torch.sum(premix.unsqueeze(-1) * x.float(), dim=-2).to(x.dtype)
    return h_in, h_post, h_res, h_pre


@register_op("mhc_post", "eager")
def mhc_post(
    h_out: torch.Tensor,
    residual: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
) -> torch.Tensor:
    """Mix streams with FP32 coefficients and return the activation dtype."""
    mixed = (h_res.float().unsqueeze(-1) * residual.float().unsqueeze(-2)).sum(dim=-3)
    return (h_post.float().unsqueeze(-1) * h_out.float().unsqueeze(-2) + mixed).to(h_out.dtype)
