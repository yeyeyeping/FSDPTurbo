# Copyright 2026 Huawei Technologies Co., Ltd.
#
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

"""Fixed, disjoint CSA regions for Step-5 training.

Reference algorithms:
https://github.com/earthmanylf/vllm-ascend-step4/blob/main/vllm_ascend/models/step5/dsa_kernels.py
https://gitcode.com/fengrui886/triton-ascend-kernels-1/blob/master/huggingface/testcase/csa_compress_regions_bwd.py

Use per-dimension maxima for stable softmax, matching the training fallback.
The softmax derivative simplifies to p * (key - summary) * upstream.
Each program owns one region/head, so backward needs no atomics or workspace.
"""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from fsdp_turbo.ops.registry import register_op

from .csa_compress_regions_eager import csa_compress_regions_eager


@triton.jit
def _compress_kernel(
    keys,
    logits,
    summary,
    upstream,
    grad_keys,
    grad_logits,
    key_token_stride,
    key_head_stride,
    logit_token_stride,
    logit_head_stride,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    REGION_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    region = tl.program_id(0)
    head = tl.program_id(1)
    tokens = tl.arange(0, BLOCK_T)
    dims = tl.arange(0, BLOCK_D)
    mask = (tokens[:, None] < REGION_SIZE) & (dims[None, :] < DIM)
    absolute_tokens = region.to(tl.int64) * REGION_SIZE + tokens
    key_offsets = absolute_tokens[:, None] * key_token_stride + head * key_head_stride + dims[None, :]
    logit_offsets = absolute_tokens[:, None] * logit_token_stride + head * logit_head_stride + dims[None, :]
    key_values = tl.load(keys + key_offsets, mask=mask, other=0).to(tl.float32)
    logit_values = tl.load(logits + logit_offsets, mask=mask, other=float("-inf")).to(tl.float32)
    # Padded dimensions have no valid tokens; give them a finite shift.
    shift = tl.where(dims < DIM, tl.max(logit_values, axis=0), 0.0)
    weights = tl.exp(logit_values - shift[None, :])
    denominator = tl.sum(weights, axis=0)
    probabilities = weights / tl.where(dims < DIM, denominator, 1.0)[None, :]
    compressed = tl.sum(probabilities * key_values, axis=0)
    output_offsets = (region.to(tl.int64) * HEADS + head) * DIM + dims
    if BACKWARD:
        grad_output = tl.load(upstream + output_offsets, mask=dims < DIM, other=0)
        key_gradient = probabilities * grad_output[None, :]
        logit_gradient = key_gradient * (key_values - compressed[None, :])
        gradient_offsets = (absolute_tokens[:, None] * HEADS + head) * DIM + dims[None, :]
        tl.store(grad_keys + gradient_offsets, key_gradient, mask=mask)
        tl.store(grad_logits + gradient_offsets, logit_gradient, mask=mask)
    else:
        tl.store(summary + output_offsets, compressed, mask=dims < DIM)


class CsaCompressRegionsFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, index_k, index_z, region_size):
        region_count = index_k.shape[0] // region_size
        summary = torch.empty((region_count, *index_k.shape[1:]), device=index_k.device, dtype=torch.float32)
        ctx.save_for_backward(index_k, index_z)
        ctx.region_size = region_size
        _launch(index_k, index_z, summary, summary, index_k, index_z, region_size, False)
        return summary

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_summary):
        index_k, index_z = ctx.saved_tensors
        # The discarded tail must get zeros; kernel only writes complete regions.
        grad_keys = torch.zeros(index_k.shape, dtype=index_k.dtype, device=index_k.device)
        grad_logits = torch.zeros(index_z.shape, dtype=index_z.dtype, device=index_z.device)
        grad_summary = grad_summary.contiguous()
        _launch(index_k, index_z, grad_summary, grad_summary, grad_keys, grad_logits, ctx.region_size, True)
        return grad_keys, grad_logits, None


def _launch(index_k, index_z, summary, upstream, grad_keys, grad_logits, region_size, backward):
    _compress_kernel[(index_k.shape[0] // region_size, index_k.shape[1])](
        index_k,
        index_z,
        summary,
        upstream,
        grad_keys,
        grad_logits,
        index_k.stride(0),
        index_k.stride(1),
        index_z.stride(0),
        index_z.stride(1),
        HEADS=index_k.shape[1],
        DIM=index_k.shape[2],
        REGION_SIZE=region_size,
        BLOCK_T=triton.next_power_of_2(region_size),
        BLOCK_D=triton.next_power_of_2(index_k.shape[2]),
        BACKWARD=backward,
    )


@register_op("csa_compress_regions", "triton", devices=("npu",))
def csa_compress_regions_triton(index_k: torch.Tensor, index_z: torch.Tensor, region_size: int = 8) -> torch.Tensor:
    """Compress regions with first-order Triton autograd or the Torch fallback."""
    supported_dtypes = (torch.float16, torch.bfloat16, torch.float32)
    if (
        index_k.shape[0] < region_size
        or index_k.dtype not in supported_dtypes
        or index_z.dtype not in supported_dtypes
        or region_size > 32
        or index_k.shape[2] > 512
    ):
        return csa_compress_regions_eager(index_k, index_z, region_size)
    if index_k.stride(-1) != 1:
        index_k = index_k.contiguous()
    if index_z.stride(-1) != 1:
        index_z = index_z.contiguous()
    return CsaCompressRegionsFunction.apply(index_k, index_z, region_size)
