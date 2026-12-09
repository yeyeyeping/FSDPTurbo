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

"""Forward-only fused Ascend dot and logsumexp for causal region attention scores."""

import logging

import torch
import triton
import triton.language as tl
from triton.compiler.errors import MLIRCompilationError

from fsdp_turbo.ops.registry import register_op
from fsdp_turbo.utils.log import print_rank

from .region_attention_logsumexp_eager import region_attention_logsumexp_eager


_BLOCK_REGIONS_BY_DEVICE: dict[tuple[torch.device, bool], int] = {}
logger = logging.getLogger(__name__)


@triton.jit(do_not_specialize=["query_start"])
def _region_attention_logsumexp_kernel(
    query_ptr,
    key_ptr,
    output_ptr,
    query_start,
    query_count: tl.constexpr,
    region_count: tl.constexpr,
    query_stride_c: tl.constexpr,
    query_stride_g: tl.constexpr,
    query_stride_h: tl.constexpr,
    key_stride_r: tl.constexpr,
    key_stride_t: tl.constexpr,
    key_stride_g: tl.constexpr,
    group_count: tl.constexpr,
    head_count: tl.constexpr,
    region_size: tl.constexpr,
    head_dim: tl.constexpr,
    FLAT_REDUCTION: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
    REGION_TILES_PER_PROGRAM: tl.constexpr,
    region_program_count: tl.constexpr,
):
    program_id = tl.program_id(0)
    group = program_id % group_count
    region_program = (program_id // group_count) % region_program_count
    query_base = (program_id // (group_count * region_program_count)) * BLOCK_Q
    query_ids = query_base + tl.arange(0, BLOCK_Q)
    query_rows = tl.arange(0, BLOCK_Q * head_count)
    query_tokens = query_base + query_rows // head_count
    query_heads = query_rows % head_count
    key_rows = tl.arange(0, BLOCK_R * region_size)
    key_tokens = key_rows % region_size

    for region_tile in range(REGION_TILES_PER_PROGRAM):
        region_base = (region_program * REGION_TILES_PER_PROGRAM + region_tile) * BLOCK_R
        region_ids = region_base + tl.arange(0, BLOCK_R)
        if (region_base < region_count) & (region_base < (query_start + query_base + BLOCK_Q - 1) // region_size):
            key_regions = region_base + key_rows // region_size
            accum = tl.zeros((BLOCK_Q * head_count, BLOCK_R * region_size), tl.float32)
            for dim_base in range(0, head_dim, BLOCK_D):
                dims = dim_base + tl.arange(0, BLOCK_D)
                query_values = tl.load(
                    query_ptr
                    + query_tokens[:, None] * query_stride_c
                    + group * query_stride_g
                    + query_heads[:, None] * query_stride_h
                    + dims[None, :],
                    mask=(query_tokens[:, None] < query_count) & (dims[None, :] < head_dim),
                    other=0.0,
                )
                key_values = tl.load(
                    key_ptr
                    + key_regions[:, None] * key_stride_r
                    + key_tokens[:, None] * key_stride_t
                    + group * key_stride_g
                    + dims[None, :],
                    mask=(key_regions[:, None] < region_count) & (dims[None, :] < head_dim),
                    other=0.0,
                )
                accum += tl.dot(query_values, tl.trans(key_values))

            scores = tl.reshape(accum, (BLOCK_Q, head_count, BLOCK_R, region_size))
            if FLAT_REDUCTION:
                flat_scores = tl.reshape(
                    tl.permute(scores, (0, 2, 1, 3)),
                    (BLOCK_Q, BLOCK_R, head_count * region_size),
                )
                maximum = tl.max(flat_scores, axis=2)
                exp_sum = tl.sum(tl.exp(flat_scores - maximum[:, :, None]), axis=2)
            else:
                maximum = tl.max(tl.max(scores, axis=3), axis=1)
                exp_sum = tl.sum(tl.sum(tl.exp(scores - maximum[:, None, :, None]), axis=3), axis=1)
            reduced = maximum + tl.log(exp_sum)
            visible = region_ids[None, :] < (query_start + query_ids[:, None]) // region_size
            reduced = tl.where(visible, reduced, -float("inf"))
        else:
            reduced = tl.full((BLOCK_Q, BLOCK_R), -float("inf"), tl.float32)

        output_offsets = query_ids[:, None] * group_count * region_count + group * region_count + region_ids[None, :]
        tl.store(
            output_ptr + output_offsets,
            reduced,
            mask=(query_ids[:, None] < query_count) & (region_ids[None, :] < region_count),
        )


@register_op("region_attention_logsumexp", "triton", devices=("npu",))
def region_attention_logsumexp_triton(
    query: torch.Tensor,
    region_keys: torch.Tensor,
    query_start: int,
    *,
    flat_reduction: bool = True,
) -> torch.Tensor:
    """Write FP32 scores, using the reference path for unsupported inputs."""
    supported_layout = query.shape[1:] == (4, 16, 192) and region_keys.shape[1:] == (8, 4, 192)
    supported_dtype = query.dtype in (torch.bfloat16, torch.float16) and region_keys.dtype == query.dtype
    if query.size(0) == 0 or region_keys.size(0) == 0 or not supported_layout or not supported_dtype:
        return region_attention_logsumexp_eager(query, region_keys, query_start)
    query = query.contiguous()
    region_keys = region_keys.contiguous()
    query_count, group_count, head_count, head_dim = query.shape
    region_count, region_size = region_keys.shape[:2]
    output = torch.empty((query_count, group_count, region_count), device=query.device, dtype=torch.float32)
    block_queries = 8
    cache_key = (query.device, flat_reduction)
    preferred_block_regions = _BLOCK_REGIONS_BY_DEVICE.get(cache_key, 16)
    for block_regions in (preferred_block_regions, 8) if preferred_block_regions == 16 else (8,):
        region_tiles_per_program = 64 // block_regions
        region_program_count = triton.cdiv(region_count, 64)
        try:
            _region_attention_logsumexp_kernel[
                (triton.cdiv(query_count, block_queries) * region_program_count * group_count,)
            ](
                query,
                region_keys,
                output,
                query_start,
                query_count,
                region_count,
                query.stride(0),
                query.stride(1),
                query.stride(2),
                region_keys.stride(0),
                region_keys.stride(1),
                region_keys.stride(2),
                group_count,
                head_count,
                region_size,
                head_dim,
                flat_reduction,
                block_queries,
                block_regions,
                64,
                region_tiles_per_program,
                region_program_count,
                num_warps=4,
                multibuffer=False,
            )
            _BLOCK_REGIONS_BY_DEVICE[cache_key] = block_regions
            break
        except MLIRCompilationError as error:
            if block_regions == 8 or "ub overflow" not in str(error).lower():
                raise
            print_rank(logger.warning, "Region logsumexp 8x16 tile exceeds UB; retrying with 8x8")
    return output
