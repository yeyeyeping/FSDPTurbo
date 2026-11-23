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
"""Validated adapter for the training-capable CANN Compressor operator."""

from __future__ import annotations

import torch

from fsdp_turbo.ops.registry import register_op


def _get_compressor_op():
    try:
        # Respect the package's entry-point selection. Importing the standard
        # implementation directly can register Autograd twice when a custom
        # wheel already supplies compressor in the shared namespace.
        from cann_ops_transformer.ops import compressor
    except (ImportError, AttributeError) as error:
        raise ModuleNotFoundError(
            "compressor requires cann_ops_transformer with the "
            "training-capable compressor/compressor-grad operators; "
            "falling back to the eager implementation."
        ) from error
    return compressor


@register_op("compressor", "ascendc", devices=("npu",))
def compressor_ascendc(
    x: torch.Tensor,
    wkv: torch.Tensor,
    wgate: torch.Tensor,
    state_cache: torch.Tensor,
    state_block_table: torch.Tensor,
    ape: torch.Tensor,
    *,
    compress_ratio: int,
    start_pos: torch.Tensor,
) -> torch.Tensor:
    """Compress BSH activations with input-dtype weights and packaged autograd."""
    if x.ndim != 3:
        raise ValueError(f"Compressor x must be BSH, got shape {tuple(x.shape)}")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(f"Compressor x must be FP16/BF16, got {x.dtype}")
    if wkv.ndim != 2 or wgate.shape != wkv.shape:
        raise ValueError("Compressor wkv/wgate must have the same 2-D shape")
    output_dim = wkv.shape[0]
    if x.shape[-1] != wkv.shape[1]:
        raise ValueError("Compressor x and weight hidden dimensions do not match")
    if compress_ratio < 2 or compress_ratio > 128:
        raise ValueError("Compressor compress_ratio must be in [2, 128]")
    if state_cache.dtype != torch.float32 or state_cache.ndim != 3:
        raise TypeError("Compressor state_cache must be a 3-D FP32 tensor")
    if state_cache.shape[-1] != 2 * output_dim:
        raise ValueError("Compressor state_cache last dimension must be 2 * D")
    if not 1 <= state_cache.shape[1] <= 1024:
        raise ValueError("Compressor state_cache block size must be in [1, 1024]")
    if (
        state_block_table.dtype != torch.int32
        or state_block_table.ndim != 2
        or state_block_table.shape[0] != x.shape[0]
    ):
        raise ValueError("Compressor state_block_table must be int32 [B, N]")
    if ape.dtype != torch.float32 or ape.shape != (compress_ratio, output_dim):
        raise ValueError("Compressor ape must be FP32 with shape [ratio, D]")
    if start_pos.dtype != torch.int32 or start_pos.shape != (x.shape[0],):
        raise ValueError("Compressor start_pos must be int32 with shape [B]")

    compressor = _get_compressor_op()
    return compressor(
        x,
        wkv.to(x.dtype),
        wgate.to(x.dtype),
        state_cache,
        ape,
        compress_ratio,
        state_block_table=state_block_table,
        start_pos=start_pos,
        coff=1,
        cache_mode=1,
    )
