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
"""Adapter for CANN FlashAttentionScore used by the DeepSeek vision tower."""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module
from math import sqrt

import torch

from fsdp_turbo.ops.registry import register_op
from .vision_flash_attention_eager import vision_flash_attention as _eager


_FULL_SEQUENCE_TOKENS = 2**31 - 1


@lru_cache(maxsize=1)
def _get_fusion_attention():
    try:
        torch_npu = import_module("torch_npu")
        return torch_npu.npu_fusion_attention
    except (ImportError, AttributeError) as error:
        raise ModuleNotFoundError(
            "ops.vision_flash_attention='ascendc' requires "
            "torch_npu.npu_fusion_attention backed by "
            "FlashAttentionScore/FlashAttentionScoreGrad"
        ) from error


def _validate_kernel_input(tensor: torch.Tensor) -> None:
    if tensor.device.type != "npu":
        raise ValueError("Fused vision FlashAttentionScore requires NPU tensors")
    if tensor.shape[-1] <= 0 or tensor.shape[-1] > 512:
        raise ValueError(f"FlashAttentionScore requires head_dim in [1, 512], got {tensor.shape[-1]}")


@register_op("vision_flash_attention", "ascendc", devices=("npu",))
def vision_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    sequence_ends: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Use CANN for supported BF16 heads; retain SDPA otherwise on every call."""
    if any(tensor.dtype != torch.bfloat16 or tensor.shape[-1] > 512 for tensor in (query, key, value)):
        return _eager(query, key, value, sequence_ends=sequence_ends)
    for tensor in (query, key, value):
        _validate_kernel_input(tensor)
    unbatched = sequence_ends is None and query.ndim == 3
    if unbatched:
        query, key, value = query.unsqueeze(0), key.unsqueeze(0), value.unsqueeze(0)
    query = query.contiguous()
    key = key.contiguous()
    value = value.contiguous()
    outputs = _get_fusion_attention()(
        query,
        key,
        value,
        query.shape[-2],
        input_layout="BSND" if sequence_ends is None else "TND",
        pse=None,
        padding_mask=None,
        atten_mask=None,
        scale=1.0 / sqrt(query.shape[-1]),
        keep_prob=1.0,
        pre_tockens=_FULL_SEQUENCE_TOKENS,
        next_tockens=_FULL_SEQUENCE_TOKENS,
        inner_precise=0,
        prefix=None,
        actual_seq_qlen=sequence_ends,
        actual_seq_kvlen=sequence_ends,
        sparse_mode=0,
    )
    return outputs[0].squeeze(0) if unbatched else outputs[0]
