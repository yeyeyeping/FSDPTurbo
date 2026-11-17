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
"""Native BSND fused attention over the exact selected support."""

import torch
import torch_npu

from fsdp_turbo.ops.registry import register_op


@register_op("selected_attention", "npu")
def selected_attention_npu(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Preserve native FA outputs/statistics used by GLM53 fused Indexer KL."""
    result = torch_npu.npu_fusion_attention(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        query.shape[2],
        "BSND",
        atten_mask=mask,
        scale=scale,
        keep_prob=1.0,
        sparse_mode=0,
    )
    maximum, total = (tensor[..., 0].permute(0, 2, 1).unsqueeze(1).contiguous() for tensor in result[1:3])
    return result[0].contiguous(), maximum, total
