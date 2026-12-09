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

"""Differentiable PyTorch fallback; tensors remain on their original device."""

import torch

from fsdp_turbo.ops.registry import register_op


@register_op("csa_compress_regions", "eager")
def csa_compress_regions_eager(index_k: torch.Tensor, index_z: torch.Tensor, region_size: int = 8) -> torch.Tensor:
    """Return differentiable FP32 summaries for complete token regions."""
    region_count = index_k.shape[0] // region_size
    shape = (region_count, region_size, *index_k.shape[1:])
    keys = index_k[: region_count * region_size].reshape(shape).float()
    logits = index_z[: region_count * region_size].reshape(shape).float()
    return (torch.softmax(logits, dim=1) * keys).sum(dim=1)
