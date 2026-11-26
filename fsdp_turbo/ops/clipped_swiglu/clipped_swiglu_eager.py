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

"""Reference clipped SwiGLU, also usable on accelerator tensors."""

import torch
import torch.nn.functional as F

from fsdp_turbo.ops.registry import register_op


@register_op("clipped_swiglu", "eager")
def clipped_swiglu_eager(
    x: torch.Tensor, limit: float, alpha: float = 1.0, bias: float = 0.0, dim: int = -1
) -> torch.Tensor:
    """Compute clipped gate/up activation using portable PyTorch operations."""
    gate, up = x.chunk(2, dim=dim)
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    if alpha == 1.0 and bias == 0.0:
        return F.silu(gate) * up
    return (up + bias) * gate * torch.sigmoid(gate * alpha)
