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

"""CPU reference for TileKernels Engram residual gating."""

import torch

from fsdp_turbo.ops.registry import register_op


@register_op("tilekernels_engram_gate", "cpu")
def tilekernels_engram_gate_cpu(
    hidden: torch.Tensor,
    kv: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    eps: float,
    clamp_value: float,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply per-copy normalized gating and the shared value residual."""
    copies, hidden_size = hidden.shape[-2:]
    key, value = kv.split([copies * hidden_size, hidden_size], dim=-1)
    key = key.float().unflatten(-1, (copies, hidden_size))
    weight = query_weight.float() * key_weight.float()
    states = hidden.float()
    reciprocal = torch.rsqrt(states.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
    dot = (states * weight * key).sum(-1) * reciprocal * hidden_size**-0.5
    magnitude = dot.abs().clamp_min(clamp_value).sqrt()
    gate = torch.sigmoid(torch.where(dot < 0, -magnitude, magnitude))
    if token_mask is not None:
        gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0)
    return (states + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(hidden.dtype)
