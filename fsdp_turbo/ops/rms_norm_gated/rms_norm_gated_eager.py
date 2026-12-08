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

from __future__ import annotations

import torch

from fsdp_turbo.ops.registry import register_op


@register_op("rms_norm_gated", "eager")
def rms_norm_gated_eager(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    activation: str = "silu",
) -> torch.Tensor:
    """Gated RMSNorm reference implementation used as the portable fallback."""
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + eps)
    # Apply the gate to the normalized value, not the other way round.
    hidden_states = weight * hidden_states.to(input_dtype)
    gate = gate.to(torch.float32)
    if activation == "silu":
        activated_gate = torch.nn.functional.silu(gate)
    elif activation == "sigmoid":
        activated_gate = torch.sigmoid(gate)
    else:
        raise ValueError(f"Unsupported gated RMSNorm activation: {activation!r}")
    return (hidden_states * activated_gate).to(input_dtype)
