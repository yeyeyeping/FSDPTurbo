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

"""SwiGLU activation with an NPU fast path and unchanged eager arithmetic."""

import torch
import torch.nn.functional as F

from fsdp_turbo.ops.quantize import swiglu
from fsdp_turbo.ops.clipped_swiglu import clipped_swiglu


def limited_swiglu(gate_up: torch.Tensor, limit: float | None, *, fused: bool = False) -> torch.Tensor:
    """Preserve the existing activation path unless clipped fusion is enabled."""
    if limit is None or limit <= 0:
        return packed_swiglu(gate_up)
    if fused:
        return clipped_swiglu(gate_up, limit)
    gate, up = gate_up.chunk(2, dim=-1)
    return silu_mul(gate.clamp(max=limit), up.clamp(min=-limit, max=limit))


def silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fuse already-clamped branches without changing their dtype."""
    if gate.device.type == "npu" and gate.numel() > 0:
        return swiglu(torch.cat((gate, up), dim=-1), dim=-1)
    return F.silu(gate) * up


def packed_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    """Use a packed projection directly; empty tensors retain autograd support."""
    if gate_up.device.type == "npu" and gate_up.numel() > 0:
        return swiglu(gate_up.contiguous(), dim=-1)
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up
