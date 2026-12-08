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

"""Public Engram gate operator interface."""

import torch
from fsdp_turbo.ops.registry import dispatch_op
from . import engram_gate_eager, engram_gate_pypto, engram_gate_tilekernels  # noqa: F401


def engram_gate(
    hidden_states: torch.Tensor,
    memory: torch.Tensor,
    wkv_weight: torch.Tensor,
    key_gamma: torch.Tensor,
    query_gamma: torch.Tensor,
    clamp_value: float = 1e-6,
    eps: float = 1e-6,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the configured Engram WKV and gate backend."""
    return dispatch_op(
        "engram_gate", hidden_states, memory, wkv_weight, key_gamma, query_gamma, clamp_value, eps, token_mask
    )


__all__ = ["engram_gate"]
