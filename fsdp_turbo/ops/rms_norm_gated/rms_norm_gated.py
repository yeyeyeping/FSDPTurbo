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

"""Gated RMSNorm with a backend-dispatched fused path and an eager reference."""

from __future__ import annotations

import torch

from fsdp_turbo.ops.registry import dispatch_op
from . import rms_norm_gated_eager  # noqa: F401

try:
    from . import rms_norm_gated_triton  # noqa: F401
except ModuleNotFoundError as error:  # triton is optional; the eager path stays available
    if error.name != "triton":
        raise


def rms_norm_gated(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    activation: str = "silu",
) -> torch.Tensor:
    """Apply RMSNorm on ``hidden_states`` and multiply the result by the gated activation.

    Args:
        hidden_states: Normalization input, shape ``[..., hidden]``.
        gate: Gate input with the same shape as ``hidden_states``.
        weight: RMSNorm scale, shape ``[hidden]``.
        eps: Reciprocal-square-root epsilon.
        activation: Gate activation, ``silu`` or ``sigmoid``.

    Returns:
        Gated normalized tensor with the dtype and shape of ``hidden_states``.
    """
    return dispatch_op(
        "rms_norm_gated",
        hidden_states,
        gate,
        weight,
        eps,
        activation=activation,
    )
