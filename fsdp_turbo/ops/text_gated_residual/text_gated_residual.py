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

"""Backend-dispatched entry point for the hyper-connection text gated residual.

Implementations live in the backend packages: the portable reference in
``text_gated_residual_eager``, the AscendC fused kernel in
``text_gated_residual_ascendc`` and the Triton kernel in
``text_gated_residual_triton``. The backend is chosen by
``set_ops_backend_config`` (``ops.text_gated_residual``) or the registry
priority order, which falls back when a kernel is unavailable.
"""

import torch

from fsdp_turbo.ops.registry import dispatch_op
from . import text_gated_residual_ascendc, text_gated_residual_eager  # noqa: F401

try:
    from . import text_gated_residual_triton  # noqa: F401
except ModuleNotFoundError as error:  # triton is optional
    if error.name != "triton":
        raise


def text_gated_residual(
    x: torch.Tensor,
    gamma: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_gate: torch.Tensor | None = None,
    *,
    hc_count: int,
    hidden_size: int,
    eps: float = 1e-6,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mix ``hc_count`` residual streams, optionally on a fused kernel.

    Args:
        x: Hyper-connection features shaped ``[..., hc_count * hidden_size]``.
        gamma: Norm weight of the grouped RMSNorm; the multiplier is ``1 + gamma``.
        w_down: Low-rank projection ``[lowrank, hc_count * hidden_size]``.
        w_up: Expansion projection ``[hc_count * hidden_size, lowrank]``.
        w_gate: Optional injection projector ``[hc_count, hc_count * hidden_size]``.
        hc_count: Number of residual streams.
        hidden_size: Size of one stream.
        eps: RMSNorm epsilon.

    Returns:
        The mixed stream, or ``(mixed, x, injection)`` when ``w_gate`` is given.
    """
    return dispatch_op(
        "text_gated_residual",
        x,
        gamma,
        w_down,
        w_up,
        w_gate,
        hc_count=hc_count,
        hidden_size=hidden_size,
        eps=eps,
    )


__all__ = ["text_gated_residual"]
