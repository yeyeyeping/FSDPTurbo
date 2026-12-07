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

"""text gated residual of the Qwen hyper-connection, portable reference implementation.

The block mixes ``hc_count`` residual streams: a grouped RMSNorm, a low-rank
gate that weights the streams, and an optional injection projector. This is the
reference the fused kernels are checked against, so it is plain PyTorch.
"""

import torch
import torch.nn.functional as F

from fsdp_turbo.ops.registry import register_op


def _grouped_rms_norm(x: torch.Tensor, gamma: torch.Tensor, hidden_size: int, eps: float) -> torch.Tensor:
    """Normalize each ``hidden_size`` group separately, then apply ``1 + gamma``."""
    grouped = x.reshape(*x.shape[:-1], -1, hidden_size)
    z = grouped.float()
    normed = (z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + eps)).flatten(-2)
    return (normed * (1.0 + gamma.float())).type_as(x)


@register_op("text_gated_residual", "eager")
def text_gated_residual_eager(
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
    """Mix the residual streams of ``x`` shaped ``[..., hc_count * hidden_size]``.

    Returns the mixed stream, or ``(mixed, x, injection)`` when ``w_gate`` is
    given: the decoder re-injects the layer output into every stream.
    """
    if gamma is None:
        raise ValueError("text_gated_residual requires the hyper-connection norm weight `gamma`.")
    normed = _grouped_rms_norm(x, gamma, hidden_size, eps)
    stream_weights = F.silu(F.linear(normed, w_down) / hc_count)
    stream_weights = torch.sigmoid(F.linear(stream_weights, w_up))
    streams = normed.unflatten(-1, (hc_count, hidden_size))
    mixed = (stream_weights.unflatten(-1, (hc_count, hidden_size)) * streams).mean(dim=-2)
    if w_gate is None:
        return mixed
    injection = 2 * torch.sigmoid(F.linear(normed, w_gate) / hc_count)
    return mixed, x, injection


__all__ = ["text_gated_residual_eager"]
