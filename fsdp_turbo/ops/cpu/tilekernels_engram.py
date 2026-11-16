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
