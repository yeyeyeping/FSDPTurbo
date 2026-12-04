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
