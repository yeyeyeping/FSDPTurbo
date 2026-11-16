"""Semantic entry points for explicitly enabled TileKernels operators."""

import torch

from fsdp_turbo.ops.registry import dispatch_op


def tilekernels_mhc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    """Compute mHC post and its four first-order gradients via the registry.

    The owning block's switch selects this entry point, without shape-based
    fallback. NPU uses TileKernels; CPU provides a differentiable reference.
    Unsupported NPU inputs or missing dependencies fail explicitly.
    """
    return dispatch_op("tilekernels_mhc_post", x, residual, post, comb, device_type=residual.device.type)


def tilekernels_engram_gate(
    hidden: torch.Tensor,
    kv: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    eps: float,
    clamp_value: float,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run TileKernels Engram residual gating over precomputed packed KV."""
    return dispatch_op(
        "tilekernels_engram_gate",
        hidden,
        kv,
        query_weight,
        key_weight,
        eps,
        clamp_value,
        token_mask,
        device_type=hidden.device.type,
    )
