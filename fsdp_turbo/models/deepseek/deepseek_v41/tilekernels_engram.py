"""Engram specialization using the TileKernels gate backend."""

import torch

from fsdp_turbo.ops.tilekernels import tilekernels_engram_gate

from .engram import Engram


class TileKernelsEngram(Engram):
    """Reuse reference lookup and WKV projection, replacing only residual gating."""

    def forward(
        self,
        x: torch.Tensor,
        hash_ids: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fetch n-grams, project packed KV and apply TileKernels gating."""
        memory = self.embed(hash_ids).flatten(-2).to(dtype=x.dtype)
        kv = self.wkv(memory)
        return tilekernels_engram_gate(
            x,
            kv,
            self.q_weight,
            self.k_weight,
            self.eps,
            self.clamp_value,
            token_mask,
        )
