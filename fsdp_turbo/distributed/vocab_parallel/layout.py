"""Logical dimensions of embeddings managed by vocabulary parallelism."""

import torch


def vocab_table_rows(model: torch.nn.Module) -> dict[str, int]:
    """Return logical row counts keyed by canonical parameter name, excluding VP padding."""
    return {
        f"{name}.weight" if name else "weight": module.num_embeddings
        for name, module in model.named_modules()
        if hasattr(module, "_vp_vocab_start_index")
    }
