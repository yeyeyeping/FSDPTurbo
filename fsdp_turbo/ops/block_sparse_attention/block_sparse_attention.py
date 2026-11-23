# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Semantic dispatch wrapper for block-sparse attention."""

import torch

from fsdp_turbo.ops.registry import dispatch_op

from . import block_sparse_attention_eager  # noqa: F401

try:
    from . import block_sparse_attention_ascendc  # noqa: F401
except ImportError:
    pass


def block_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_indices: torch.Tensor,
    softmax_scale: float,
    block_size: int,
    topk_blocks: int,
    enable_fast_opt: bool = True,
) -> torch.Tensor:
    """Attend over the key blocks selected for each query token.

    Args:
        query: Query tensor in BNSD layout.
        key: Key tensor in BNSD layout.
        value: Value tensor in BNSD layout.
        block_indices: Selected key-block ids in ``[B, S_q, topk_blocks]``.
            Invalid right-padding slots use ``-1``.
        softmax_scale: Scale applied to query-key products.
        block_size: Number of keys in each selected block.
        topk_blocks: Maximum number of selected blocks per query.
        enable_fast_opt: Whether the NPU backend uses fused zero-sync CSR/BNKQ metadata
            and recompute caching.

    Returns:
        Attention output in BSND layout.
    """
    return dispatch_op(
        "block_sparse_attention",
        query,
        key,
        value,
        block_indices,
        softmax_scale,
        block_size,
        topk_blocks,
        enable_fast_opt=enable_fast_opt,
    )


__all__ = ["block_sparse_attention"]
