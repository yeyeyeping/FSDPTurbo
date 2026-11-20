# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Backend-dispatched sparse Lightning Indexer KL derivatives."""

from typing import NamedTuple

import torch

from fsdp_turbo.ops.registry import dispatch_op

from . import sparse_lightning_indexer_kl_loss_grad_ascendc, sparse_lightning_indexer_kl_loss_grad_eager  # noqa: F401


class SparseLightningIndexerGradients(NamedTuple):
    """Unnormalized indexer derivatives and its selected probability distribution."""

    query: torch.Tensor
    key: torch.Tensor
    weights: torch.Tensor
    probabilities: torch.Tensor


def sparse_lightning_indexer_kl_loss_grad(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    indices: torch.Tensor,
    teacher: torch.Tensor,
    *,
    compress_ratio: int = 4,
    residual: int = 0,
    layout: str = "BSND",
) -> SparseLightningIndexerGradients:
    """Return derivatives of the summed, unnormalized teacher cross entropy.

    Query uses [B,S,H,D], key uses [B,K,D], and weights use [B,S,H].
    Indices and teacher use [B,S,topk]; teacher retains compressed attention
    mass. Probabilities have the same shape. No loss coefficient, token mean,
    accumulation factor or metric side effect is applied here.
    """
    if layout != "BSND":
        raise ValueError("Sparse Lightning Indexer KL gradients currently support layout='BSND' only")
    return SparseLightningIndexerGradients(
        *dispatch_op(
            "sparse_lightning_indexer_kl_loss_grad",
            query,
            key,
            weights,
            indices,
            teacher,
            compress_ratio=compress_ratio,
            residual=residual,
            layout=layout,
        )
    )
