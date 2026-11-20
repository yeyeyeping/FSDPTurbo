# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Public sparse Lightning Indexer KL gradient interface."""

from .sparse_lightning_indexer_kl_loss_grad import (
    SparseLightningIndexerGradients,
    sparse_lightning_indexer_kl_loss_grad,
)

__all__ = ["SparseLightningIndexerGradients", "sparse_lightning_indexer_kl_loss_grad"]
