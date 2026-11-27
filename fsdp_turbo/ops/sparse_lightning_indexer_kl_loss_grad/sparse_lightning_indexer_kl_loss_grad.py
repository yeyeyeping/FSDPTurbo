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
