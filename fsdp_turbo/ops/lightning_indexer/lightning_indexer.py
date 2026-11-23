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

"""Backend-dispatched entry points for fused lightning indexers."""

import torch

from fsdp_turbo.ops.registry import dispatch_op

from . import lightning_indexer_eager  # noqa: F401

try:
    from . import lightning_indexer_ascendc  # noqa: F401
except ImportError:
    pass


def fused_lightning_indexer(
    *args: object,
    **kwargs: object,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Dispatch the legacy indexer without changing its call contract."""
    return dispatch_op("fused_lightning_indexer", *args, **kwargs)


def lightning_indexer_topk(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    topk: int,
    cu_seqlens: torch.Tensor | None = None,
    *,
    position_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    return_scores: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Return causal, document-local indices with -1 padding.

    Without boundaries Q/K/weights use BSND/BSD/BSN. With int32
    ``cu_seqlens=[0,...,T]`` they use TND/TD/TN and indices are [T,1,K].
    Weights include all score scaling. TND inputs contain no padding tokens.

    ``position_ids`` shifts each query's causal bound for prefix attention
    (KV-AllGather), and ``attention_mask`` masks padded keys on the reference
    path. The fused kernel derives the causal bound from the query/key lengths
    and has no padding-mask input, so a mask selects the reference path.
    ``return_scores`` also returns the selected indexer scores. Backend
    selection follows ``register_op`` (override it with the ``ops`` config).
    """
    kwargs = {
        "position_ids": position_ids,
        "attention_mask": attention_mask,
        "return_scores": return_scores,
    }
    return dispatch_op("lightning_indexer_topk", query, key, weights, topk, cu_seqlens, **kwargs)


def lightning_indexer_kl_loss(
    query_index: torch.Tensor,
    key_index: torch.Tensor,
    weights: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    query_rope: torch.Tensor | None = None,
    key_rope: torch.Tensor | None = None,
    indices: torch.Tensor | None = None,
    maximum: torch.Tensor | None = None,
    denominator: torch.Tensor | None = None,
    scale: float = 1.0,
    cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean sparse teacher KL with gradients only on indexer Q/K/weights.

    Optional boundaries select unpadded TND inputs as in ``lightning_indexer_topk``;
    teacher Q/K use TND, statistics use [T,H], and the mean covers all T queries.

    ``key_index``/``indices`` accept both the ``[B,S,D]``/``[B,S,K]`` and the
    singleton ``[B,S,1,D]``/``[B,S,1,K]`` layouts. The fused kernel requires the
    main-attention softmax statistics (``maximum``/``denominator``) and the RoPE
    tensors; when they are absent, the portable reference implementation is
    used instead. Backend selection follows ``register_op`` (override it with
    the ``ops`` config).
    """
    if indices is None:
        raise ValueError("lightning_indexer_kl_loss requires the selected top-k indices.")
    args = (
        query_index,
        key_index,
        weights,
        query,
        key,
        query_rope,
        key_rope,
        indices,
        maximum,
        denominator,
        scale,
        cu_seqlens,
    )
    return dispatch_op("lightning_indexer_kl_loss", *args)


def lightning_indexer_score(
    q: torch.Tensor,
    pool_keys: torch.Tensor,
    weights: torch.Tensor,
    valid_candidates: torch.Tensor | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    """Score DSA indexer queries against pooled keys.

    q is [B, S, NH, D], pool_keys is [B, P, D], weights is [B, S, NH]; the
    return is the [B, S, P] float32 pool-score tensor, with masked-out
    candidates at float32 ``min`` so it feeds straight into ``topk``.
    """
    return dispatch_op("lightning_indexer_score", q, pool_keys, weights, valid_candidates, scale)


@torch.no_grad()
def lightning_indexer_compressed_topk(
    query: torch.Tensor,
    compressed_kv: torch.Tensor,
    weights: torch.Tensor,
    *,
    topk: int,
    compress_ratio: int,
    layout: str = "BSND",
) -> torch.Tensor:
    """Select full-sequence compressed keys using the original BSND contract.

    Q[B,S,H,D], KV[B,K,D], W[B,S,H] produce int32[B,S,topk], padded
    with -1. Layout is passed to native metadata and computation. Other
    layouts are not implemented by this wrapper. Selection has no gradient.
    """
    if layout != "BSND":
        raise NotImplementedError("Compressed-key selection currently implements only BSND")
    if topk < 0 or compress_ratio < 1:
        raise ValueError("topk must be non-negative and compress_ratio positive")
    return dispatch_op(
        "lightning_indexer_compressed_topk",
        query,
        compressed_kv,
        weights,
        topk,
        compress_ratio=compress_ratio,
        layout=layout,
    )


__all__ = [
    'fused_lightning_indexer',
    'lightning_indexer_topk',
    'lightning_indexer_kl_loss',
    'lightning_indexer_score',
    'lightning_indexer_compressed_topk',
]
