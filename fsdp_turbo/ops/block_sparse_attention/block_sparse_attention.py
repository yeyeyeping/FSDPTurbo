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

"""Semantic dispatch wrapper for block-sparse attention."""

from typing import Literal, NamedTuple

import torch

from fsdp_turbo.ops.registry import dispatch_op

from . import block_sparse_attention_eager  # noqa: F401

try:
    from . import block_sparse_attention_ascendc  # noqa: F401
except ImportError:
    pass


class _TndArguments(NamedTuple):
    counts: torch.Tensor
    cu_q: torch.Tensor
    cu_kv: torch.Tensor
    max_seqlen_q: int | None
    max_seqlen_kv: int | None
    backward: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None


def _max_packed_length(offsets: torch.Tensor, token_count: int, maximum: int | None) -> int:
    if offsets.device.type != "cpu" and maximum is not None:
        if maximum < 0:
            raise ValueError("GBSA maximum sequence lengths must be nonnegative")
        return maximum
    lengths = offsets.tolist()
    sizes = [stop - start for start, stop in zip(lengths, lengths[1:])]
    if lengths[0] != 0 or lengths[-1] != token_count or min(sizes) < 0:
        raise ValueError("GBSA cumulative lengths must start at zero, be nondecreasing and cover packed tokens")
    longest = max(sizes)
    if maximum is not None and maximum < longest:
        raise ValueError("GBSA maximum sequence lengths must cover the longest packed sequences")
    return longest if maximum is None else maximum


def _validate_sparse_pattern(indices, counts, batch, kv_heads, query_tokens, backward):
    if backward is None:
        if indices.ndim != 3 or indices.shape[:2] != (kv_heads, query_tokens) or counts.shape != indices.shape[:2]:
            raise ValueError("GBSA forward indices/counts must have shapes [Nkv,Tq,topK] and [Nkv,Tq]")
    elif indices.ndim != 4 or indices.shape[:2] != (batch, kv_heads) or counts.shape != indices.shape[:-1]:
        raise ValueError("GBSA backward indices/counts must have shapes [B,Nkv,Qcap,topK] and [B,Nkv,Qcap]")
    if indices.dtype != torch.int32 or counts.dtype != torch.int32:
        raise ValueError("GBSA sparse indices and counts must be int32")


def _block_sparse_attention_tnd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
    counts: torch.Tensor,
    cu_q: torch.Tensor,
    cu_kv: torch.Tensor,
    scale: float,
    *,
    block_size: int = 8,
    max_seqlen_q: int | None = None,
    max_seqlen_kv: int | None = None,
    backward: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if query.ndim != 3 or key.ndim != 3 or value.shape != key.shape:
        raise ValueError("GBSA TND Q/K/V must be rank-3 and K/V shapes must match")
    if not key.size(1) or not query.size(1) or query.size(1) % key.size(1):
        raise ValueError("GBSA query heads must be a positive multiple of KV heads")
    if not query.size(2) or query.size(2) != key.size(2) or not query.dtype == key.dtype == value.dtype:
        raise ValueError("GBSA Q/K/V must share a positive head dimension and dtype")
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ValueError("GBSA block_size must be a positive integer")
    if cu_q.ndim != 1 or cu_q.numel() < 2 or cu_kv.shape != cu_q.shape:
        raise ValueError("GBSA cumulative lengths must be matching 1D tensors with at least two entries")
    if cu_q.dtype != torch.int64 or cu_kv.dtype != torch.int64:
        raise ValueError("GBSA cumulative lengths must be int64")
    if any(tensor.device != query.device for tensor in (key, value, indices, counts, cu_q, cu_kv, *(backward or ()))):
        raise ValueError("GBSA inputs must share a device")

    _validate_sparse_pattern(indices, counts, cu_q.numel() - 1, key.size(1), query.size(0), backward)
    if backward is None:
        max_seqlen_q = _max_packed_length(cu_q, query.size(0), max_seqlen_q)
        max_seqlen_kv = _max_packed_length(cu_kv, key.size(0), max_seqlen_kv)
    else:
        grad_output, output, _ = backward
        if grad_output.shape != query.shape or output.shape != query.shape:
            raise ValueError("GBSA backward requires grad_output and output matching query")
        _max_packed_length(cu_q, query.size(0), indices.size(2))
        if cu_kv.device.type == "cpu":
            _max_packed_length(cu_kv, key.size(0), None)
    return dispatch_op(
        "block_sparse_attention_tnd",
        query,
        key,
        value,
        indices,
        scale,
        block_size,
        tnd=_TndArguments(counts, cu_q, cu_kv, max_seqlen_q, max_seqlen_kv, backward),
    )


def block_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_indices: torch.Tensor,
    softmax_scale: float,
    block_size: int,
    topk_blocks: int | None = None,
    enable_fast_opt: bool = True,
    *,
    layout: Literal["BNSD", "TND"] = "BNSD",
    counts: torch.Tensor | None = None,
    cu_seqlens: tuple[torch.Tensor, torch.Tensor] | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_kv: int | None = None,
    backward: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Attend over the key blocks selected for each query token.

    BNSD takes Q/K/V [batch,heads,sequence,dim] and block_indices
    [B,Sq,topk_blocks] with -1 for padding. The output is in BSND layout. enable_fast_opt controls AscendC Split-KV metadata and
    recomputation caching.

    TND uses Q/K/V [tokens,heads,dim] and cu_seqlens with int64 cumulative
    Q and KV lengths. Pass sample-local block_indices [Nkv,Tq,topK] and
    counts [Nkv,Tq] to return output and log-sum-exp. For gradients, pass
    backward=(grad_output, output, lse), block_indices [B,Nkv,Qcap,topK]
    and counts [B,Nkv,Qcap] to return dQ, dK and dV. The caller owns
    autograd. Optional maximum lengths bound the longest packed sequences.
    BNSD and TND select backends independently through the existing
    block_sparse_attention and block_sparse_attention_tnd settings.
    """
    if layout == "TND":
        if counts is None or cu_seqlens is None:
            raise ValueError("TND block-sparse attention requires counts and cumulative sequence lengths")
        return _block_sparse_attention_tnd(
            query,
            key,
            value,
            block_indices,
            counts,
            *cu_seqlens,
            softmax_scale,
            block_size=block_size,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_kv=max_seqlen_kv,
            backward=backward,
        )
    if layout != "BNSD":
        raise ValueError(f"Unsupported block-sparse attention layout {layout!r}")
    if topk_blocks is None:
        raise TypeError("BNSD block-sparse attention requires topk_blocks")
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
