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

"""Ascend implementation of block-sparse attention."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from functools import lru_cache
from types import ModuleType
from typing import TYPE_CHECKING

import torch

from fsdp_turbo.ops.registry import register_op

if TYPE_CHECKING:
    from .block_sparse_attention import _TndArguments


@lru_cache(maxsize=1)
def _load_cann_ops_transformer() -> ModuleType:
    """Load the optional CANN Python extension."""
    try:
        return importlib.import_module("cann_ops_transformer")
    except ImportError as error:
        raise ModuleNotFoundError("The CANN block-sparse attention bindings could not be loaded") from error


@lru_cache(maxsize=1)
def _load_block_sparse_attention_grad_module() -> ModuleType:
    """Load the standard CANN gradient binding shared by BNSD and TND."""
    try:
        module = importlib.import_module(
            "cann_ops_transformer.ops.attention.generic_block_sparse_attention_grad.generic_block_sparse_attention_grad"
        )
    except ImportError as error:
        raise ModuleNotFoundError("The CANN GBSA gradient module could not be loaded") from error
    if not callable(getattr(module, "generic_block_sparse_attention_grad", None)):
        raise ModuleNotFoundError("The CANN GenericBlockSparseAttentionGrad binding is unavailable")
    return module


def _get_cann_ops_transformer():
    try:
        return _load_cann_ops_transformer()
    except ImportError as error:
        raise RuntimeError(
            "Block-sparse attention requires cann_ops_transformer with "
            "build_k2q_csr and minimax_sparse_attention_split_kv."
        ) from error


def _get_split_kv_ops():
    """Load the CANN package that provides split-KV forward and CSR helpers."""
    for module_name in ("custom_ops", "cann_ops_transformer"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        if hasattr(module, "build_k2q_csr") and (
            hasattr(module, "npu_minimax_sparse_attention_split_kv")
            or hasattr(module, "minimax_sparse_attention_split_kv")
        ):
            return module
    raise RuntimeError(
        "Block-sparse attention requires build_k2q_csr and "
        "minimax_sparse_attention_split_kv from a compatible CANN package."
    )


def _build_backward_bnkq(
    q2k_indices: torch.Tensor,
    num_kv_heads: int,
    num_kv_blocks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transpose Q-to-KV block ids into GBSAG's KV-to-Q BNKQ format."""
    batch, q_len, topk = q2k_indices.shape
    device = q2k_indices.device
    q2k = q2k_indices.to(torch.int64)
    valid = q2k >= 0
    safe_block = torch.where(
        valid,
        q2k,
        torch.full_like(q2k, num_kv_blocks),
    )
    q_pos = torch.arange(q_len, dtype=torch.int64, device=device).view(1, q_len, 1).expand(batch, -1, topk)
    batch_pos = torch.arange(batch, dtype=torch.int64, device=device).view(batch, 1, 1).expand(-1, q_len, topk)
    kv_head_pos = (
        torch.arange(num_kv_heads, dtype=torch.int64, device=device)
        .view(num_kv_heads, 1, 1, 1)
        .expand(-1, batch, q_len, topk)
    )

    batch_pos = batch_pos.unsqueeze(0).expand(num_kv_heads, -1, -1, -1)
    q_pos_4d = q_pos.unsqueeze(0).expand(num_kv_heads, -1, -1, -1)
    safe_block = safe_block.unsqueeze(0).expand(num_kv_heads, -1, -1, -1)

    row_stride = q_len
    kv_head_stride = (num_kv_blocks + 1) * row_stride
    batch_stride = num_kv_heads * kv_head_stride
    dest = batch_pos * batch_stride + kv_head_pos * kv_head_stride + safe_block * row_stride + q_pos_4d
    dest_flat = dest.permute(1, 0, 2, 3).reshape(-1)
    valid_flat = valid.unsqueeze(0).expand(num_kv_heads, -1, -1, -1).to(torch.int32).permute(1, 0, 2, 3).reshape(-1)

    indicator = torch.zeros(
        (batch, num_kv_heads, num_kv_blocks + 1, q_len),
        dtype=torch.int32,
        device=device,
    )
    indicator.view(-1).scatter_(0, dest_flat, valid_flat)
    rank_ext = indicator.cumsum(dim=-1)
    entry_rank = (rank_ext.view(-1).gather(0, dest_flat) - 1).reshape_as(dest)
    compact_dest = dest - q_pos_4d + entry_rank.clamp_min(0)

    dense = torch.full(
        (batch * num_kv_heads * (num_kv_blocks + 1) * q_len,),
        -1,
        dtype=torch.int32,
        device=device,
    )
    dense.scatter_(
        0,
        compact_dest.permute(1, 0, 2, 3).reshape(-1),
        (
            torch.where(valid, q_pos, torch.full_like(q_pos, -1))
            .to(torch.int32)
            .unsqueeze(0)
            .expand(num_kv_heads, -1, -1, -1)
            .permute(1, 0, 2, 3)
            .reshape(-1)
        ),
    )
    sparse_indices = dense.reshape(batch, num_kv_heads, num_kv_blocks + 1, q_len)[:, :, :num_kv_blocks, :].contiguous()
    sparse_count = indicator[:, :, :num_kv_blocks, :].sum(dim=-1).to(torch.int32).contiguous()
    return sparse_indices, sparse_count


def _fast_csr_and_bnkq_meta(
    block_indices: torch.Tensor,
    num_kv_heads: int,
    block_size: int,
    kv_len: int,
):
    """Build single-head CSR and BNKQ metadata without host sync or AI_CPU searchsorted."""
    q2k = block_indices.to(torch.int32).contiguous()
    batch, q_len, top_k = q2k.shape
    device = q2k.device
    num_kv_blocks = kv_len // block_size
    total_q = batch * q_len
    total_rows = batch * num_kv_blocks
    nnz_upper = total_q * top_k

    if batch == 1:
        row_flat = q2k.reshape(1, nnz_upper).to(torch.int64)
        valid_flat = (row_flat >= 0) & (row_flat < num_kv_blocks)
    else:
        b_ids = (torch.arange(total_q, device=device, dtype=torch.int64) // q_len).view(1, total_q, 1)
        local_kv = q2k.to(torch.int64).reshape(1, total_q, top_k)
        valid_flat = ((local_kv >= 0) & (local_kv < num_kv_blocks)).reshape(1, nnz_upper)
        row_flat = (b_ids * num_kv_blocks + local_kv.clamp(0, max(num_kv_blocks - 1, 0))).reshape(1, nnz_upper)

    q_arange = torch.arange(total_q, device=device, dtype=torch.int32)
    q_flat = q_arange.view(1, total_q, 1).expand(1, total_q, top_k).reshape(1, nnz_upper)
    slot_flat = (
        torch.arange(top_k, device=device, dtype=torch.int32)
        .view(1, 1, top_k)
        .expand(1, total_q, top_k)
        .reshape(1, nnz_upper)
    )
    safe_rows = torch.where(valid_flat, row_flat, torch.zeros_like(row_flat))
    counts = torch.zeros((1, total_rows), dtype=torch.int32, device=device)
    counts.scatter_add_(1, safe_rows, valid_flat.to(torch.int32))
    row_ptr = torch.zeros((1, total_rows + 1), dtype=torch.int32, device=device)
    row_ptr[:, 1:] = counts.cumsum(dim=1, dtype=torch.int32)

    row_keys = torch.where(
        valid_flat,
        row_flat,
        torch.full_like(row_flat, total_rows),
    )
    sort_idx = row_keys.to(torch.float32).argsort(dim=1, stable=True)
    sorted_q = q_flat.gather(1, sort_idx)
    sorted_slot = slot_flat.gather(1, sort_idx)
    sorted_rows = safe_rows.gather(1, sort_idx)

    pos_in_nnz = torch.arange(nnz_upper, device=device, dtype=torch.int32).unsqueeze(0)
    keep = pos_in_nnz < row_ptr[:, -1:]
    neg = torch.full((), -1, dtype=torch.int32, device=device)
    q_indices = torch.where(keep, sorted_q, neg)
    slot_indices = torch.where(keep, sorted_slot, neg)

    return (
        row_ptr.expand(num_kv_heads, -1).contiguous(),
        q_indices.expand(num_kv_heads, -1).contiguous(),
        slot_indices.expand(num_kv_heads, -1).contiguous(),
        sorted_rows,
        row_ptr,
        q_indices,
        counts,
        keep,
    )


def _bnkq_from_csr_meta(
    sorted_rows: torch.Tensor,
    row_ptr_1h: torch.Tensor,
    q_indices_1h: torch.Tensor,
    counts_1h: torch.Tensor,
    keep: torch.Tensor,
    batch: int,
    num_kv_heads: int,
    num_kv_blocks: int,
    q_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive GBSAG BNKQ indices and counts directly from sorted CSR arrays."""
    device = sorted_rows.device
    total_rows = batch * num_kv_blocks
    nnz_upper = sorted_rows.shape[-1]
    pos_in_nnz = torch.arange(nnz_upper, device=device, dtype=torch.int32).unsqueeze(0)
    row_start = row_ptr_1h.gather(1, sorted_rows)
    col_in_row = (pos_in_nnz - row_start).clamp(0, max(q_len - 1, 0))
    target_row = torch.where(keep, sorted_rows, torch.full_like(sorted_rows, total_rows))
    dest = (target_row * q_len + col_in_row.to(torch.int64)).reshape(-1)
    dense = torch.full(((total_rows + 1) * q_len,), -1, dtype=torch.int32, device=device)
    local_q = torch.where(keep, q_indices_1h % q_len, torch.full_like(q_indices_1h, -1))
    dense.scatter_(0, dest, local_q.reshape(-1))
    grad_indices = (
        dense.view(total_rows + 1, q_len)[:total_rows, :]
        .view(batch, 1, num_kv_blocks, q_len)
        .expand(batch, num_kv_heads, num_kv_blocks, q_len)
        .contiguous()
    )
    grad_count = counts_1h.view(batch, 1, num_kv_blocks).expand(batch, num_kv_heads, num_kv_blocks).contiguous()
    return grad_indices, grad_count


class _BlockSparseAttention(torch.autograd.Function):
    """Split-KV forward with GenericBlockSparseAttentionGrad backward."""

    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        block_indices: torch.Tensor,
        softmax_scale: float,
        block_size: int,
        topk_blocks: int,
        enable_fast_opt: bool = True,
    ) -> torch.Tensor:
        split_ops = _get_split_kv_ops()
        batch, _, query_length, _ = query.shape
        key_heads, key_length = key.shape[1], key.shape[2]
        if key_length % block_size != 0:
            raise RuntimeError(
                f"block_sparse_attention requires key length divisible by {block_size}, got {key_length}."
            )

        query = query.contiguous()
        key = key.contiguous()
        value = value.contiguous()
        fast_opt = enable_fast_opt

        if fast_opt:
            cached_meta = getattr(block_indices, "_cached_csr_meta", None)
            if cached_meta is not None:
                (
                    row_ptr,
                    query_indices,
                    slot_indices,
                    sorted_rows,
                    row_ptr_1h,
                    q_indices_1h,
                    counts_1h,
                    keep,
                ) = cached_meta
            else:
                cached_meta = _fast_csr_and_bnkq_meta(block_indices, key_heads, block_size, key_length)
                block_indices._cached_csr_meta = cached_meta
                (
                    row_ptr,
                    query_indices,
                    slot_indices,
                    sorted_rows,
                    row_ptr_1h,
                    q_indices_1h,
                    counts_1h,
                    keep,
                ) = cached_meta

            cached_fwd_out = getattr(block_indices, "_cached_fwd_out", None)
            if cached_fwd_out is not None:
                output, softmax_lse = cached_fwd_out
                block_indices._cached_fwd_out = None
                block_indices._cached_csr_meta = None
            else:
                query_lengths = torch.full((batch,), query_length, dtype=torch.int32, device=query.device)
                key_lengths = torch.full((batch,), key_length, dtype=torch.int32, device=query.device)
                split_kernel = getattr(split_ops, "npu_minimax_sparse_attention_split_kv", None)
                if split_kernel is None:
                    split_kernel = getattr(split_ops, "minimax_sparse_attention_split_kv")
                output, softmax_lse = split_kernel(
                    query,
                    key,
                    value,
                    row_ptr,
                    query_indices,
                    slot_indices,
                    query_lengths,
                    key_lengths,
                    key_heads,
                    float(softmax_scale),
                    block_size,
                    topk_blocks,
                    inner_precise=4,
                    softmax_lse_flag=True,
                    input_layout="BNSD",
                )
                if getattr(block_indices, "_allow_direct_fwd_cache", False):
                    block_indices._cached_fwd_out = (
                        output.detach(),
                        softmax_lse.detach(),
                    )
            ctx.save_for_backward(
                query,
                key,
                value,
                output,
                softmax_lse,
                sorted_rows,
                row_ptr_1h,
                q_indices_1h,
                counts_1h,
                keep,
            )
        else:
            query_lengths = torch.full((batch,), query_length, dtype=torch.int32, device=query.device)
            key_lengths = torch.full((batch,), key_length, dtype=torch.int32, device=query.device)
            select_indices = block_indices.to(torch.int32).unsqueeze(0).expand(key_heads, -1, -1, -1).contiguous()
            row_ptr, query_indices, slot_indices = split_ops.build_k2q_csr(
                select_indices,
                query_lengths,
                key_lengths,
                block_size,
                input_layout="BNSD",
            )
            split_kernel = getattr(split_ops, "npu_minimax_sparse_attention_split_kv", None)
            if split_kernel is None:
                split_kernel = getattr(split_ops, "minimax_sparse_attention_split_kv")
            output, softmax_lse = split_kernel(
                query,
                key,
                value,
                row_ptr,
                query_indices,
                slot_indices,
                query_lengths,
                key_lengths,
                key_heads,
                float(softmax_scale),
                block_size,
                topk_blocks,
                inner_precise=4,
                softmax_lse_flag=True,
                input_layout="BNSD",
            )
            ctx.save_for_backward(
                query,
                key,
                value,
                output,
                softmax_lse,
                block_indices.to(torch.int32).contiguous(),
            )

        ctx.fast_opt = fast_opt
        ctx.block_size = block_size
        ctx.softmax_scale = float(softmax_scale)
        ctx.key_heads = key_heads
        ctx.num_kv_blocks = key_length // block_size
        ctx.batch = batch
        ctx.query_length = query_length
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad_module = _load_block_sparse_attention_grad_module()
        mask_mode = grad_module.MaskMode.CAUSAL
        residual_mode = grad_module.ResidualBlockMode.MARKED_BY_SPARSE_BLK_IDX

        if ctx.fast_opt:
            (
                query,
                key,
                value,
                output,
                softmax_lse,
                sorted_rows,
                row_ptr_1h,
                q_indices_1h,
                counts_1h,
                keep,
            ) = ctx.saved_tensors
            grad_indices, grad_count = _bnkq_from_csr_meta(
                sorted_rows,
                row_ptr_1h,
                q_indices_1h,
                counts_1h,
                keep,
                ctx.batch,
                ctx.key_heads,
                ctx.num_kv_blocks,
                ctx.query_length,
            )
        else:
            (
                query,
                key,
                value,
                output,
                softmax_lse,
                block_indices,
            ) = ctx.saved_tensors
            grad_indices, grad_count = _build_backward_bnkq(
                block_indices,
                ctx.key_heads,
                ctx.num_kv_blocks,
            )

        metadata = grad_module.generic_block_sparse_attention_grad_metadata(
            grad_indices,
            grad_count,
            query.shape[1],
            ctx.key_heads,
            query.shape[-1],
            [1, ctx.block_size],
            max_seqlen_q=query.shape[2],
            max_seqlen_kv=key.shape[2],
            layout_q="BNSD",
            layout_kv="BNSD",
            layout_sparse_pattern=1,
            mask_mode=mask_mode,
            softmax_precision=0,
            residual_block_mode=residual_mode,
            is_consistent_topk=False,
        )
        dq, dk, dv = grad_module.generic_block_sparse_attention_grad(
            query,
            key,
            value,
            grad_output.contiguous(),
            output,
            softmax_lse,
            grad_indices,
            grad_count,
            [1, ctx.block_size],
            metadata=metadata,
            attn_mask=None,
            layout_q="BNSD",
            layout_kv="BNSD",
            layout_sparse_pattern=1,
            softmax_scale=ctx.softmax_scale,
            mask_mode=mask_mode,
            softmax_precision=0,
            win_left=-1,
            win_right=-1,
            residual_block_mode=residual_mode,
            is_consistent_topk=False,
        )
        return dq, dk, dv, None, None, None, None, None


@lru_cache(maxsize=1)
def _load_tnd_bindings() -> tuple[ModuleType, Callable]:
    package = _load_cann_ops_transformer()
    for name in ("generic_block_sparse_attention_metadata", "generic_block_sparse_attention"):
        if not callable(getattr(package, name, None)):
            raise ModuleNotFoundError(f"cann_ops_transformer.{name} is unavailable")
    return package, _load_block_sparse_attention_grad_module().generic_block_sparse_attention_grad


@register_op("block_sparse_attention_tnd", "ascendc", devices=("npu",))
def block_sparse_attention_tnd_ascendc(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
    scale: float,
    block_size: int,
    tnd: _TndArguments,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run AscendC forward or backward through the same backend selection.

    Metadata is deliberately rebuilt for every distinct sparse pattern.  The
    Indexer changes ``indices``/``counts`` every training iteration, and the
    vendor contract requires metadata to match those tensors.  The optional
    max-length hints avoid a synchronization when the caller already knows
    the packed-sequence bounds.
    """
    counts, cu_q, cu_kv, max_seqlen_q, max_seqlen_kv, backward = tnd
    package, grad = _load_tnd_bindings()
    query, key, value = (tensor.contiguous() for tensor in (query, key, value))
    indices, counts, cu_q, cu_kv = (tensor.contiguous() for tensor in (indices, counts, cu_q, cu_kv))
    if backward is not None:
        return _block_sparse_attention_tnd_backward(
            grad, query, key, value, *backward, indices, counts, cu_q, cu_kv, scale, block_size
        )
    common = dict(
        cu_seqlens_q=cu_q,
        cu_seqlens_kv=cu_kv,
        layout_q="TND",
        layout_kv="TND",
        layout_sparse_pattern=4,
        mask_mode=1,
        quant_mode=0,
        softmax_precision=0,
        residual_block_mode=1,
        is_consistent_topk=False,
    )
    metadata = package.generic_block_sparse_attention_metadata(
        indices,
        counts,
        query.shape[1],
        key.shape[1],
        query.shape[-1],
        [1, block_size],
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=max_seqlen_kv,
        **common,
    )
    return package.generic_block_sparse_attention(
        query,
        key,
        value,
        indices,
        counts,
        [1, block_size],
        metadata=metadata,
        softmax_scale=scale,
        return_softmax_lse=True,
        **common,
    )


def _block_sparse_attention_tnd_backward(
    grad: Callable,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    grad_output: torch.Tensor,
    output: torch.Tensor,
    lse: torch.Tensor,
    indices: torch.Tensor,
    counts: torch.Tensor,
    cu_q: torch.Tensor,
    cu_kv: torch.Tensor,
    scale: float,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run installed AscendC GBSA gradient without metadata."""
    return grad(
        query,
        key,
        value,
        grad_output.contiguous(),
        output,
        lse,
        indices,
        counts,
        [1, block_size],
        metadata=None,
        attn_mask=None,
        layout_sparse_pattern=0,
        softmax_precision=0,
        residual_block_mode=1,
        is_consistent_topk=False,
        cu_seqlens_q=cu_q,
        cu_seqlens_kv=cu_kv,
        layout_q="TND",
        layout_kv="TND",
        softmax_scale=scale,
        mask_mode=1,
    )


@register_op("block_sparse_attention", "ascendc", devices=("npu",))
def block_sparse_attention_ascendc(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_indices: torch.Tensor,
    softmax_scale: float,
    block_size: int,
    topk_blocks: int,
    enable_fast_opt: bool = True,
) -> torch.Tensor:
    """Run split-KV forward and project its autograd through GBSAG."""
    _get_cann_ops_transformer()
    output = _BlockSparseAttention.apply(
        query,
        key,
        value,
        block_indices,
        softmax_scale,
        block_size,
        topk_blocks,
        enable_fast_opt,
    )
    # The kernel is called with input_layout="BNSD" and returns BNSD; the op contract is BSND.
    return output.transpose(1, 2).contiguous()


__all__ = [
    "_BlockSparseAttention",
    "_bnkq_from_csr_meta",
    "_build_backward_bnkq",
    "_fast_csr_and_bnkq_meta",
    "block_sparse_attention_ascendc",
]
