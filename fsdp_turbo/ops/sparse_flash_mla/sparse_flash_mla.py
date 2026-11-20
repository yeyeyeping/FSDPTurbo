# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Backend-dispatched sparse Flash MLA forward and explicit backward."""

from typing import NamedTuple

import torch

from fsdp_turbo.ops.registry import dispatch_op

from . import sparse_flash_mla_ascendc, sparse_flash_mla_eager  # noqa: F401


class SparseFlashMlaGradients(NamedTuple):
    """Attention gradients and detached selected compressed-attention teacher.

    Teacher is [B,S,topk], retaining compressed attention mass and averaged
    over attention heads. Its width follows the caller's compressed indices,
    never backend-specific index padding.
    """

    query: torch.Tensor
    key_value: torch.Tensor
    compressed_key_value: torch.Tensor
    attention_sink: torch.Tensor
    teacher: torch.Tensor


def sparse_flash_mla(
    query: torch.Tensor,
    key_value: torch.Tensor,
    attention_sink: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    *,
    compressed_key_value: torch.Tensor,
    compressed_topk_indices: torch.Tensor,
    compress_ratio: int = 4,
    window_size: int = 128,
    layout: str = "BSND",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return full-sequence sparse attention output and backend-owned softmax LSE.

    Query uses [B,S,H,D], both shared KV inputs use [B,K,D], and selected
    positions use [B,S,topk] with -1 padding. Pass LSE unchanged to backward;
    its storage layout is backend-specific. Currently only BSND is supported.
    Raw topk_indices must encode the causal window_size sliding window.
    Both public calls share the sparse_flash_mla registry backend selection.
    """
    if layout != "BSND":
        raise ValueError("Sparse Flash MLA currently supports layout='BSND' only")
    return dispatch_op(
        "sparse_flash_mla",
        query,
        key_value,
        attention_sink,
        topk_indices,
        softmax_scale,
        compressed_key_value=compressed_key_value,
        compressed_topk_indices=compressed_topk_indices,
        compress_ratio=compress_ratio,
        window_size=window_size,
        layout=layout,
        operation="forward",
    )


def sparse_flash_mla_backward(
    query: torch.Tensor,
    key_value: torch.Tensor,
    attention_sink: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    *,
    compressed_key_value: torch.Tensor,
    compressed_topk_indices: torch.Tensor,
    grad_output: torch.Tensor,
    output: torch.Tensor,
    softmax_lse: torch.Tensor,
    compress_ratio: int = 4,
    window_size: int = 128,
    layout: str = "BSND",
) -> SparseFlashMlaGradients:
    """Return explicit attention derivatives and its selected attention teacher.

    Inputs and output/LSE must belong to the same forward. Teacher retains
    compressed probability mass; this operation applies no LI loss scaling.
    """
    if layout != "BSND":
        raise ValueError("Sparse Flash MLA currently supports layout='BSND' only")
    return SparseFlashMlaGradients(
        *dispatch_op(
            "sparse_flash_mla",
            query,
            key_value,
            attention_sink,
            topk_indices,
            softmax_scale,
            compressed_key_value=compressed_key_value,
            compressed_topk_indices=compressed_topk_indices,
            grad_output=grad_output,
            output=output,
            softmax_lse=softmax_lse,
            compress_ratio=compress_ratio,
            window_size=window_size,
            layout=layout,
            operation="backward",
        )
    )
