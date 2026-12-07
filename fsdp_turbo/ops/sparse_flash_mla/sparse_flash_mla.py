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

"""Backend-dispatched sparse Flash MLA forward and explicit backward."""

from typing import NamedTuple

import torch

from fsdp_turbo.ops.registry import dispatch_op

from . import sparse_flash_mla_ascendc, sparse_flash_mla_eager  # noqa: F401


def indexed_sparse_attention(
    query: torch.Tensor,
    key_value: torch.Tensor,
    attention_sink: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    attention_mask: torch.Tensor | None = None,
    *,
    compressed_key_value: torch.Tensor | None = None,
    compressed_topk_indices: torch.Tensor | None = None,
    compress_ratio: int = 1,
    window_size: int | None = None,
    layout: str = "BSND",
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_ori_kv: torch.Tensor | None = None,
    cu_seqlens_cmp_kv: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return differentiable indexed attention using ops.sparse_flash_mla.

    BSND uses Q [B,S,H,D], KV [B,K,D], indices [B,S,topk] padded with -1
    and sinks [H]. Compressed indices address compressed KV independently.
    A window_size declares a causal raw-KV window for CANN; None preserves
    arbitrary raw indices using PyTorch, including noncausal draft attention.
    TND uses Q [T,H,D], KV [Tkv,D] and cumulative document lengths; independent
    KV lengths support CP prefixes. The eager backend supports full-document TND without KV prefixes.
    PyTorch applies attention_mask when its width covers the complete KV
    (including compressed KV). CANN sliding-window attention supports only
    absent or all-valid masks; masked tokens raise NotImplementedError.
    TND cumulative lengths are converted to INT32 on the query device.
    """
    if query.numel() == 0:
        raise ValueError("indexed_sparse_attention: empty query is not supported")
    return dispatch_op(
        "sparse_flash_mla",
        query,
        key_value,
        attention_sink,
        topk_indices,
        softmax_scale,
        attention_mask=attention_mask,
        compressed_key_value=compressed_key_value,
        compressed_topk_indices=compressed_topk_indices,
        compress_ratio=compress_ratio,
        window_size=window_size,
        layout=layout,
        cu_seqlens=cu_seqlens,
        cu_seqlens_ori_kv=cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv=cu_seqlens_cmp_kv,
        operation="attention",
    )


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
    Both compressed inputs are required for explicit forward and backward;
    use indexed_sparse_attention for optional compressed KV or HCA indices.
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
