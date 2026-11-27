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

"""Compressed-key Lightning Indexer backed by CANN."""

from functools import lru_cache

import torch
from fsdp_turbo.ops.registry import register_op


def _cann_ops():
    try:
        from cann_ops_transformer import ops
    except ImportError as error:
        raise ModuleNotFoundError("CANN Lightning Indexer is unavailable") from error
    return ops


def _to_op_layout(compressed_kv, batch_size):
    """Materialize the compressed keys as a [B, T, 1, D] bf16 tensor the op accepts.

    Batch-1 prefix slices of a larger gathered buffer keep stride(0) of the
    full buffer: torch ignores strides of size-1 dimensions, so ``contiguous()``
    would be a no-op and the operator tiling rejects that layout. Flattening to
    2-D first forces a copy whenever the strides are non-standard, and stays a
    free view otherwise.
    """
    compressed_length, head_dim = compressed_kv.shape[1], compressed_kv.shape[2]
    flattened = compressed_kv.reshape(batch_size * compressed_length, head_dim)
    return flattened.view(batch_size, compressed_length, 1, head_dim).to(torch.bfloat16)


@lru_cache(maxsize=8)
def _cached_indexer_metadata(
    num_heads,
    head_dim,
    top_k,
    tail_length,
    batch_size,
    sequence_length,
    compressed_kv_length,
    device,
    *,
    mask_mode,
    compress_rate,
    layout,
):
    """Describe the (B, T, D) key pool and per-batch uncompressed tail lengths.

    ``tail_length`` is the leftover of the uncompressed KV span that the
    compressed pool does not cover (``uncompressed_kv_length % compress_rate``);
    the operator uses it to align each query row to the end of the KV span.
    """
    tail_lengths = torch.full((batch_size,), tail_length, dtype=torch.int32, device=device)
    return _cann_ops().lightning_indexer_metadata(
        num_heads,
        1,
        head_dim,
        top_k,
        batch_size=batch_size,
        max_seqlen_q=sequence_length,
        max_seqlen_k=compressed_kv_length,
        layout_q=layout,
        layout_k=layout,
        mask_mode=mask_mode,
        cmp_ratio=compress_rate,
        cmp_residual_k=tail_lengths,
    )


@register_op("lightning_indexer_v2", "ascendc", devices=("npu",))
def lightning_indexer_v2_ascendc(
    query: torch.Tensor,
    compressed_kv: torch.Tensor,
    weights: torch.Tensor,
    topk: int,
    *,
    compress_ratio: int,
    layout: str,
) -> torch.Tensor:
    """Select full-sequence causal compressed-KV indices with CANN."""
    mask_mode = 3
    backend = _cann_ops()
    batch_size, sequence_length = query.shape[0], query.shape[1]
    num_heads, head_dim = query.shape[2], query.shape[3]
    compressed_kv_length = compressed_kv.shape[1]

    effective_top_k = min(topk, compressed_kv_length)
    if not effective_top_k or not sequence_length:
        return torch.full((batch_size, sequence_length, topk), -1, dtype=torch.int32, device=query.device)
    tail_length = sequence_length % compress_ratio
    tail_lengths = torch.full((batch_size,), tail_length, dtype=torch.int32, device=query.device)

    query_input = query.contiguous().to(torch.bfloat16)
    key_input = _to_op_layout(compressed_kv, batch_size)

    metadata = _cached_indexer_metadata(
        num_heads,
        head_dim,
        effective_top_k,
        tail_length,
        batch_size,
        sequence_length,
        compressed_kv_length,
        query.device,
        mask_mode=mask_mode,
        compress_rate=compress_ratio,
        layout=layout,
    )

    sparse_indices, _ = backend.lightning_indexer(
        query_input,
        key_input,
        weights,
        effective_top_k,
        metadata=metadata,
        cmp_residual_k=tail_lengths,
        layout_q=layout,
        layout_k=layout,
        mask_mode=mask_mode,
        cmp_ratio=compress_ratio,
        return_value=1,
    )
    indices = sparse_indices.view(batch_size, sequence_length, effective_top_k)
    return torch.nn.functional.pad(indices, (0, topk - effective_top_k), value=-1)
