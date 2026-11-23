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
"""PyTorch fallback for indexed sparse attention."""

import torch

from fsdp_turbo.ops.registry import register_op


@register_op("indexed_sparse_attention", "cpu")
def indexed_sparse_attention_torch(
    query: torch.Tensor,
    key_value: torch.Tensor,
    attention_sink: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    attention_mask: torch.Tensor | None = None,
    use_sparse_flash_attn: bool = False,
    compressed_key_value: torch.Tensor | None = None,
    compressed_topk_indices: torch.Tensor | None = None,
    compress_ratio: int = 1,
    window_size: int = 128,
    layout: str = "BSND",
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_ori_kv: torch.Tensor | None = None,
    cu_seqlens_cmp_kv: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute indexed attention with a sink and accumulate KV gradients by row.

    Index the original ``[batch, kv_length, head_dim]`` storage directly so
    backward never materializes a ``[batch, query_length, kv_length, head_dim]``
    gradient. Repeated selected positions accumulate into the same KV row.
    """
    del use_sparse_flash_attn, window_size, cu_seqlens
    del cu_seqlens_ori_kv, cu_seqlens_cmp_kv
    if layout.upper() != "BSND":
        raise NotImplementedError("The PyTorch indexed-attention fallback only supports BSND.")
    if compressed_key_value is not None:
        if compressed_topk_indices is None:
            compressed_length = compressed_key_value.size(1)
            compressed_topk_indices = torch.arange(compressed_length, device=query.device)
            compressed_topk_indices = compressed_topk_indices.view(1, 1, -1).expand(query.size(0), query.size(1), -1)
            causal_threshold = (torch.arange(query.size(1), device=query.device) + 1) // compress_ratio
            compressed_topk_indices = compressed_topk_indices.masked_fill(
                compressed_topk_indices >= causal_threshold.view(1, -1, 1),
                -1,
            )
        compressed_topk_indices = torch.where(
            compressed_topk_indices >= 0,
            compressed_topk_indices + key_value.size(1),
            compressed_topk_indices,
        )
        topk_indices = torch.cat((topk_indices, compressed_topk_indices), dim=-1)
        key_value = torch.cat((key_value, compressed_key_value), dim=1)
    batch_size, sequence_length = query.shape[:2]
    topk_size = topk_indices.shape[-1]
    topk_indices = topk_indices.to(query.device)
    safe_indices = topk_indices.clamp_min(0).long()
    batch_indices = torch.arange(batch_size, device=key_value.device).view(batch_size, 1, 1)
    selected_key_value = key_value[batch_indices, safe_indices]
    attention_scores = torch.einsum("bshd,bskd->bshk", query, selected_key_value).float() * softmax_scale
    attention_scores = attention_scores.masked_fill(topk_indices.unsqueeze(2) < 0, -torch.inf)
    if attention_mask is not None and key_value.size(1) == attention_mask.size(1):
        selected_key_mask = torch.gather(attention_mask.bool(), 1, safe_indices.flatten(1)).view(
            batch_size, sequence_length, topk_size
        )
        attention_scores = attention_scores.masked_fill(~selected_key_mask.unsqueeze(2), -torch.inf)

    # NPU cat may read an expanded zero-stride view as an invalid GM address for
    # long sequences. Materialize both inputs before concatenation so the eager
    # fallback presents dense, contiguous storage to the device kernel.
    sink_scores = attention_sink.float().view(1, 1, -1, 1).expand(batch_size, sequence_length, -1, -1).contiguous()
    attention_probabilities = torch.softmax(torch.cat((attention_scores.contiguous(), sink_scores), dim=-1), dim=-1)[
        ..., :-1
    ]
    attention_output = torch.einsum(
        "bshk,bskd->bshd",
        attention_probabilities.to(selected_key_value.dtype),
        selected_key_value,
    )
    return attention_output.to(query.dtype)


__all__ = ["indexed_sparse_attention_torch"]
