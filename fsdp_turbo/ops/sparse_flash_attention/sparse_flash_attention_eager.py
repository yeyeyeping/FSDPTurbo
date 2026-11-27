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

"""Portable reference for sparse flash attention over selected keys."""

import torch

from fsdp_turbo.ops.registry import register_op


def sparse_attention_selected_mask(indices: torch.Tensor, key_length: int) -> torch.Tensor:
    """Decode -1-padded key indices into a shared boolean mask."""
    # Use an extra column so padding cannot overwrite a valid key.
    selected = torch.zeros((*indices.shape[:-1], key_length + 1), device=indices.device, dtype=torch.bool)
    selected.scatter_(-1, indices.long().masked_fill(indices < 0, key_length), True)
    return selected[..., :key_length]


@register_op("sparse_flash_attention", "eager")
def sparse_flash_attention_eager(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    rope_head_dim: int = 0,
    query_rope: torch.Tensor | None = None,
    key_rope: torch.Tensor | None = None,
    sparse_mode: int = 3,
    *,
    cu_seqlens: torch.Tensor | None = None,
    return_softmax_stats: bool = False,
    query_offset: int | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather-based reference for ``npu_sparse_flash_attention`` (MLA-absorb DSA).

    query is the absorbed query [B, S, N, D]; key and value are the shared latent
    [B, KV, 1, D]; topk_indices is [B, S, topk] with -1 marking unused slots.
    The indices already encode causality and padding, so ``sparse_mode`` needs
    no separate handling here. Packed inputs use document-local indices.
    """
    if query_offset is not None:
        if cu_seqlens is not None:
            raise ValueError("query_offset is not supported for TND inputs.")
        if query_offset + query.shape[1] != key.shape[1]:
            raise ValueError(
                "sparse_flash_attention expects the query block to be the suffix of the key prefix "
                f"(query_offset={query_offset}, query_length={query.shape[1]}, "
                f"key_length={key.shape[1]})."
            )
    if cu_seqlens is not None:
        boundaries = cu_seqlens.tolist()
        inputs = (query, key, value, topk_indices)
        parts = [
            sparse_flash_attention_eager(
                *(tensor[start:end].unsqueeze(0) for tensor in inputs),
                softmax_scale,
                rope_head_dim,
                None if query_rope is None else query_rope[start:end].unsqueeze(0),
                None if key_rope is None else key_rope[start:end].unsqueeze(0),
                sparse_mode,
                return_softmax_stats=return_softmax_stats,
            )
            for start, end in zip(boundaries[:-1], boundaries[1:])
        ]
        if return_softmax_stats:
            return tuple(torch.cat(tensors, dim=1).squeeze(0) for tensors in zip(*parts))
        return torch.cat(parts, dim=1).squeeze(0)

    if return_softmax_stats:
        # The dense reference avoids materializing an [B,S,topk,D] gather
        # for each latent and retains FP32 weights for the KL reference.
        selected = sparse_attention_selected_mask(topk_indices, key.shape[1])
        scores = torch.einsum("bshd,bnd->bshn", query.float(), key.squeeze(2).float())
        if rope_head_dim:
            if query_rope is None or key_rope is None:
                raise ValueError(f"rope_head_dim={rope_head_dim} but no rope tensors were given.")
            scores = scores + torch.einsum("bshr,bnr->bshn", query_rope.float(), key_rope.squeeze(2).float())
        scores = (scores * softmax_scale).masked_fill(~selected.unsqueeze(2), -torch.inf)
        maximum = scores.amax(-1)
        denominator = (scores - maximum.unsqueeze(-1)).exp().sum(-1)
        output = torch.einsum("bshn,bnd->bshd", scores.softmax(-1), value.squeeze(2).float())
        return output.to(query.dtype), maximum.detach(), denominator.detach()

    batch_size, sequence_length, _, head_dim = query.shape
    kv_length = key.shape[1]
    topk_size = topk_indices.shape[-1]

    safe_indices = topk_indices.clamp(0, kv_length - 1).long()
    selected_key = torch.gather(
        key.squeeze(2).unsqueeze(1).expand(-1, sequence_length, -1, -1),
        2,
        safe_indices.unsqueeze(-1).expand(batch_size, sequence_length, topk_size, head_dim),
    )
    selected_value = torch.gather(
        value.squeeze(2).unsqueeze(1).expand(-1, sequence_length, -1, -1),
        2,
        safe_indices.unsqueeze(-1).expand(batch_size, sequence_length, topk_size, head_dim),
    )

    attention_scores = torch.einsum("bsnd,bstd->bsnt", query.float(), selected_key.float()) * softmax_scale
    if rope_head_dim != 0:
        if query_rope is None or key_rope is None:
            raise ValueError(f"rope_head_dim={rope_head_dim} but no rope tensors were given.")
        selected_key_rope = torch.gather(
            key_rope.squeeze(2).unsqueeze(1).expand(-1, sequence_length, -1, -1),
            2,
            safe_indices.unsqueeze(-1).expand(batch_size, sequence_length, topk_size, rope_head_dim),
        )
        attention_scores += (
            torch.einsum("bsnr,bstr->bsnt", query_rope.float(), selected_key_rope.float()) * softmax_scale
        )
    attention_scores = attention_scores.masked_fill(topk_indices.unsqueeze(2) < 0, -torch.inf)

    attention_probabilities = torch.softmax(attention_scores, dim=-1)
    attention_output = torch.einsum(
        "bsnt,bstd->bsnd",
        attention_probabilities.to(selected_value.dtype),
        selected_value,
    )
    return attention_output.to(query.dtype)
