# Copyright 2026 the MiniMax AI Team and HuggingFace Team. All rights reserved.
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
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
"""Dense, FlashAttention, and block-sparse attention paths."""

from collections.abc import Callable

import torch
from torch import nn
from transformers.cache_utils import Cache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs

from fsdp_turbo.ops.block_sparse_attention import block_sparse_attention

from .configuration_minimax_m3_1_flash import MiniMaxM31FlashTextConfig
from .constants import (
    MINIMAX_M3_FLASH_ATTENTION as _MINIMAX_M3_FLASH_ATTENTION,
)
from .constants import MINIMAX_M3_MSA as _MINIMAX_M3_MSA
from .indexer import MiniMaxM31FlashIndexer
from .layers import MiniMaxM31FlashRMSNorm, apply_rotary_pos_emb


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


def full_attention_fa_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    flash_attention = ALL_ATTENTION_FUNCTIONS.get_interface(_MINIMAX_M3_FLASH_ATTENTION, None)
    if flash_attention is None:
        raise RuntimeError("flash_attention_2 is not registered in ALL_ATTENTION_FUNCTIONS.")
    return flash_attention(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout=dropout,
        scaling=scaling,
        input_layout="BNSD",
        **kwargs,
    )


def minimax_m3_msa_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    r"""MiniMax M3 sparse attention backed by cann_ops_transformer MSA kernel.

    Consumes the per-query selected key-block indices produced by
    `MiniMaxM31FlashIndexer` and routes them to the CANN
    `minimax_sparse_attention_split_kv` kernel via `build_k2q_csr`.

    Expected kwargs (injected by `MiniMaxM31FlashAttention.forward`):
        block_indices: [B, S_q, topk_blocks] int tensor with `-1` right-padding
                       for invalid slots (the indexer contract).
        indexer: the `MiniMaxM31FlashIndexer` module (used to read block_size / topk).
        position_ids: optional [B, S_q] absolute query positions.
    """
    block_indices = kwargs.pop("block_indices", None)
    indexer = kwargs.pop("indexer", None)
    if block_indices is None or indexer is None:
        raise RuntimeError(
            "minimax_m3_msa requires `block_indices` and `indexer` from MiniMaxM31FlashIndexer; "
            "ensure the layer is a sparse-attention layer."
        )
    _batch, num_q_heads, _q_len, head_dim = query.shape
    num_kv_heads = key.shape[1]
    block_size = indexer.block_size
    top_k = indexer.topk_blocks

    # Kernel constraints: head_dim must be 128 and GQA group_size in [1, 16].
    if head_dim != 128:
        raise RuntimeError(f"minimax_m3_msa requires head_dim=128, got {head_dim}.")
    group_size = num_q_heads // num_kv_heads
    if not (1 <= group_size <= 16):
        raise RuntimeError(
            f"minimax_m3_msa requires num_q_heads/num_kv_heads in [1, 16], got {group_size} "
            f"({num_q_heads}/{num_kv_heads})."
        )

    # The kernel requires contiguous BNSD memory; q/k/v are non-contiguous after transpose.
    query = query.contiguous()
    key = key.contiguous()
    value = value.contiguous()

    attn_output = block_sparse_attention(
        query,
        key,
        value,
        block_indices,
        scaling,
        block_size,
        top_k,
        enable_fast_opt=indexer.enable_msa_fast_opt,
    )
    return attn_output, None


class MiniMaxM31FlashAttention(nn.Module):
    """
    M3 attention: per-head Gemma QK-norm + partial RoPE, optionally sparse indexer selection which require position IDs.
    """

    def __init__(self, config: MiniMaxM31FlashTextConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = MiniMaxM31FlashRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = MiniMaxM31FlashRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.indexer = (
            MiniMaxM31FlashIndexer(config, layer_idx) if config.layer_types[layer_idx] == "minimax_m3_sparse" else None
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        attn_implementation = getattr(self.config, "_attn_implementation", None)
        # MSA only applies to sparse layers (those with an indexer). Dense layers
        # fall back to flash_attention_2 when MSA is configured for the text model.
        if attn_implementation == _MINIMAX_M3_MSA and self.indexer is None:
            effective_impl = _MINIMAX_M3_FLASH_ATTENTION
        else:
            effective_impl = attn_implementation
        if effective_impl == _MINIMAX_M3_FLASH_ATTENTION:
            attention_interface: Callable = full_attention_fa_forward
        elif effective_impl == _MINIMAX_M3_MSA:
            attention_interface: Callable = minimax_m3_msa_attention_forward
        else:
            attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(effective_impl, eager_attention_forward)
        block_indices = None
        if self.indexer is not None:
            if not (effective_impl == _MINIMAX_M3_FLASH_ATTENTION and self.config.enable_skip_fa_indexer):
                position_ids = kwargs.get("position_ids")
                if position_ids is None:
                    position_ids = torch.arange(
                        key_states.shape[2] - query_states.shape[2],
                        key_states.shape[2],
                        device=query_states.device,
                    )
                position_ids = (position_ids if position_ids.ndim > 1 else position_ids.unsqueeze(0)).expand(
                    query_states.shape[0], -1
                )
                block_indices = self.indexer(hidden_states, position_embeddings, past_key_values, position_ids)
                # MSA consumes block_indices directly. The NPU FA wrapper accepts only
                # 2D masks and replaces any 4D mask with its causal mask, so expanding
                # block_indices into a 4D mask is skipped unless explicitly requested.
                if effective_impl in ("eager", "sdpa") or (
                    effective_impl == _MINIMAX_M3_FLASH_ATTENTION and self.config.enable_fa_build_block_mask
                ):
                    attention_mask = self.indexer.build_block_mask(
                        block_indices,
                        attention_mask,
                        key_states.shape[2],
                        query_states.dtype,
                        query_states.device,
                        position_ids,
                    )

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            block_indices=block_indices,
            indexer=self.indexer,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output), attn_weights


__all__ = [
    "MiniMaxM31FlashAttention",
    "eager_attention_forward",
    "full_attention_fa_forward",
    "minimax_m3_msa_attention_forward",
    "repeat_kv",
]
