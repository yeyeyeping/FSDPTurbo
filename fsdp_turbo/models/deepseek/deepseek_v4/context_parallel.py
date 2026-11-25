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
"""DeepSeek-V4 attention semantics for context-parallel execution."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F


def build_raw_attention_mask(
    full_attention_mask: torch.Tensor | None,
    global_position_ids: torch.Tensor,
    query_indices: torch.Tensor,
    batch_size: int,
    dtype: torch.dtype,
    sliding_window: int | None,
) -> torch.Tensor:
    """Build the causal mask in global token coordinates, preserving packed documents."""
    global_length = global_position_ids.shape[-1]
    query_length = query_indices.numel()
    key_indices = torch.arange(global_length, device=global_position_ids.device)
    distance = query_indices.view(1, -1, 1) - key_indices.view(1, 1, -1)
    allowed = distance >= 0
    if sliding_window is not None:
        allowed = allowed & (distance < sliding_window)

    if full_attention_mask is None:
        key_positions = global_position_ids.expand(batch_size, -1)
        first_dummy_value = key_positions[:, :1] - 1
        position_diff = torch.diff(key_positions, prepend=first_dummy_value, dim=-1)
        document_ids = (position_diff != 1).cumsum(-1)
        query_document_ids = document_ids.index_select(-1, query_indices)
        allowed = allowed & (query_document_ids.unsqueeze(-1) == document_ids.unsqueeze(-2)).unsqueeze(1)
    else:
        allowed = allowed & full_attention_mask.to(torch.bool).view(batch_size, 1, 1, global_length)

    raw_mask = torch.zeros(
        (batch_size, 1, query_length, global_length),
        dtype=dtype,
        device=global_position_ids.device,
    )
    return raw_mask.masked_fill(~allowed, torch.finfo(dtype).min)


def deepseek_v4_cp_attention_forward(
    module: torch.nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: object,
    query_indices: torch.Tensor,
    cp_state: dict[str, object],
    group: object,
    gather_tensor: Callable[[torch.Tensor, object, int], torch.Tensor],
    kwargs: dict[str, object],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute DeepSeek-V4 attention using CP-prepared global compressor inputs."""
    from .modeling import apply_rotary_pos_emb

    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
        eager_attention_forward,
    )

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, module.head_dim)
    cos, sin = position_embeddings[module.rope_layer_type]

    q_residual = module.q_a_norm(module.q_a_proj(hidden_states))
    query = module.q_b_proj(q_residual).view(*hidden_shape).transpose(1, 2)
    query = module.q_b_norm(query)
    query = apply_rotary_pos_emb(query, cos, sin)

    key_value = module.kv_norm(module.kv_proj(hidden_states)).view(*hidden_shape).transpose(1, 2)
    key_value = apply_rotary_pos_emb(key_value, cos, sin)

    global_position_ids = cp_state["position_ids"]
    compressed_kv = None
    block_bias = None
    indexer_details = None
    needs_indexer_loss = (
        module.training
        and torch.is_grad_enabled()
        and module.layer_type == "compressed_sparse_attention"
        and bool(getattr(module.config, "indexer_loss_coeff", 0.0))
    )
    if module.compressor is not None:
        global_hidden_states = gather_tensor(hidden_states, group, 1)
        global_q_residual = gather_tensor(q_residual, group, 1)
        if needs_indexer_loss:
            compressed_kv, block_bias, indexer_details = module.compressor(
                global_hidden_states,
                global_q_residual,
                global_position_ids,
                None,
                module.layer_idx,
                return_scores=True,
            )
        else:
            compressed_kv, block_bias = module.compressor(
                global_hidden_states,
                global_q_residual,
                global_position_ids,
                None,
                module.layer_idx,
            )
    kwargs["_fsdp_turbo_prepared_compressed_kv"] = compressed_kv

    attention_mask = build_raw_attention_mask(
        cp_state["attention_mask"],
        global_position_ids,
        query_indices,
        hidden_states.shape[0],
        query.dtype,
        module.sliding_window,
    )
    if compressed_kv is not None:
        if block_bias is None:
            attention_mask = F.pad(attention_mask, (0, compressed_kv.shape[2]), value=0.0)
        else:
            if query_indices.numel() != global_position_ids.shape[-1]:
                rank_start = int(query_indices[0])
                block_bias = block_bias.narrow(-2, rank_start, query_indices.numel())
            attention_mask = torch.cat([attention_mask, block_bias.to(attention_mask.dtype)], dim=-1)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        module.config._attn_implementation,
        eager_attention_forward,
    )
    attn_output, attn_weights = attention_interface(
        module,
        query,
        key_value,
        key_value,
        attention_mask,
        dropout=0.0 if not module.training else module.attention_dropout,
        scaling=module.scaling,
        sliding_window=module.sliding_window,
        s_aux=module.sinks,
        **kwargs,
    )

    if indexer_details is not None and indexer_details[1].shape[-1]:
        indices, scores = indexer_details
        attn_output = module.attach_indexer_objective(
            attn_output,
            query,
            compressed_kv,
            indices.index_select(1, query_indices),
            scores.index_select(1, query_indices),
            global_position_ids.index_select(-1, query_indices),
            raw_key=gather_tensor(key_value.detach(), group, 2),
            raw_attention_mask=attention_mask[..., : global_position_ids.shape[-1]],
        )

    attn_output = apply_rotary_pos_emb(attn_output.transpose(1, 2), cos, -sin).transpose(1, 2)
    grouped = attn_output.reshape(*input_shape, module.config.o_groups, -1)
    grouped = module.o_a_proj(grouped).flatten(2)
    return module.o_b_proj(grouped), attn_weights


def expose_deepseek_v4_context_parallel_capability(model: torch.nn.Module) -> None:
    """Expose the model-native CP capability on stock HF DeepSeek-V4 backbones."""
    from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4Attention, DeepseekV4Model

    for module in model.modules():
        if not isinstance(module, DeepseekV4Model):
            continue
        if callable(getattr(module, "context_parallel_attention_forward", None)) and isinstance(
            getattr(module, "context_parallel_attention_class", None), type
        ):
            continue
        module.context_parallel_attention_class = DeepseekV4Attention
        module.context_parallel_attention_forward = deepseek_v4_cp_attention_forward
