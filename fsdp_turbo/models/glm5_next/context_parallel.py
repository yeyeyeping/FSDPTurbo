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
"""Ulysses and KCP forwards for the GLM-5.3-Flash attention layers.

Ulysses: MLA/DSA gathers the packed indexer state, pools globally and returns only
the selected indices (``dense`` builds the sparse mask, ``sfa`` uses
``sparse_attention_from_topk``); KDA exchanges head-channel blocks so ``chunk_kda``
never crosses state. KCP: only the compressed KV latent crosses ranks (``dense``
falls back to Ulysses), while KDA keeps all heads local and passes the delta-rule
state and conv halo through :mod:`fsdp_turbo.ops.kcp`.
"""

import importlib

import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather

from fsdp_turbo.distributed.context_parallel.ulysses.utils import ulysses_all_to_all
from fsdp_turbo.distributed.context_parallel.ulysses.kda import (
    _local_attention_mask,
    _local_channels_to_sequence,
    _sequence_to_local_channels,
)
from fsdp_turbo.modules.kcp import build_kcp_context, kcp_causal_conv1d, kcp_chunk_kda


def _modeling_module(module):
    """Import the modeling module that owns this attention class."""
    return importlib.import_module(type(module).__module__)


def _gather_full_sequence(tensor, group):
    """All-gather rank-local sequence shards into the complete sequence (dim=1)."""
    world_size = dist.get_world_size(group)
    if world_size == 1:
        return tensor
    shards = [torch.empty_like(tensor) for _ in range(world_size)]
    dist.all_gather(shards, tensor.contiguous(), group=group)
    return torch.cat(shards, dim=1).contiguous()


def get_ulysses_dsa_forward(original_forward, group):
    """Build a Glm5NextTextAttention forward using sequence/head all-to-all."""

    def forward(
        module,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        prev_topk_indices: torch.Tensor | None = None,
        **kwargs,
    ):
        world_size = dist.get_world_size(group)
        if world_size == 1:
            return original_forward(
                module,
                hidden_states,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                prev_topk_indices=prev_topk_indices,
                **kwargs,
            )
        if past_key_values is not None:
            raise ValueError("Ulysses CP for GLM5 DSA attention does not support cache inputs.")
        if kwargs.get("output_attentions"):
            raise NotImplementedError("Ulysses CP for GLM5 DSA attention cannot return attention weights.")
        use_sfa = getattr(module, "dsa_implementation", "dense") == "sfa"
        if module.num_heads % world_size:
            raise ValueError(
                f"context-parallel size ({world_size}) must divide attention num_heads ({module.num_heads})."
            )
        if module.num_key_value_groups != 1:
            raise ValueError(
                "Ulysses CP for GLM5 DSA attention requires per-head expanded K/V (num_key_value_groups == 1)."
            )

        batch_size, local_seq_len = hidden_states.shape[:2]
        full_seq_len = local_seq_len * world_size

        # Local MLA projections, identical to the dense path.
        query_shape = (batch_size, local_seq_len, -1, module.qk_head_dim)
        q_resid = module.q_a_layernorm(module.q_a_proj(hidden_states))
        query_states = module.q_b_proj(q_resid).view(query_shape).transpose(1, 2)

        compressed_kv = module.kv_a_proj_with_mqa(hidden_states)
        kv_pass, k_rot = torch.split(compressed_kv, [module.kv_lora_rank, module.qk_rope_head_dim], dim=-1)
        k_pass = module.kv_a_layernorm(kv_pass).view(batch_size, 1, local_seq_len, module.kv_lora_rank)

        # --- global top-k selection
        # Only the ~22x smaller packed indexer state crosses ranks; pooling/top-k
        # run locally on the gathered copy.
        local_mask = _local_attention_mask(attention_mask, hidden_states, group)
        if local_mask is None:
            local_mask = torch.ones(batch_size, local_seq_len, dtype=torch.bool, device=hidden_states.device)

        if module.indexer is not None:
            rank = dist.get_rank(group)
            packed_local = module.indexer.pack_states(hidden_states.detach(), local_mask)
            full_packed = _gather_full_sequence(packed_local, group)
            # Slice the pools to this rank's causal prefix so the fused cann indexer
            # aligns rows to the span end; other shard lengths keep the full grid.
            kv_prefix_len = local_seq_len * (rank + 1)
            indexer_packed = (
                full_packed[:, :kv_prefix_len] if local_seq_len % module.indexer.index_kpool == 0 else full_packed
            )
            local_topk = module.indexer.forward_pooled_rows(
                packed_states=indexer_packed,
                rows_q_resid=q_resid,
                rows_hidden_states=hidden_states,
                rows_mask=local_mask,
                row_offset=rank * local_seq_len,
            )
            topk_indices = _gather_full_sequence(local_topk, group)
        else:
            if prev_topk_indices is None:
                raise ValueError("Shared DSA layers require top-k indices from a previous full indexer layer.")
            if prev_topk_indices.size(1) != full_seq_len:
                raise ValueError(
                    "prev_topk_indices are not global: the previous full DSA layer was not "
                    f"Ulysses-patched (got {tuple(prev_topk_indices.shape)}, expected "
                    f"q_length={full_seq_len})."
                )
            topk_indices = prev_topk_indices

        # --- attention over the complete sequence
        if use_sfa:
            # SFA consumes the global top-k directly (no dense [B, S, kv_len] mask).
            query_states = ulysses_all_to_all(query_states, group, scatter_dim=1, gather_dim=2)
            latent_shards = all_gather(k_pass.contiguous(), group=group)
            full_k_pass = torch.cat(latent_shards, dim=2)

            # Slice the absorbed W_UK/W_UV rows to this rank's head shard.
            local_num_heads = query_states.shape[1]
            head_offset = dist.get_rank(group) * local_num_heads
            attn_output = module.sparse_attention_from_topk(
                query_states=query_states,
                k_pass=full_k_pass,
                topk_indices=topk_indices,
                head_offset=head_offset,
                num_query_heads=local_num_heads,
            )
        else:
            k_rot = k_rot.view(batch_size, 1, local_seq_len, module.qk_rope_head_dim)
            key_states, value_states = module.expand_kv(k_pass, k_rot)

            # --- exchange heads for the complete sequence
            query_states = ulysses_all_to_all(query_states, group, scatter_dim=1, gather_dim=2)
            key_states = ulysses_all_to_all(key_states, group, scatter_dim=1, gather_dim=2)
            value_states = ulysses_all_to_all(value_states, group, scatter_dim=1, gather_dim=2)

            # The top-k indices already encode causality and padding.
            sparse_mask = module.build_attention_mask_from_topk(
                topk_indices=topk_indices,
                query_states=query_states,
                kv_length=key_states.shape[2],
            )

            modeling = _modeling_module(module)
            attention_interface = modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
                module.config._attn_implementation, modeling.eager_attention_forward
            )
            attn_output, _ = attention_interface(
                module,
                query_states,
                key_states,
                value_states,
                sparse_mask,
                dropout=0.0 if not module.training else module.attention_dropout,
                scaling=module.scaling,
                **kwargs,
            )

        # --- back to the local sequence shard and finish locally
        # Both branches output [B, S_full, H_local, D]: scatter the sequence dim and
        # gather the head dim, never the reverse.
        attn_output = ulysses_all_to_all(attn_output, group, scatter_dim=1, gather_dim=2)
        attn_output = attn_output.reshape(batch_size, local_seq_len, -1)
        attn_output = module.o_proj(attn_output)

        return attn_output, None, topk_indices if module.next_skip_topk else None

    return forward


def get_cp_context():
    """Return the (group, rank, size) of the active CP domain, or (None, 0, 1) when disabled.

    KCP and Ulysses name the same single CP domain.
    """
    from fsdp_turbo.distributed.parallel_state import get_parallel_state

    parallel_state = get_parallel_state()
    for name in ("ulysses", "kcp"):
        size_getter = getattr(parallel_state, f"get_{name}_group_size", None)
        if size_getter is None:
            continue
        size = size_getter()
        if size > 1:
            group = getattr(parallel_state, f"get_{name}_group")()
            rank = getattr(parallel_state, f"get_{name}_rank")()
            return group, rank, size
    return None, 0, 1


def get_kcp_context():
    """Return the (group, rank, size) of the KCP axis, or (None, 0, 1) when disabled."""
    from fsdp_turbo.distributed.parallel_state import get_parallel_state

    parallel_state = get_parallel_state()
    size_getter = getattr(parallel_state, "get_kcp_group_size", None)
    if size_getter is None:
        return None, 0, 1
    kcp_size = size_getter()
    if kcp_size <= 1:
        return None, 0, 1
    return parallel_state.get_kcp_group(), parallel_state.get_kcp_rank(), kcp_size


def get_kcp_linear_attention_forward(original_forward, group):
    """Build a Glm5NextTextLinearAttention forward using KCP state parallelism."""

    def forward(
        module,
        hidden_states: torch.Tensor,
        cache_params=None,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ):
        world_size = dist.get_world_size(group)
        if world_size == 1:
            return original_forward(
                module,
                hidden_states,
                cache_params=cache_params,
                attention_mask=attention_mask,
                **kwargs,
            )
        if cache_params is not None:
            raise ValueError("KCP for GLM5 linear attention does not support cache inputs.")
        if kwargs.get("cu_seqlens") is not None:
            raise ValueError("KCP for GLM5 linear attention does not support pre-packed cu_seqlens inputs.")
        if getattr(module, "kda_implementation", None) != "triton":
            raise ValueError("KCP for GLM5 linear attention requires the triton chunk_kda implementation.")
        if getattr(module, "causal_conv1d_implementation", None) != "triton":
            raise ValueError("KCP for GLM5 linear attention requires the triton causal_conv1d implementation.")

        local_mask = _local_attention_mask(attention_mask, hidden_states, group)
        if local_mask is not None:
            hidden_states = (hidden_states * local_mask[:, :, None]).to(hidden_states.dtype)

        batch_size, local_seq_len = hidden_states.shape[:2]
        kernel_size = module.conv1d.weight.size(-1)
        if kernel_size <= 1:
            raise ValueError(f"KCP conv kernel size must be greater than 1; got {kernel_size}.")
        global_cu_seqlens = torch.tensor(
            [0, local_seq_len * world_size],
            dtype=torch.long,
            device=hidden_states.device,
        )
        context = build_kcp_context(global_cu_seqlens, group, kernel_size)

        # All heads stay local; the kernel passes the conv halo and delta-rule state
        # across ranks.
        mixed_qkv = module.qkv_proj(hidden_states)
        g_raw = module.forget_gate.raw(hidden_states)
        # fp32 sigmoid: rounding beta to the activation dtype increases KCP deviation.
        beta = module.b_proj(hidden_states).float().sigmoid()

        # FLA's CP kernel takes the channel-major [channels, W] layout the fused
        # Conv1d already stores; slice the q|k|v blocks on the leading axis.
        qkv_dim = module.qkv_dim
        conv_weight = module.conv1d.weight.squeeze(1)
        query = kcp_causal_conv1d(
            mixed_qkv[..., :qkv_dim].contiguous(),
            conv_weight[:qkv_dim].contiguous(),
            None,
            module.activation,
            context,
        )
        key = kcp_causal_conv1d(
            mixed_qkv[..., qkv_dim : 2 * qkv_dim].contiguous(),
            conv_weight[qkv_dim : 2 * qkv_dim].contiguous(),
            None,
            module.activation,
            context,
        )
        value = kcp_causal_conv1d(
            mixed_qkv[..., 2 * qkv_dim :].contiguous(),
            conv_weight[2 * qkv_dim :].contiguous(),
            None,
            module.activation,
            context,
        )

        hidden_shape = (batch_size, local_seq_len, module.num_heads, module.head_dim)
        forget_gate = module.forget_gate
        core_attn_out = kcp_chunk_kda(
            q=query.view(hidden_shape),
            k=key.view(hidden_shape),
            v=value.view(hidden_shape),
            g=g_raw.view(hidden_shape),
            beta=beta,
            A_log=forget_gate.A_log,
            dt_bias=forget_gate.dt_bias,
            lower_bound=forget_gate.safe_gate_lower_bound,
            disable_recompute=True,
            context=context,
        )

        gate = module.g_b_proj(module.g_a_proj(hidden_states)).view(hidden_shape)
        output = module.o_norm(core_attn_out, gate).reshape(batch_size, local_seq_len, -1)
        output = module.o_proj(output)
        if local_mask is not None:
            output = (output * local_mask[:, :, None]).to(output.dtype)
        return output

    return forward


def get_kv_allgather_dsa_forward(original_forward, group):
    """Build a Glm5NextTextAttention forward using KV-AllGather and MLA absorption.

    Contiguous split: rank ``r`` owns ``[r*l, (r+1)*l)`` and attends to its causal
    prefix with one ``npu_sparse_flash_attention`` call; only the compressed latent
    crosses ranks. Pairs with :func:`get_kcp_linear_attention_forward` (KDA half).
    """

    def forward(
        module,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        prev_topk_indices: torch.Tensor | None = None,
        **kwargs,
    ):
        world_size = dist.get_world_size(group)
        if world_size == 1:
            return original_forward(
                module,
                hidden_states,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                prev_topk_indices=prev_topk_indices,
                **kwargs,
            )
        if past_key_values is not None:
            raise ValueError("KV-AllGather CP for GLM5 DSA attention does not support cache inputs.")
        if kwargs.get("output_attentions"):
            raise NotImplementedError("KV-AllGather CP for GLM5 DSA attention cannot return attention weights.")
        if getattr(module, "dsa_implementation", "dense") != "sfa":
            raise ValueError("KV-AllGather CP for GLM5 DSA attention requires dsa_implementation='sfa'.")

        rank = dist.get_rank(group)
        batch_size, local_seq_len = hidden_states.shape[:2]
        kv_prefix_len = local_seq_len * (rank + 1)

        # Local MLA projections, identical to the dense path.
        query_shape = (batch_size, local_seq_len, -1, module.qk_head_dim)
        q_resid = module.q_a_layernorm(module.q_a_proj(hidden_states))
        query_states = module.q_b_proj(q_resid).view(query_shape).transpose(1, 2)

        compressed_kv = module.kv_a_proj_with_mqa(hidden_states)
        kv_pass, _ = torch.split(compressed_kv, [module.kv_lora_rank, module.qk_rope_head_dim], dim=-1)
        k_pass = module.kv_a_layernorm(kv_pass).view(batch_size, 1, local_seq_len, module.kv_lora_rank)

        local_mask = _local_attention_mask(attention_mask, hidden_states, group)
        if local_mask is None:
            local_mask = torch.ones(batch_size, local_seq_len, dtype=torch.bool, device=hidden_states.device)

        # --- DSA top-k: local query rows against the global causal prefix
        if module.indexer is not None:
            packed_local = module.indexer.pack_states(hidden_states.detach(), local_mask)
            full_packed = _gather_full_sequence(packed_local, group)
            if not bool(full_packed[:, 0, -1].all()):
                raise ValueError(
                    "KV-AllGather CP expects the sequence to start with a valid token: the indexer "
                    "pools from the first valid position, so left padding would shift the pool "
                    "boundaries away from the prefix ends and change the selected pools."
                )
            # Score only rank-local rows; row_offset maps them to global positions.
            topk_indices = module.indexer.forward_pooled_rows(
                packed_states=full_packed[:, :kv_prefix_len],
                rows_q_resid=q_resid,
                rows_hidden_states=hidden_states,
                rows_mask=local_mask,
                row_offset=rank * local_seq_len,
            )
        else:
            if prev_topk_indices is None:
                raise ValueError("Shared DSA layers require top-k indices from a previous full indexer layer.")
            if prev_topk_indices.size(1) != local_seq_len:
                raise ValueError(
                    "prev_topk_indices are not rank-local: the previous full DSA layer was not "
                    f"KV-AllGather-patched (got {tuple(prev_topk_indices.shape)}, expected "
                    f"q_length={local_seq_len})."
                )
            topk_indices = prev_topk_indices

        # --- gather the compressed latent and attend over the prefix
        # Per-head K/V are never materialised; only the latent crosses ranks.
        latent_shards = all_gather(k_pass.contiguous(), group=group)
        full_k_pass = torch.cat(latent_shards, dim=2)[:, :, :kv_prefix_len]

        attn_output = module.sparse_attention_from_topk(query_states, full_k_pass, topk_indices)
        attn_output = attn_output.reshape(batch_size, local_seq_len, -1).contiguous()
        attn_output = module.o_proj(attn_output)
        return attn_output, None, topk_indices if module.next_skip_topk else None

    return forward


def get_ulysses_linear_attention_forward(original_forward, group):
    """Build a Glm5NextTextLinearAttention forward using sequence/head all-to-all."""

    def forward(
        module,
        hidden_states: torch.Tensor,
        cache_params=None,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ):
        modeling = _modeling_module(module)
        world_size = dist.get_world_size(group)
        if world_size == 1:
            return original_forward(
                module,
                hidden_states,
                cache_params=cache_params,
                attention_mask=attention_mask,
                **kwargs,
            )
        if cache_params is not None:
            raise ValueError("Ulysses CP for GLM5 linear attention does not support cache inputs.")
        if kwargs.get("cu_seqlens") is not None:
            raise ValueError("Ulysses CP for GLM5 linear attention does not support pre-packed cu_seqlens inputs.")
        if getattr(module, "kda_implementation", None) != "triton":
            # The eager branch takes a transformed gate and is not wired for CP.
            raise ValueError("Ulysses CP for GLM5 linear attention requires the triton chunk_kda implementation.")
        if getattr(module, "causal_conv1d_implementation", None) != "triton":
            raise ValueError("Ulysses CP for GLM5 linear attention requires the triton causal_conv1d implementation.")
        if module.num_heads % world_size:
            raise ValueError(f"ulysses size ({world_size}) must divide KDA num_heads ({module.num_heads}).")

        local_mask = _local_attention_mask(attention_mask, hidden_states, group)
        if local_mask is not None:
            dtype = hidden_states.dtype
            hidden_states = (hidden_states * local_mask[:, :, None]).to(dtype)

        batch_size, local_seq_len = hidden_states.shape[:2]
        rank = dist.get_rank(group)
        local_num_heads = module.num_heads // world_size
        head_dim = module.head_dim
        head_start = rank * local_num_heads

        # --- projections on the local shard
        mixed_qkv = module.qkv_proj(hidden_states)  # [B, S_loc, 3 * qkv_dim_full]
        g_raw = module.forget_gate.raw(hidden_states)  # [B, S_loc, qkv_dim_full]
        beta = module.b_proj(hidden_states)  # [B, S_loc, num_heads]

        # mixed_qkv is [q | k | v]; exchange each block separately to keep slices aligned.
        qkv_full = module.qkv_dim  # full-size block (num_heads * head_dim)
        query = _sequence_to_local_channels(mixed_qkv[..., :qkv_full], group)
        key = _sequence_to_local_channels(mixed_qkv[..., qkv_full : 2 * qkv_full], group)
        value = _sequence_to_local_channels(mixed_qkv[..., 2 * qkv_full :], group)
        g_raw = _sequence_to_local_channels(g_raw, group)
        beta = _sequence_to_local_channels(beta, group)

        # Depthwise conv1d makes the weight slices exact; the causal window needs the
        # complete sequence from the all-to-all.
        conv_weight = module.conv1d.weight.squeeze(1).transpose(-1, -2).contiguous()  # [W, 3D]
        causal_conv1d = getattr(modeling, "causal_conv1d")
        q_channels = slice(head_start * head_dim, (head_start + local_num_heads) * head_dim)
        k_channels = slice(qkv_full + head_start * head_dim, qkv_full + (head_start + local_num_heads) * head_dim)
        v_channels = slice(
            2 * qkv_full + head_start * head_dim, 2 * qkv_full + (head_start + local_num_heads) * head_dim
        )

        full_seq_len = query.size(1)
        query, _ = causal_conv1d(
            x=query, weight=conv_weight[:, q_channels].contiguous(), bias=None, activation=module.activation
        )
        key, _ = causal_conv1d(
            x=key, weight=conv_weight[:, k_channels].contiguous(), bias=None, activation=module.activation
        )
        value, _ = causal_conv1d(
            x=value, weight=conv_weight[:, v_channels].contiguous(), bias=None, activation=module.activation
        )

        # --- chunked delta rule over the complete sequence
        hidden_shape = (batch_size, full_seq_len, local_num_heads, head_dim)
        query = query.view(hidden_shape)
        key = key.view(hidden_shape)
        value = value.view(hidden_shape)
        g = g_raw.view(hidden_shape)
        beta = torch.sigmoid(beta)

        forget_gate = module.forget_gate
        a_log = forget_gate.A_log[head_start : head_start + local_num_heads]
        dt_bias = forget_gate.dt_bias.view(module.num_heads, head_dim)[
            head_start : head_start + local_num_heads
        ].reshape(-1)

        chunk_kda = getattr(modeling, "chunk_kda")
        core_attn_out, _ = chunk_kda(
            q=query,
            k=key,
            v=value,
            g=g,
            beta=beta,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            safe_gate=forget_gate.safe_gate_lower_bound is not None,
            lower_bound=forget_gate.safe_gate_lower_bound,
            A_log=a_log,
            dt_bias=dt_bias,
            skip_recompute=True,
        )

        # --- back to sequence shards and finish locally
        core_attn_out = core_attn_out.reshape(batch_size, full_seq_len, -1)
        core_attn_out = _local_channels_to_sequence(core_attn_out, group)
        core_attn_out = core_attn_out.view(batch_size, local_seq_len, module.num_heads, head_dim)

        gate = module.g_b_proj(module.g_a_proj(hidden_states)).view(
            batch_size, local_seq_len, module.num_heads, head_dim
        )
        output = module.o_norm(core_attn_out, gate).reshape(batch_size, local_seq_len, -1)
        output = module.o_proj(output)
        if local_mask is not None:
            output = (output * local_mask[:, :, None]).to(output.dtype)
        return output

    return forward
