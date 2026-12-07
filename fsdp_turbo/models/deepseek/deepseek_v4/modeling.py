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
# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# Copyright (c) 2026 tencent inc. all rights reserved.
#
# This file is adapted from the DeepSeek-V4 reference model implementation
# (DeepSeek-AI official release) for FSDPTurbo training: dense-attention and
# FSDPTurbo adaptations (expert-parallel dispatch, reduced config, hash-MoE
# buffers).
# You may obtain a copy of the License at LICENSE (Apache-2.0) in the repo root.
"""DeepSeek-V4 adaptation for transformers >= 5.8.1.

Overrides expert execution and NPU attention via ``indexed_sparse_attention``.
Compressor subclasses expose sparse indices while preserving the stock mask/cache
interface. Optional fused indexer selection, KL training and MTP reuse shared ops.

"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn
from torch.distributed._functional_collectives import all_to_all_single_autograd
from torch.distributed.tensor import DTensor
from transformers.masking_utils import create_sliding_window_causal_mask
from transformers.utils import can_return_tuple
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.modeling_outputs import MoeCausalLMOutputWithPast, MoeModelOutputWithPast
from transformers.cache_utils import DynamicCache
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4Attention as HFDeepseekV4Attention,
    DeepseekV4Indexer as HFDeepseekV4Indexer,
    DeepseekV4RMSNorm as HFDeepseekV4RMSNorm,
    load_balancing_loss_func,
    DeepseekV4CSACompressor as HFDeepseekV4CSACompressor,
    DeepseekV4HCACompressor as HFDeepseekV4HCACompressor,
    DeepseekV4DecoderLayer as HFDeepseekV4DecoderLayer,
    DeepseekV4HyperConnection as HFDeepseekV4HyperConnection,
    DeepseekV4Experts as HFDeepseekV4Experts,
    DeepseekV4ForCausalLM as HFDeepseekV4ForCausalLM,
    DeepseekV4MLP as HFDeepseekV4MLP,
    DeepseekV4Model as HFDeepseekV4Model,
    DeepseekV4SparseMoeBlock as HFDeepseekV4SparseMoeBlock,
    apply_rotary_pos_emb as _stock_apply_rotary_pos_emb,
    eager_attention_forward,
)

from fsdp_turbo.distributed.expert_parallel.dispatcher import (
    alltoall_combine,
    alltoall_dispatch,
    dispatch_preprocess,
)
from fsdp_turbo.distributed.expert_parallel.utils import (
    fixed_router_for_debug,
    normalize_expert_args,
)
from fsdp_turbo.ops.clipped_swiglu import clipped_swiglu
from fsdp_turbo.ops.rope import rope
from fsdp_turbo.ops.moe import grouped_matmul
from fsdp_turbo.ops.mhc import mhc_post, mhc_pre_sinkhorn
from fsdp_turbo.ops.lightning_indexer_v2 import lightning_indexer_v2
from fsdp_turbo.ops.rms_norm import rms_norm
from fsdp_turbo.ops.indexer_kl_metric import indexer_kl_metric
from fsdp_turbo.ops.sparse_flash_mla import sparse_flash_mla, sparse_flash_mla_backward
from fsdp_turbo.ops.sparse_lightning_indexer_kl_loss_grad import sparse_lightning_indexer_kl_loss_grad
from .indexer_loss import compute_dsa_indexer_loss, attach_indexer_loss, collect_indexer_losses, IndexerLossAutoScaler
from .mtp import MTPLossAutoScaler, MultiTokenPredictionBlock, MTPCausalLMOutputWithPast
from fsdp_turbo.ops.sparse_flash_mla import indexed_sparse_attention
from fsdp_turbo.utils.env import sparse_flash_mla_validation_enabled
from .context_parallel import deepseek_v4_cp_attention_forward


def apply_rotary_pos_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Use the existing NPU RoPE op, retaining stock RoPE on other devices.

    Coefficients are [B,S,R/2]. The input and its leading non-rotary channels
    remain unchanged; negating sin applies the attention output rotation.
    """
    if x.device.type != "npu":
        return _stock_apply_rotary_pos_emb(x, cos, sin)
    rotary_dim = 2 * cos.shape[-1]
    rotated = rope(
        x[..., -rotary_dim:].transpose(1, 2),
        cos.unsqueeze(2),
        sin.unsqueeze(2),
        interleaved=True,
    )
    return torch.cat((x[..., :-rotary_dim].transpose(1, 2), rotated), dim=-1).transpose(1, 2)


@dataclass
class AttentionIndexerLoss:
    """Per-forward auxiliary scales and a metric populated by backward.

    Pass explicitly through checkpointed layers. Each microbatch owns its
    metric buffer, read only after backward. Scales include the loss coefficient;
    gradient_scale also includes gradient accumulation scaling.
    """

    metric: torch.Tensor
    gradient_scale: float
    metric_scale: float


class _AttentionIndexerLossFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query,
        raw_kv,
        compressed_kv,
        indices,
        sinks,
        raw_indices,
        scale,
        ratio,
        window,
        index_query,
        index_key,
        index_weights,
        loss_context,
    ):
        output, lse = sparse_flash_mla(
            query,
            raw_kv,
            sinks,
            raw_indices,
            scale,
            compressed_key_value=compressed_kv,
            compressed_topk_indices=indices,
            compress_ratio=ratio,
            window_size=window,
        )
        ctx.save_for_backward(
            query,
            raw_kv,
            compressed_kv,
            indices,
            sinks,
            raw_indices,
            output,
            lse,
            index_query,
            index_key,
            index_weights,
        )
        ctx.scale, ctx.ratio, ctx.window = scale, ratio, window
        ctx.loss_context = loss_context
        return output

    @staticmethod
    def backward(ctx, grad_output):
        query, raw_kv, compressed_kv, indices, sinks, raw_indices, output, lse, iq, ik, iw = ctx.saved_tensors
        attention = sparse_flash_mla_backward(
            query,
            raw_kv,
            sinks,
            raw_indices,
            ctx.scale,
            compressed_key_value=compressed_kv,
            compressed_topk_indices=indices,
            grad_output=grad_output,
            output=output,
            softmax_lse=lse,
            compress_ratio=ctx.ratio,
            window_size=ctx.window,
        )
        indexer = sparse_lightning_indexer_kl_loss_grad(
            iq,
            ik,
            iw,
            indices,
            attention.teacher,
            compress_ratio=ctx.ratio,
            residual=raw_kv.shape[1] % ctx.ratio,
        )
        tokens = iq.shape[0] * iq.shape[1]
        scale = ctx.loss_context.gradient_scale / tokens
        ctx.loss_context.metric.add_(
            indexer_kl_metric(attention.teacher, indexer.probabilities, use_fused=False)
            * (ctx.loss_context.metric_scale / tokens)
        )
        return (
            attention.query,
            attention.key_value,
            attention.compressed_key_value,
            None,
            attention.attention_sink,
            None,
            None,
            None,
            None,
            indexer.query * scale,
            indexer.key * scale,
            indexer.weights * scale,
            None,
        )


def lightning_indexer_loss_attention(
    query: torch.Tensor,
    key_value: torch.Tensor,
    attention_sink: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    *,
    compressed_key_value: torch.Tensor,
    compressed_topk_indices: torch.Tensor,
    indexer_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    indexer_loss_context: AttentionIndexerLoss,
    compress_ratio: int = 4,
    window_size: int = 128,
) -> torch.Tensor:
    """Run V4 CSA and attach the explicitly scaled indexer auxiliary gradient.

    The model owns loss weighting and logging. Public ops provide attention
    derivatives/teacher and raw indexer derivatives without model state.
    Inputs represent one unpadded full sequence in BSND layout.
    """
    if indexer_inputs is None or indexer_loss_context is None:
        raise ValueError("LI loss fusion requires indexer inputs and a loss context")
    if compressed_key_value is None or compressed_topk_indices is None or compress_ratio != 4:
        raise ValueError("LI loss fusion requires nonempty ratio-four compressed KV and indices")
    return _AttentionIndexerLossFunction.apply(
        query,
        key_value,
        compressed_key_value,
        compressed_topk_indices,
        attention_sink.float(),
        topk_indices,
        softmax_scale,
        compress_ratio,
        window_size,
        *indexer_inputs,
        indexer_loss_context,
    )


def _sliding_window_indices(
    batch_size: int,
    sequence_length: int,
    window_size: int,
    device: torch.device,
) -> torch.Tensor:
    query_positions = torch.arange(sequence_length, device=device).view(-1, 1)
    offsets = torch.arange(window_size, device=device).view(1, -1)
    indices = query_positions - window_size + 1 + offsets
    indices = indices.masked_fill(indices < 0, -1)
    return indices.unsqueeze(0).expand(batch_size, -1, -1).to(torch.int32)


def _compress_training_key_value(
    compressor: HFDeepseekV4HCACompressor | HFDeepseekV4CSACompressor | HFDeepseekV4Indexer,
    hidden_states: torch.Tensor,
    *,
    overlap: bool,
) -> torch.Tensor:
    """Stock no-cache pooling and RoPE, without allocating a compressed attention mask."""
    batch_size, sequence_length, _ = hidden_states.shape
    ratio = compressor.compress_rate
    compressed_length = sequence_length // ratio
    usable = compressed_length * ratio
    key_value = compressor.kv_proj(hidden_states)[:, :usable]
    gate = compressor.gate_proj(hidden_states)[:, :usable]
    if compressed_length == 0:
        return key_value.new_zeros((batch_size, 1, 0, compressor.head_dim))
    key_value = key_value.view(batch_size, compressed_length, ratio, -1)
    gate = gate.view(batch_size, compressed_length, ratio, -1) + compressor.position_bias.to(gate.dtype)
    if overlap:
        # CSA pools the current Cb half with the preceding window's Ca half.
        overlap_shape = (batch_size, compressed_length, 2 * ratio, compressor.head_dim)
        overlap_key_value = key_value.new_zeros(overlap_shape)
        overlap_gate = gate.new_full(overlap_shape, float("-inf"))
        overlap_key_value[:, :, ratio:] = key_value[..., compressor.head_dim :]
        overlap_gate[:, :, ratio:] = gate[..., compressor.head_dim :]
        overlap_key_value[:, 1:, :ratio] = key_value[:, :-1, :, : compressor.head_dim]
        overlap_gate[:, 1:, :ratio] = gate[:, :-1, :, : compressor.head_dim]
        key_value, gate = overlap_key_value, overlap_gate
    compressed = compressor.kv_norm(
        (key_value * gate.softmax(dim=2, dtype=torch.float32).to(key_value.dtype)).sum(dim=2)
    )
    positions = (torch.arange(compressed_length, device=compressed.device) * ratio).unsqueeze(0)
    cos, sin = compressor.rotary_emb(
        compressed, position_ids=positions.expand(batch_size, -1), layer_type=compressor.rope_layer_type
    )
    return apply_rotary_pos_emb(compressed.unsqueeze(1), cos, sin)


class DeepseekV4RMSNorm(HFDeepseekV4RMSNorm):
    """Weighted RMSNorm with stock FP32 arithmetic and configured operator dispatch."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Normalize in FP32 and return the input dtype without replacing weights."""
        return rms_norm(
            hidden_states.float(),
            self.weight.float(),
            self.variance_epsilon,
        ).to(hidden_states.dtype)


class DeepseekV4Indexer(HFDeepseekV4Indexer):
    """PR indexer parameters with LLM fused selection and trainable KL scores."""

    def __init__(self, config: DeepseekV4Config) -> None:
        """Build stock projections and select the compressed-key RMSNorm path."""
        super().__init__(config)
        self.config = config
        self.kv_norm = DeepseekV4RMSNorm(self.head_dim, config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_residual: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: object | None,
        layer_idx: int,
        *,
        return_scores: bool = False,
        return_indexer_inputs: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Keep native inference; expose differentiable selected scores for training."""
        fused = (
            getattr(self.config, "ops", {}).get("lightning_indexer_v2", "eager") == "ascendc"
            and hidden_states.device.type == "npu"
        )
        if not fused and not return_scores and not return_indexer_inputs:
            return super().forward(hidden_states, q_residual, position_ids, past_key_values, layer_idx)
        if past_key_values is not None:
            raise ValueError("The migrated fused/loss indexer requires full-sequence training without KV cache.")
        # LLM trains the indexer without sending its auxiliary gradient into the backbone.
        hidden_states, q_residual = hidden_states.detach(), q_residual.detach()
        compressed = _compress_training_key_value(self, hidden_states, overlap=True)[:, 0]
        batch, length = hidden_states.shape[:2]
        query = self.q_b_proj(q_residual).view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        cos, sin = self.rotary_emb(hidden_states, position_ids=position_ids, layer_type=self.rope_layer_type)
        query = apply_rotary_pos_emb(query, cos, sin).transpose(1, 2)
        topk = min(self.index_topk, compressed.shape[1])
        if fused or return_indexer_inputs:
            weights = self.scorer.weights_proj(hidden_states).float()
            weights = weights * self.scorer.weights_scaling * self.scorer.softmax_scale
        if fused and topk:
            # Selection remains detached; fused attention backward supplies KL gradients.
            with torch.no_grad():
                indices = lightning_indexer_v2(
                    query,
                    compressed,
                    weights,
                    topk=topk,
                    compress_ratio=self.compress_rate,
                    layout="BSND",
                )
            if return_indexer_inputs:
                return indices.long(), (
                    query.contiguous(),
                    compressed.contiguous(),
                    weights.contiguous(),
                )
            if not return_scores:
                return indices.long()
        if not fused or return_scores or not topk:
            scores = self.scorer(query, compressed, hidden_states)
            visible = torch.arange(compressed.shape[1], device=query.device).view(1, 1, -1)
            scores = scores.masked_fill(visible >= ((position_ids + 1) // self.compress_rate).unsqueeze(-1), -torch.inf)
            if not fused or not topk:
                values, indices = scores.topk(topk, dim=-1)
                invalid = indices >= ((position_ids + 1) // self.compress_rate).unsqueeze(-1)
                indices = indices.masked_fill(invalid, -1)
            else:
                values = scores.gather(-1, indices.clamp_min(0).long())
            values = values.masked_fill(indices < 0, -torch.inf)
        if return_indexer_inputs:
            return indices.long(), (query.contiguous(), compressed.contiguous(), weights.contiguous())
        return (indices.long(), values) if return_scores else indices.long()


class DeepseekV4HCACompressor(HFDeepseekV4HCACompressor):
    """Stock HCA with a mask-free full-sequence training output for sparse attention."""

    def __init__(self, config: DeepseekV4Config) -> None:
        """Assemble the stock compressor with the model-owned RMSNorm path."""
        super().__init__(config)
        self.kv_norm = DeepseekV4RMSNorm(self.head_dim, config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_residual: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: object | None,
        layer_idx: int,
        *,
        return_indices: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return stock KV/mask, or KV/None for implicit HCA causality without a cache."""
        if not return_indices:
            return super().forward(hidden_states, q_residual, position_ids, past_key_values, layer_idx)
        if past_key_values is not None:
            raise ValueError("Sparse compressor indices require full-sequence training without KV cache.")
        return _compress_training_key_value(self, hidden_states, overlap=False), None


class DeepseekV4CSACompressor(HFDeepseekV4CSACompressor):
    """Stock CSA with direct indexer output for full-sequence sparse attention."""

    def __init__(self, config: DeepseekV4Config) -> None:
        """Assemble compressor and indexer norms with shared operator dispatch."""
        super().__init__(config)
        self.kv_norm = DeepseekV4RMSNorm(self.head_dim, config.rms_norm_eps)
        self.indexer = DeepseekV4Indexer(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_residual: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: object | None,
        layer_idx: int,
        *,
        return_indices: bool = False,
        return_scores: bool = False,
        return_indexer_inputs: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        ]
    ):
        """Return PR KV/mask or KV/indices, optionally with differentiable KL scores."""
        if not return_indices and not return_scores and not return_indexer_inputs:
            return super().forward(hidden_states, q_residual, position_ids, past_key_values, layer_idx)
        if past_key_values is not None:
            raise ValueError("Sparse compressor indices require full-sequence training without KV cache.")
        compressed = _compress_training_key_value(self, hidden_states, overlap=True)
        if return_scores or return_indexer_inputs:
            indices, scores = self.indexer(
                hidden_states,
                q_residual,
                position_ids,
                None,
                layer_idx,
                return_scores=not return_indexer_inputs,
                return_indexer_inputs=return_indexer_inputs,
            )
            if return_indices:
                return compressed, indices.to(torch.int32), scores
            bias = compressed.new_full(
                (hidden_states.shape[0], 1, hidden_states.shape[1], compressed.shape[2]), -torch.inf
            )
            valid = indices >= 0
            counts = torch.zeros_like(bias, dtype=torch.int32)
            counts.scatter_add_(-1, indices.clamp_min(0).unsqueeze(1), valid.unsqueeze(1).int())
            return compressed, bias.masked_fill(counts > 0, 0), (indices, scores)
        indices = self.indexer(hidden_states, q_residual, position_ids, None, layer_idx)
        return compressed, indices.to(torch.int32)


def _deepseek_v4_sparse_attention(
    module: nn.Module,
    query: torch.Tensor,
    key_value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    *,
    compressed_key_value: torch.Tensor | None = None,
    compressed_topk_indices: torch.Tensor | None = None,
    indexer_inputs=None,
    indexer_loss_context: AttentionIndexerLoss | None = None,
    cu_seqlens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, None]:
    """Pass separate raw/compressed KV and indexer output to SparseFlashMla."""
    if dropout:
        raise NotImplementedError("DeepSeek-V4 sparse attention requires attention_dropout=0.")
    batch_size, _, sequence_length, head_dim = query.shape
    if key_value.shape != (batch_size, 1, sequence_length, head_dim):
        raise ValueError("DeepSeek-V4 sparse attention requires full-sequence shared KV with shape [B,1,S,D].")
    compressor = module.compressor
    compress_ratio = compressor.compress_rate if compressor is not None else 1
    if cu_seqlens is None:
        if attention_mask is None or not attention_mask.is_floating_point():
            raise ValueError("DeepSeek-V4 sparse attention requires an additive sliding-window mask.")
        if (
            attention_mask.ndim != 4
            or attention_mask.shape[0] not in (1, batch_size)
            or attention_mask.shape[1:] != (1, sequence_length, sequence_length)
        ):
            raise ValueError("DeepSeek-V4 sparse attention requires a head-independent [B,1,S,S] sliding-window mask.")
        # Full-sequence, unpadded/unpacked input is a caller contract. Content checks
        # allocate quadratic tensors and synchronize the device; enable only for debugging.
        if sparse_flash_mla_validation_enabled():
            mask = attention_mask.expand(batch_size, -1, -1, -1).squeeze(1)
            allowed = mask == 0
            blocked = torch.isneginf(mask) | (mask == torch.finfo(mask.dtype).min)
            if not bool((allowed | blocked).all()):
                raise NotImplementedError("DeepSeek-V4 sparse attention does not support additive sliding-window bias.")
            positions = torch.arange(sequence_length, device=query.device)
            expected_original = (positions[None, :] <= positions[:, None]) & (
                positions[None, :] > positions[:, None] - module.sliding_window
            )
            if not torch.equal(allowed, expected_original.unsqueeze(0).expand(batch_size, -1, -1)):
                raise NotImplementedError("DeepSeek-V4 sparse attention requires unpadded, unpacked microbatches.")

        if module.layer_type == "compressed_sparse_attention":
            if compress_ratio != 4:
                raise NotImplementedError("CANN CSA sparse attention requires compress_rate=4.")
            if compressed_topk_indices is None or compressed_topk_indices.shape[-1] > 1024:
                raise ValueError("CSA requires compressed indices within the CANN top-k limit.")
        elif compressed_topk_indices is not None:
            raise ValueError("HCA and sliding attention require compressed_topk_indices=None.")
    if compressed_key_value is not None:
        compressed_key_value = (
            compressed_key_value[:, 0].to(dtype=query.dtype).contiguous() if compressed_key_value.shape[2] else None
        )
        if compressed_key_value is None:
            compressed_topk_indices = None
    attention_op = indexed_sparse_attention
    extra = {}
    if indexer_inputs is not None:
        attention_op = lightning_indexer_loss_attention
        extra = {"indexer_inputs": indexer_inputs, "indexer_loss_context": indexer_loss_context}
    query = query.transpose(1, 2).contiguous()
    key_value = key_value[:, 0].to(dtype=query.dtype).contiguous()
    if cu_seqlens is None:
        windows = _sliding_window_indices(batch_size, sequence_length, module.sliding_window, query.device)
    else:
        query, key_value = query[0], key_value[0]
        boundaries = cu_seqlens.tolist()
        windows = torch.cat(
            [
                _sliding_window_indices(1, end - start, module.sliding_window, query.device)[0]
                for start, end in zip(boundaries[:-1], boundaries[1:])  # noqa: RUF007
            ]
        )
        if compressed_key_value is not None:
            compressed_key_value = compressed_key_value[0]
        if compressed_topk_indices is not None:
            compressed_topk_indices = compressed_topk_indices[0]
        extra.update(layout="TND", cu_seqlens=cu_seqlens)
    output = attention_op(
        query,
        key_value,
        module.sinks.float().contiguous(),
        windows,
        scaling,
        compressed_key_value=compressed_key_value,
        compressed_topk_indices=compressed_topk_indices,
        compress_ratio=compress_ratio if compressed_key_value is not None else 1,
        window_size=module.sliding_window,
        **extra,
    )
    return output.unsqueeze(0) if cu_seqlens is not None else output, None


class DeepseekV4Attention(HFDeepseekV4Attention):
    """Stock DeepSeek-V4 attention with the shared NPU SparseFlashMla backend."""

    def __init__(self, config: DeepseekV4Config, layer_idx: int) -> None:
        """Assemble attention and compressor norms with shared operator dispatch."""
        super().__init__(config, layer_idx)
        self.q_a_norm = DeepseekV4RMSNorm(config.q_lora_rank, config.rms_norm_eps)
        self.kv_norm = DeepseekV4RMSNorm(self.head_dim, config.rms_norm_eps)
        if self.layer_type == "compressed_sparse_attention":
            self.compressor = DeepseekV4CSACompressor(config)
        elif self.layer_type == "heavily_compressed_attention":
            self.compressor = DeepseekV4HCACompressor(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: object,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        past_key_values: object | None = None,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Preserve BSND attention and add document-local compression for packed TND."""
        cu_seqlens = kwargs.pop("cu_seqlens", None)
        needs_loss = (
            self.training
            and torch.is_grad_enabled()
            and self.layer_type == "compressed_sparse_attention"
            and bool(getattr(self.config, "indexer_loss_coeff", 0.0))
        )
        fused_indexer = getattr(self.config, "ops", {}).get("lightning_indexer_v2", "eager") == "ascendc"
        sparse_attention = hidden_states.device.type == "npu" and getattr(self.config, "use_sparse_flash_attn", False)
        if cu_seqlens is None and not sparse_attention and not needs_loss and not fused_indexer:
            return super().forward(
                hidden_states,
                position_embeddings,
                position_ids,
                attention_mask,
                past_key_values,
                **kwargs,
            )
        if past_key_values is not None and past_key_values.get_seq_length() > 0:
            raise ValueError("DeepSeek-V4 sparse-attention training does not support non-empty KV cache inputs.")

        if cu_seqlens is None:
            expected_positions = torch.arange(hidden_states.shape[1], device=position_ids.device)
            if not torch.equal(position_ids, expected_positions.unsqueeze(0).expand_as(position_ids)):
                raise NotImplementedError(
                    "DeepSeek-V4 sparse attention requires contiguous positions starting at zero."
                )

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        cos, sin = position_embeddings[self.rope_layer_type]
        q_residual = self.q_a_norm(self.q_a_proj(hidden_states))
        query = self.q_b_norm(self.q_b_proj(q_residual).view(*hidden_shape)).transpose(1, 2)
        query = apply_rotary_pos_emb(query, cos, sin)
        key_value = self.kv_norm(self.kv_proj(hidden_states)).view(*hidden_shape).transpose(1, 2)
        key_value = apply_rotary_pos_emb(key_value, cos, sin)

        loss_context = kwargs.pop("attention_indexer_loss", None)
        fused_loss = (
            needs_loss and cu_seqlens is None and fused_indexer and sparse_attention and loss_context is not None
        )
        # Empty compressed sequences retain the existing eager loss behavior.
        fused_loss = fused_loss and hidden_states.shape[1] >= self.compressor.compress_rate if needs_loss else False
        indexer_inputs = None
        compressed_key_value = compressed_indices = index_scores = None
        if self.compressor is not None:
            if cu_seqlens is not None:
                packed_compression = []
                boundaries = cu_seqlens.tolist()
                for start, end in zip(boundaries[:-1], boundaries[1:]):  # noqa: RUF007
                    rows = slice(start, end)
                    result = self.compressor(
                        hidden_states[:, rows],
                        q_residual[:, rows],
                        position_ids[:, rows],
                        None,
                        self.layer_idx,
                        return_indices=True,
                        **({"return_scores": True} if needs_loss else {}),
                    )
                    packed_compression.append((rows, result))
                compressed_key_value = torch.cat([result[0] for _, result in packed_compression], dim=2)
                if self.layer_type == "compressed_sparse_attention":
                    width = max(result[1].shape[-1] for _, result in packed_compression)
                    compressed_indices = torch.cat(
                        [
                            torch.nn.functional.pad(result[1], (0, width - result[1].shape[-1]), value=-1)
                            for _, result in packed_compression
                        ],
                        dim=1,
                    )
            elif needs_loss:
                compressed_key_value, compressed_indices, index_scores = self.compressor(
                    hidden_states,
                    q_residual,
                    position_ids,
                    None,
                    self.layer_idx,
                    return_indices=True,
                    return_scores=not fused_loss,
                    return_indexer_inputs=fused_loss,
                )
            else:
                compressed_key_value, compressed_indices = self.compressor(
                    hidden_states,
                    q_residual,
                    position_ids,
                    None,
                    self.layer_idx,
                    return_indices=True,
                )

        if fused_loss:
            indexer_inputs, index_scores = index_scores, None
        if cu_seqlens is not None or sparse_attention:
            attention_output, attention_weights = _deepseek_v4_sparse_attention(
                self,
                query,
                key_value,
                attention_mask,
                self.scaling,
                0.0 if not self.training else self.attention_dropout,
                compressed_key_value=compressed_key_value,
                compressed_topk_indices=compressed_indices,
                indexer_inputs=indexer_inputs,
                indexer_loss_context=loss_context if fused_loss else None,
                cu_seqlens=cu_seqlens,
            )
        else:
            combined = key_value
            mask = attention_mask
            if compressed_key_value is not None and compressed_key_value.shape[2]:
                combined = torch.cat([key_value, compressed_key_value], dim=2)
                count = compressed_key_value.shape[2]
                if compressed_indices is None:
                    valid = torch.arange(count, device=query.device).view(1, 1, 1, -1)
                    valid = valid < ((position_ids + 1) // self.compressor.compress_rate).unsqueeze(1).unsqueeze(-1)
                else:
                    counts = torch.zeros((*compressed_indices.shape[:2], count), device=query.device, dtype=torch.int32)
                    counts.scatter_add_(-1, compressed_indices.clamp_min(0).long(), (compressed_indices >= 0).int())
                    valid = (counts > 0).unsqueeze(1)
                bias = query.new_zeros((hidden_states.shape[0], 1, hidden_states.shape[1], count))
                bias = bias.masked_fill(~valid, -torch.inf)
                mask = torch.cat([mask, bias], dim=-1)
            attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, eager_attention_forward
            )
            attention_output, attention_weights = attention_interface(
                self,
                query,
                combined,
                combined,
                mask,
                scaling=self.scaling,
                dropout=0.0 if not self.training else self.attention_dropout,
                sliding_window=self.sliding_window,
                s_aux=self.sinks,
                **kwargs,
            )
        if needs_loss and cu_seqlens is not None:
            for rows, (compressed, indices, scores) in packed_compression:
                if scores.shape[-1]:
                    with collect_indexer_losses() as document_losses:
                        self.attach_indexer_objective(
                            attention_output[:, rows],
                            query[:, :, rows],
                            compressed,
                            indices,
                            scores,
                            position_ids[:, rows],
                            raw_key=key_value[:, :, rows],
                        )
                    attach_indexer_loss(
                        attention_output,
                        document_losses[0] * ((rows.stop - rows.start) / hidden_states.shape[1]),
                    )
        elif needs_loss and not fused_loss and index_scores.shape[-1]:
            attention_output = self.attach_indexer_objective(
                attention_output,
                query,
                compressed_key_value,
                compressed_indices,
                index_scores,
                position_ids,
                raw_key=key_value,
                raw_attention_mask=attention_mask,
            )
        attention_output = apply_rotary_pos_emb(attention_output.transpose(1, 2), cos, -sin).transpose(1, 2)
        grouped = attention_output.reshape(*input_shape, self.config.o_groups, -1)
        grouped = self.o_a_proj(grouped).flatten(2)
        return self.o_b_proj(grouped), attention_weights

    def attach_indexer_objective(
        self,
        output: torch.Tensor,
        query: torch.Tensor,
        compressed: torch.Tensor,
        indices: torch.Tensor,
        scores: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        raw_key: torch.Tensor | None = None,
        raw_attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Attach LLM KL gradients while keeping the attention teacher detached."""
        ratio = self.compressor.compress_rate
        scores = torch.where((position_ids < ratio - 1).unsqueeze(-1), torch.zeros_like(scores), scores)
        loss = compute_dsa_indexer_loss(
            scores,
            indices.long(),
            query.detach(),
            compressed.detach(),
            self.scaling,
            self.config.indexer_loss_coeff,
            True,
            None,
            ratio,
            position_ids=position_ids,
            raw_key=raw_key,
            raw_attention_mask=raw_attention_mask,
            sinks=self.sinks,
            sliding_window=self.sliding_window,
        )
        return attach_indexer_loss(output, loss)


class DeepseekV4Experts(HFDeepseekV4Experts):
    """Routed experts with stock routing and an overridden clipped activation.

    Both the inherited forward and native_eager_forward use _apply_gate.
    EP weights retain the stock [E, 2*I, H] and [E, H, I] projection layouts.
    """

    def __init__(self, config: DeepseekV4Config) -> None:
        """Keep stock expert weights and select the model-owned activation."""
        super().__init__(config)
        self.activation_name = config.hidden_act

    def _apply_gate(self, gate_up: torch.Tensor) -> torch.Tensor:
        return self.apply_expert_activation(gate_up)

    def apply_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        """Apply model-defined clipping/activation through configured operator backends."""
        if self.activation_name == "silu" and self.limit is not None and self.limit > 0:
            return clipped_swiglu(gate_up, self.limit)
        gate, up = gate_up.chunk(2, dim=-1)
        if self.limit is not None:
            gate = gate.clamp(max=self.limit)
            up = up.clamp(min=-self.limit, max=self.limit)
        return self.act_fn(gate) * up

    def native_eager_forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        *,
        ep_group,
        fixed_router: bool = False,
    ) -> torch.Tensor:
        """Run EP with the released DeepSeek expert arithmetic order.

        Token routing and combination retain the native eager ordering (only
        the *which-experts* selection is static for hash-MoE layers), while the
        two expert projections use the accelerator's grouped GEMM. The final
        routed-expert accumulation runs in FP32, matching the reference.
        """
        original_shape = hidden_states.shape
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        top_k_index, top_k_weights = normalize_expert_args(top_k_index, top_k_weights)
        if fixed_router:
            top_k_index, top_k_weights = fixed_router_for_debug(
                top_k_index,
                top_k_weights,
                self.num_global_experts,
            )

        indices, split_sizes = dispatch_preprocess(
            ep_group,
            top_k_index,
            self.num_global_experts,
            self.expert_ids_per_ep_rank,
        )
        local_counts, _ = indices
        input_split, output_splits = split_sizes

        hidden_states, unpermute_indices = alltoall_dispatch(
            ep_group,
            hidden_states,
            top_k_index,
            indices,
            split_sizes,
            fused=False,
        )
        # Dispatch returns restore indices; invert them to permute routing weights.
        source_order, expert_order = (torch.argsort(order) for order in unpermute_indices)
        router_weights = top_k_weights.reshape(-1).index_select(0, source_order.long())
        router_weights = all_to_all_single_autograd(
            router_weights,
            output_splits.tolist(),
            input_split.tolist(),
            ep_group,
        )
        router_weights = router_weights.index_select(0, expert_order.long())
        gate_up_proj = self.gate_up_proj.to_local() if isinstance(self.gate_up_proj, DTensor) else self.gate_up_proj
        down_proj = self.down_proj.to_local() if isinstance(self.down_proj, DTensor) else self.down_proj

        gate_up = grouped_matmul(
            hidden_states,
            local_counts,
            gate_up_proj,
            use_eager=False,
        ).float()
        intermediate = self._apply_gate(gate_up)
        # Do not mutate an activation output that a fused backward may save.
        intermediate = intermediate * router_weights.float().unsqueeze(-1)
        expert_output = grouped_matmul(
            intermediate.to(hidden_states.dtype),
            local_counts,
            down_proj,
            use_eager=False,
        )

        # The probabilities are already applied. Ones preserve the original
        # [tokens, top-k] combine shape. Converting before the shared combine
        # makes both its return AllToAll and final expert sum operate in FP32.
        combine_weights = torch.ones_like(top_k_weights, dtype=torch.float32)
        output = alltoall_combine(
            ep_group,
            expert_output.float(),
            combine_weights,
            unpermute_indices,
            split_sizes,
            fused=False,
        )
        return output.view(*original_shape)


class DeepseekV4MLP(HFDeepseekV4MLP):
    """Shared expert MLP with clipped SwiGLU and the stock projection dtype."""

    def __init__(self, config: DeepseekV4Config) -> None:
        """Build stock projections and select the model-owned activation."""
        super().__init__(config)
        self.activation_name = config.hidden_act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply clipped gate/up activation before the shared down projection."""
        if self.activation_name != "silu" or self.limit is None or self.limit <= 0:
            return super().forward(x)
        gate_up = torch.cat((self.gate_proj(x), self.up_proj(x)), dim=-1)
        return self.down_proj(clipped_swiglu(gate_up, self.limit))


class DeepseekV4SparseMoeBlock(HFDeepseekV4SparseMoeBlock):
    """MoE block whose routed experts use the FSDPTurbo subclass above.

    The gate (top-k or hash) retains the stock implementation. Routed and
    shared experts select the model-owned SwiGLU activation.
    """

    def __init__(self, config: DeepseekV4Config, layer_idx: int) -> None:
        """Assemble the stock router and SwiGLU-aware expert subclasses."""
        super().__init__(config, layer_idx)
        self.experts = DeepseekV4Experts(config)
        self.shared_experts = DeepseekV4MLP(config)

    def forward(self, hidden_states: torch.Tensor, input_ids: torch.Tensor | None = None) -> torch.Tensor:
        # Stock flow (routing + shared-expert mixing), but the routed-expert
        # accumulate runs in FP32 (reference semantics) and can therefore come
        # out wider than the block input. The stock DecoderLayer expects the
        # MoE output in the input dtype (it mixes with ``post.to(dtype)``), so
        # cast back at the block boundary.
        batch, seq_len, hidden_dim = hidden_states.shape
        residual = hidden_states
        flat = hidden_states.view(-1, hidden_dim)
        if self.is_hash:
            _, weights, indices = self.gate(hidden_states, input_ids)
        else:
            _, weights, indices = self.gate(hidden_states)
        routed = self.experts(flat, indices, weights).view(batch, seq_len, hidden_dim)
        return (routed + self.shared_experts(residual)).to(hidden_states.dtype)


# routed call hits ``self.experts`` -> the FSDPTurbo subclass.


class DeepseekV4HyperConnection(HFDeepseekV4HyperConnection):
    """Use registered mHC coefficients with V4's current-sublayer collapse."""

    def forward(self, hidden_streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return FP32 post/mixer coefficients and collapsed activation streams."""
        collapsed, post, comb = mhc_pre_sinkhorn(
            hidden_streams,
            self.fn,
            self.scale,
            self.base,
            hc_mult=self.hc_mult,
            num_iters=self.hc_sinkhorn_iters,
            hc_eps=self.hc_eps,
            norm_eps=self.input_norm.eps,
        )
        return post, comb, collapsed


class DeepseekV4DecoderLayer(HFDeepseekV4DecoderLayer):
    """Decoder block with FSDPTurbo attention, experts and registered mHC ops."""

    def __init__(self, config: DeepseekV4Config, layer_idx: int) -> None:
        """Assemble model subclasses; the ops registry selects mHC backends."""
        super().__init__(config, layer_idx)
        self.self_attn = DeepseekV4Attention(config, layer_idx)
        self.mlp = DeepseekV4SparseMoeBlock(config, layer_idx)
        self.attn_hc = DeepseekV4HyperConnection(config)
        self.ffn_hc = DeepseekV4HyperConnection(config)
        self.input_layernorm = DeepseekV4RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = DeepseekV4RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        """Apply current-sublayer mHC and mix residuals through registered post ops."""
        post, comb, collapsed = self.attn_hc(hidden_states)
        attn_output, _ = self.self_attn(self.input_layernorm(collapsed), **kwargs)
        hidden_states = mhc_post(attn_output, hidden_states, post, comb)
        post, comb, collapsed = self.ffn_hc(hidden_states)
        mlp_output = self.mlp(self.post_attention_layernorm(collapsed), input_ids=input_ids)
        return mhc_post(mlp_output, hidden_states, post, comb)


@dataclass
class DeepseekV4ModelOutput(MoeModelOutputWithPast):
    """Expose the HyperHead output used by Megatron MTP before the main final norm."""

    pre_norm_hidden_state: torch.Tensor | None = None


class DeepseekV4Model(HFDeepseekV4Model):
    """Stock model with the FSDPTurbo decoder-layer chain.

    ``context_parallel_attention_class`` is consumed by the generic CP
    installer; the model-specific attention implementation remains in
    ``context_parallel.py``.

    The parent ``__init__`` builds its own layer stack (which already ran
    ``post_init``), so after replacing the stack we re-run ``post_init`` to
    apply the official initialization to the local layer chain. Re-running
    ``post_init`` is idempotent for initialized modules.
    """

    context_parallel_attention_class = DeepseekV4Attention

    def __init__(self, config: DeepseekV4Config) -> None:
        """Build local decoders and the final norm before stock initialization."""
        super().__init__(config)
        self.layers = nn.ModuleList(
            [DeepseekV4DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = DeepseekV4RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_init()

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | dict[str, torch.Tensor] | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: DynamicCache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs: object,
    ) -> MoeModelOutputWithPast:
        """Use the inherited backbone unless MTP needs its pre-normalization output."""
        forward = (
            self._forward_with_mtp_hidden
            if getattr(self.config, "num_nextn_predict_layers", 0) or kwargs.get("cu_seqlens") is not None
            else super().forward
        )
        return forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

    @merge_with_config_defaults
    @capture_outputs
    def _forward_with_mtp_hidden(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | dict[str, torch.Tensor] | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: DynamicCache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs: object,
    ) -> DeepseekV4ModelOutput:
        """Keep the HF backbone path and return its pre-normalization MTP input."""
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if position_ids is None:
            past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = (torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen).unsqueeze(0)
        causal_mask = (
            None
            if kwargs.get("cu_seqlens") is not None
            else (
                next(iter(attention_mask.values()))
                if isinstance(attention_mask, dict)
                else create_sliding_window_causal_mask(
                    config=self.config,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    position_ids=position_ids,
                )
            )
        )
        hidden_states = inputs_embeds.unsqueeze(2).expand(-1, -1, self.config.hc_mult, -1).contiguous()
        position_embeddings = {
            name: self.rotary_emb(inputs_embeds, position_ids=position_ids, layer_type=name)
            for name in ("main", "compress")
        }
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                attention_mask=causal_mask,
                input_ids=input_ids,
                past_key_values=past_key_values,
                **kwargs,
            )
        pre_norm_hidden_state = self.hc_head(hidden_states)
        return DeepseekV4ModelOutput(  # pylint: disable=unexpected-keyword-arg
            last_hidden_state=self.norm(pre_norm_hidden_state),
            pre_norm_hidden_state=pre_norm_hidden_state,
            past_key_values=past_key_values,
        )

    def context_parallel_attention_forward(
        self,
        attention_module: nn.Module,
        hidden_states: torch.Tensor,
        position_embeddings: object,
        query_indices: torch.Tensor,
        cp_state: dict[str, object],
        group: object,
        gather_tensor: Callable[[torch.Tensor, object, int], torch.Tensor],
        kwargs: dict[str, object],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run the model-specific attention path using injected CP communication."""
        return deepseek_v4_cp_attention_forward(
            attention_module,
            hidden_states,
            position_embeddings,
            query_indices,
            cp_state,
            group,
            gather_tensor,
            kwargs,
        )


class DeepseekV4ForCausalLM(HFDeepseekV4ForCausalLM):
    """Causal-LM head over the FSDPTurbo model chain.

    Same construction as the stock class; the replaced model chain (see
    :class:`DeepseekV4Model`) is a drop-in for the parent's stack, so the
    inherited ``forward``/loss path (``ForCausalLMLoss``, router aux loss)
    applies unchanged.
    """

    def __init__(self, config: DeepseekV4Config) -> None:
        """Assemble the model without changing process-wide operator selections."""
        super().__init__(config)
        self.model = DeepseekV4Model(config)
        self.mtp = MultiTokenPredictionBlock(config, DeepseekV4DecoderLayer, DeepseekV4RMSNorm)
        self.post_init()

    @can_return_tuple
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: object | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        use_cache: bool | None = None,
        output_router_logits: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        indexer_loss_scale: float | None = None,
        loss_backward_scale: float = 1.0,
        **kwargs: object,
    ) -> MoeCausalLMOutputWithPast:
        """Keep the PR loss path when disabled; return separate LLM MTP objectives when enabled."""
        sfa_layout = kwargs.pop("sfa_layout", "BSND")
        actual_seq_len = kwargs.pop("actual_seq_len", None)
        if isinstance(sfa_layout, (list, tuple)) and len(sfa_layout) == 1:
            sfa_layout = sfa_layout[0]
        if sfa_layout not in ("BSND", "TND"):
            raise ValueError("sfa_layout must be BSND or TND")
        if sfa_layout == "TND":
            if input_ids is None or input_ids.ndim != 2 or input_ids.shape[0] != 1:
                raise ValueError("TND requires input_ids [1,total_tokens]")
            if actual_seq_len is None or actual_seq_len.dtype not in (torch.int32, torch.int64):
                raise ValueError("TND requires integer cumulative actual_seq_len")
            ends = actual_seq_len.reshape(-1).tolist()
            if not ends or ends[-1] != input_ids.numel() or any(b <= a for a, b in zip([0] + ends, ends)):
                raise ValueError("actual_seq_len must strictly increase to total_tokens")
            if use_cache or past_key_values is not None or inputs_embeds is not None:
                raise ValueError("TND requires input_ids without cache or inputs_embeds")
            if attention_mask is not None and (
                attention_mask.shape != input_ids.shape or not bool(attention_mask.eq(1).all())
            ):
                raise ValueError("TND input must be unpadded; use actual_seq_len for boundaries")
            if self.mtp.layers:
                raise NotImplementedError("TND MTP is not supported; set num_nextn_predict_layers=0")
            if getattr(self.model, "_fsdp_turbo_context_parallel", None) is not None:
                raise NotImplementedError("V4 TND context parallelism is not supported")
            if self.config.attention_dropout:
                raise ValueError("TND requires attention_dropout=0")
            expected = torch.cat(
                [torch.arange(b - a, device=input_ids.device) for a, b in zip([0] + ends, ends)]
            ).unsqueeze(0)
            if position_ids is not None and not torch.equal(position_ids, expected):
                raise ValueError("TND position_ids must restart at zero in every document")
            position_ids = expected
            kwargs["cu_seqlens"] = torch.tensor([0] + ends, dtype=torch.int32, device=input_ids.device)
            attention_mask = None
            if labels is not None:
                labels = labels.clone()
                labels[:, ends[:-1]] = -100
        elif actual_seq_len is not None:
            raise ValueError("actual_seq_len requires sfa_layout=TND")
        if (
            not self.mtp.layers
            and not getattr(self.config, "indexer_loss_coeff", 0.0)
            and getattr(self.config, "ops", {}).get("lightning_indexer_v2", "eager") != "ascendc"
        ):
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_router_logits=output_router_logits,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )
        fused_loss_context = None
        fused_loss_enabled = (
            getattr(self.config, "ops", {}).get("lightning_indexer_v2", "eager") == "ascendc"
            and getattr(self.config, "use_sparse_flash_attn", False)
            and getattr(self.config, "indexer_loss_coeff", 0.0)
        )
        if self.training and torch.is_grad_enabled() and labels is not None and fused_loss_enabled:
            reference = input_ids if input_ids is not None else inputs_embeds
            if reference.device.type == "npu":
                coeff = self.config.indexer_loss_coeff
                scale = loss_backward_scale if indexer_loss_scale is None else indexer_loss_scale
                fused_loss_context = AttentionIndexerLoss(
                    torch.zeros((), device=reference.device, dtype=torch.float32),
                    coeff * scale,
                    coeff / self.config.num_hidden_layers,
                )
                kwargs["attention_indexer_loss"] = fused_loss_context
        with collect_indexer_losses() as indexer_losses:
            outputs = self._forward_with_mtp(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_router_logits=output_router_logits,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )
        if outputs.loss is not None and getattr(outputs, "mtp_loss", None):
            mtp_loss = self.mtp.mtp_loss_scaling_factor * torch.stack(outputs.mtp_loss).mean()
            outputs.loss = MTPLossAutoScaler.apply(outputs.loss, mtp_loss, loss_backward_scale)
            outputs.mtp_loss = [value.detach() for value in outputs.mtp_loss]
        if outputs.loss is not None and indexer_losses:
            auxiliary = torch.stack(indexer_losses).sum()
            # Megatron's tracker averages over all backbone layers, including non-CSA layers.
            outputs.indexer_loss = auxiliary.detach() / self.config.num_hidden_layers
            if indexer_loss_scale is None:
                # Each KL term is already a token mean; only accumulation scaling remains.
                outputs.loss = IndexerLossAutoScaler.apply(outputs.loss, auxiliary, loss_backward_scale)
            else:
                outputs.loss = IndexerLossAutoScaler.apply(outputs.loss, auxiliary, indexer_loss_scale)
        if outputs.loss is not None and fused_loss_context is not None:
            if indexer_losses:
                fused_loss_context.metric.add_(outputs.indexer_loss)
            # This shared buffer is populated by backward before the trainer logs it.
            outputs.indexer_loss = fused_loss_context.metric.detach()
        return outputs

    def _forward_with_mtp(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: object | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        use_cache: bool | None = None,
        output_router_logits: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: object,
    ) -> MoeCausalLMOutputWithPast:
        """Keep the PR loss path when disabled; return separate LLM MTP objectives when enabled."""
        if not self.mtp.layers:
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_router_logits=output_router_logits,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )
        if input_ids is None or use_cache or past_key_values is not None:
            raise ValueError("MTP training requires input_ids and no KV cache.")
        output_router_logits = (
            self.config.output_router_logits if output_router_logits is None else output_router_logits
        )
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_router_logits=output_router_logits,
            **kwargs,
        )
        hidden = outputs.last_hidden_state
        selection = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden[:, selection])
        loss = None if labels is None else self.loss_function(logits, labels, self.vocab_size, **kwargs)
        aux_loss = None
        if output_router_logits:
            aux_loss = load_balancing_loss_func(
                outputs.router_logits, self.num_experts, self.num_experts_per_tok, attention_mask
            )
            if labels is not None:
                loss = loss + self.router_aux_loss_coef * aux_loss.to(loss.device)
        mtp_outputs = MTPCausalLMOutputWithPast()
        if self.mtp.layers:
            cp_group = self.mtp.cp_group
            uses_cp = cp_group is not None and torch.distributed.get_world_size(cp_group) > 1
            if position_ids is None:
                start = torch.distributed.get_rank(cp_group) * hidden.shape[1] if uses_cp else 0
                position_ids = torch.arange(start, start + hidden.shape[1], device=hidden.device).unsqueeze(0)
            # The PR CP installer prepares global masks from local 2D inputs.
            mask = attention_mask
            if not uses_cp:
                mask = (
                    next(iter(attention_mask.values()))
                    if isinstance(attention_mask, dict)
                    else create_sliding_window_causal_mask(
                        config=self.config,
                        inputs_embeds=hidden,
                        attention_mask=attention_mask,
                        past_key_values=None,
                        position_ids=position_ids,
                    )
                )
            mtp_outputs = self.mtp(
                hidden_states=outputs.pre_norm_hidden_state,
                input_ids=input_ids,
                labels=labels,
                attention_mask=mask,
                position_ids=position_ids,
                embed_tokens=self.model.embed_tokens,
                rotary_emb=self.model.rotary_emb,
                output_layer=self.lm_head,
                loss_function=self.loss_function,
                **kwargs,
            )
        # Pylint's isolated environment cannot resolve the inherited Transformers dataclass fields.
        return MTPCausalLMOutputWithPast(  # pylint: disable=unexpected-keyword-arg
            loss=loss,
            logits=logits,
            aux_loss=aux_loss,
            mtp_loss=mtp_outputs.mtp_loss,
            mtp_logits=mtp_outputs.mtp_logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )


__all__ = [
    "DeepseekV4Attention",
    "DeepseekV4Indexer",
    "DeepseekV4Config",
    "DeepseekV4DecoderLayer",
    "DeepseekV4Experts",
    "DeepseekV4ForCausalLM",
    "DeepseekV4Model",
    "DeepseekV4SparseMoeBlock",
]
