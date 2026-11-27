# Copyright 2026 Huawei Technologies Co., Ltd.
# Copyright 2026 Antgroup and The HuggingFace Inc. team. All rights reserved.
# Adapted from MindSpeed-LLM, Apache-2.0.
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

"""Multi-token prediction structure with an explicitly supplied CP group."""

from __future__ import annotations
from collections.abc import Callable
from dataclasses import dataclass
from copy import copy
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from transformers.cache_utils import Cache
from transformers.modeling_outputs import MoeCausalLMOutputWithPast
from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4Attention

from .context_parallel import deepseek_v4_cp_attention_forward


@dataclass
class MTPCausalLMOutputWithPast(MoeCausalLMOutputWithPast):
    """Main objective and the separate MTP objectives consumed by the trainer."""

    mtp_loss: list[torch.Tensor] | None = None
    mtp_logits: list[torch.Tensor] | None = None
    indexer_loss: torch.Tensor | None = None


class MTPLossAutoScaler(torch.autograd.Function):
    """Preserve the main loss value and inject an explicitly scaled auxiliary gradient.

    The caller supplies the main backward scale, including gradient accumulation.
    Keeping it on the autograd context avoids mutable process-global loss scales.
    """

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        output: torch.Tensor,
        auxiliary_loss: torch.Tensor,
        backward_scale: float,
    ) -> torch.Tensor:
        """Return the main value without adding the auxiliary scalar to it."""
        ctx.save_for_backward(auxiliary_loss)
        ctx.backward_scale = backward_scale
        return output

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        """Propagate the main gradient and trigger the auxiliary backward once."""
        (auxiliary_loss,) = ctx.saved_tensors
        return grad_output, torch.ones_like(auxiliary_loss) * ctx.backward_scale, None


def roll_tensor(
    tensor: torch.Tensor,
    shifts: int = -1,
    dims: int = -1,
    fill_value: int = 0,
    cp_group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Shift targets and exchange CP boundaries, filling the final global token."""
    if shifts != -1:
        raise ValueError("MTP boundary exchange supports a one-token left shift")
    rolled = torch.roll(tensor, shifts=shifts, dims=dims)
    if cp_group is not None and dist.get_world_size(cp_group) > 1:
        cp_rank = dist.get_rank(cp_group)
        ranks = dist.get_process_group_ranks(cp_group)
        first = tensor.select(dims, 0).contiguous()
        received = torch.empty_like(first)
        operations = []
        if cp_rank > 0:
            operations.append(dist.P2POp(dist.isend, first, ranks[cp_rank - 1], group=cp_group))
        if cp_rank < len(ranks) - 1:
            operations.append(dist.P2POp(dist.irecv, received, ranks[cp_rank + 1], group=cp_group))
        if operations:
            for request in dist.batch_isend_irecv(operations):
                request.wait()
        if cp_rank < len(ranks) - 1:
            rolled.select(dims, -1).copy_(received)
            return rolled
    rolled.select(dims, -1).fill_(fill_value)
    return rolled


class MultiTokenPredictionLayer(nn.Module):
    """A V4 decoder followed by its own HyperHead stream collapse."""

    def __init__(self, config: DeepseekV4Config, layer_idx: int, layer_cls: type[nn.Module]) -> None:
        super().__init__()
        # LLM uses sliding attention and regular MoE beyond the backbone schedule.
        # Extend a private config because native HF constructors index these lists.
        layer_config = copy(config)
        missing = layer_idx + 1 - len(config.layer_types)
        layer_config.layer_types = list(config.layer_types) + ["sliding_attention"] * max(0, missing)
        missing = layer_idx + 1 - len(config.mlp_layer_types)
        layer_config.mlp_layer_types = list(config.mlp_layer_types) + ["moe"] * max(0, missing)
        self.layer = layer_cls(layer_config, layer_idx)
        self.hc_mult = config.hc_mult
        self.hc_eps = config.hc_eps
        self.norm_eps = config.hc_eps
        self.hc_head_fn = nn.Parameter(torch.empty(config.hc_mult, config.hc_mult * config.hidden_size))
        self.hc_head_base = nn.Parameter(torch.zeros(config.hc_mult))
        self.hc_head_scale = nn.Parameter(torch.ones(1))
        nn.init.normal_(self.hc_head_fn, std=config.initializer_range)

    def forward(self, hidden_states: torch.Tensor, **kwargs: torch.Tensor) -> torch.Tensor:
        """Expand HC streams, run the local decoder, and collapse with learned weights."""
        streams = hidden_states.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        streams = self.layer(streams, **kwargs)
        flat = streams.flatten(2).float()
        inverse_rms = torch.rsqrt(flat.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(flat, self.hc_head_fn.float()) * inverse_rms
        pre = torch.sigmoid(mixes * self.hc_head_scale.float() + self.hc_head_base.float()) + self.hc_eps
        return (pre.unsqueeze(-1) * streams).sum(2).to(streams.dtype)


class MultiTokenPredictionBlock(nn.Module):
    """LLM MTP projection, layer numbering, target shifts, and shared output head."""

    # Use the same external CP installer as the PR backbone. It owns group
    # binding, global positions and attention communication for the MTP layers.
    @property
    def context_parallel_attention_class(self) -> type[nn.Module] | None:
        """Expose CP attention only when prediction layers are instantiated."""
        return DeepseekV4Attention if self.layers else None

    context_parallel_attention_forward = staticmethod(deepseek_v4_cp_attention_forward)

    @property
    def cp_group(self) -> dist.ProcessGroup | None:
        """Read the group installed by the existing PR context-parallel owner."""
        return getattr(self, "_fsdp_turbo_context_parallel", (None, None))[1]

    def __init__(self, config: DeepseekV4Config, layer_cls: type[nn.Module], norm_cls: type[nn.Module]) -> None:
        super().__init__()
        self.config = config
        self.mtp_start_layer_idx = config.num_hidden_layers
        self.mtp_loss_scaling_factor = getattr(config, 'mtp_loss_scaling_factor', 0.1)
        self.layers = nn.ModuleDict(
            {
                str(config.num_hidden_layers + index): MultiTokenPredictionLayer(
                    config, config.num_hidden_layers + index, layer_cls
                )
                for index in range(getattr(config, 'num_nextn_predict_layers', 0))
            }
        )
        if self.layers:
            self.enorm = norm_cls(config.hidden_size, eps=config.rms_norm_eps)
            self.hnorm = norm_cls(config.hidden_size, eps=config.rms_norm_eps)
            self.e_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
            self.h_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
            self.final_layernorm = norm_cls(config.hidden_size, eps=config.rms_norm_eps)
            # Keep the existing one-layer checkpoint names; deeper predictors own their weights.
            self.additional_projections = nn.ModuleDict(
                {
                    layer_id: nn.ModuleDict(
                        {
                            "enorm": norm_cls(config.hidden_size, eps=config.rms_norm_eps),
                            "hnorm": norm_cls(config.hidden_size, eps=config.rms_norm_eps),
                            "e_proj": nn.Linear(config.hidden_size, config.hidden_size, bias=False),
                            "h_proj": nn.Linear(config.hidden_size, config.hidden_size, bias=False),
                            "final_layernorm": norm_cls(config.hidden_size, eps=config.rms_norm_eps),
                        }
                    )
                    for layer_id in list(self.layers)[1:]
                }
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool = False,
        position_embeddings: dict[str, tuple[torch.Tensor, torch.Tensor]]
        | tuple[torch.Tensor, torch.Tensor]
        | None = None,
        embed_tokens: nn.Module | None = None,
        rotary_emb: nn.Module | None = None,
        output_layer: nn.Module | None = None,
        loss_function: Callable | None = None,
        layer_type: str = 'main',
        loss_ctx: Callable | None = None,
        **kwargs: torch.Tensor,
    ) -> MTPCausalLMOutputWithPast:
        """Return separate MTP losses; the training owner applies their configured weight."""
        if not self.layers:
            return MTPCausalLMOutputWithPast()
        if use_cache or past_key_values is not None:
            raise ValueError("The migrated MTP path supports training without KV cache")
        if position_embeddings is None:
            position_embeddings = {
                name: rotary_emb(hidden_states, position_ids=position_ids, layer_type=name)
                for name in ("main", "compress")
            }
        # HF labels are unshifted; Megatron pretraining receives next-token labels.
        if labels is not None:
            labels = roll_tensor(labels, fill_value=-100, cp_group=self.cp_group)
        all_logits, all_losses = [], []
        for layer_id, layer in self.layers.items():
            input_ids = roll_tensor(input_ids, cp_group=self.cp_group)
            embeddings = embed_tokens(input_ids)
            projection = self if int(layer_id) == self.mtp_start_layer_idx else self.additional_projections[layer_id]
            hidden_states = projection.e_proj(projection.enorm(embeddings)) + projection.h_proj(
                projection.hnorm(hidden_states)
            )
            hidden_states = layer(
                hidden_states,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            head_output = output_layer(projection.final_layernorm(hidden_states))
            logits = head_output[0] if isinstance(head_output, tuple) else head_output
            all_logits.append(logits)
            if labels is not None:
                labels = roll_tensor(labels, fill_value=-100, cp_group=self.cp_group)
                token_count = labels.ne(-100).sum()
                numerator = F.cross_entropy(
                    logits.float().reshape(-1, self.config.vocab_size),
                    labels.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                cp_size = 1
                if self.cp_group is not None:
                    cp_size = dist.get_world_size(self.cp_group)
                    dist.all_reduce(token_count, group=self.cp_group)
                # CP gradient averaging needs the local contribution scaled by the group size.
                all_losses.append(numerator * cp_size / token_count.clamp_min(1))
        return MTPCausalLMOutputWithPast(mtp_loss=all_losses or None, mtp_logits=all_logits)
