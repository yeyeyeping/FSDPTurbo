# Portions Copyright 2026 Poolside and the HuggingFace Inc. team. All rights reserved.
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
"""MiniMax routed experts, router, and sparse MoE block."""

import torch
import torch.nn.functional as F
from torch import nn
from transformers.integrations import use_experts_implementation

from fsdp_turbo.ops.clipped_swiglu import clipped_swiglu
from fsdp_turbo.ops.moe import grouped_matmul, permute, unpermute

from .configuration_minimax_m3_1_flash import MiniMaxM31FlashTextConfig
from .layers import MiniMaxM31FlashDenseMLP


@use_experts_implementation
class MiniMaxM31FlashExperts(nn.Module):
    """Collection of expert weights stored as 3D tensors."""

    def __init__(self, config: MiniMaxM31FlashTextConfig):
        super().__init__()
        self.num_experts = config.num_local_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.limit = config.swiglu_limit
        # FSDPTurbo's EP experts_forward reads `limit` and `alpha`; without `alpha` it silently falls back to
        # a plain clamped SwiGLU instead of MiniMax's clipped SwiGLU.
        self.alpha = config.swiglu_alpha
        self.swiglu_alpha = config.swiglu_alpha
        self.swiglu_limit = config.swiglu_limit

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        use_eager = hidden_states.device.type == "cpu"
        permuted_hidden_states, row_ids_map = permute(
            hidden_states,
            top_k_index.to(torch.int32),
            use_eager=use_eager,
        )
        tokens_per_expert = torch.histc(top_k_index, bins=self.num_experts, min=0, max=self.num_experts)
        intermediate_hidden_states = grouped_matmul(
            permuted_hidden_states,
            tokens_per_expert,
            self.gate_up_proj,
            use_eager=use_eager,
        )
        intermediate_activations = self._apply_gate(intermediate_hidden_states)
        output = grouped_matmul(
            intermediate_activations,
            tokens_per_expert,
            self.down_proj,
            use_eager=use_eager,
        )
        return unpermute(
            output,
            row_ids_map,
            probs=top_k_weights,
            use_eager=use_eager,
        )

    def _apply_gate(self, gate_up: torch.Tensor) -> torch.Tensor:
        return clipped_swiglu(
            gate_up,
            self.swiglu_limit,
            dim=-1,
            alpha=self.swiglu_alpha,
            bias=1.0,
        )


class MiniMaxM31FlashTopKRouter(nn.Module):
    def __init__(self, config: MiniMaxM31FlashTextConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_local_experts
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim))
        self.register_buffer("e_score_correction_bias", torch.zeros(config.num_local_experts))

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states.to(self.weight.dtype), self.weight)
        # Sigmoid scoring (not softmax), as in M2.
        routing_weights = F.sigmoid(router_logits.float())
        scores_for_choice = routing_weights + self.e_score_correction_bias
        _, top_k_index = torch.topk(scores_for_choice, self.top_k, dim=-1, sorted=False)
        top_k_weights = routing_weights.gather(1, top_k_index)
        top_k_weights /= top_k_weights.sum(dim=-1, keepdim=True)
        return router_logits, top_k_weights, top_k_index


class MiniMaxM31FlashSparseMoeBlock(nn.Module):
    def __init__(self, config: MiniMaxM31FlashTextConfig):
        super().__init__()
        self.gate = MiniMaxM31FlashTopKRouter(config)
        self.experts = MiniMaxM31FlashExperts(config)
        self.routed_scaling_factor = config.routed_scaling_factor
        self.shared_experts = MiniMaxM31FlashDenseMLP(config, intermediate_size=config.shared_intermediate_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        shared_output = self.shared_experts(hidden_states)

        _, routing_weights, selected_experts = self.gate(hidden_states)
        # The router computes in float32, but the experts are an FSDP unit that casts floating inputs to the compute
        # dtype only on the original forward, not when the enclosing block is recomputed. Cast here, inside the
        # recomputed region, so both passes see the same dtype (otherwise activation checkpointing fails with a
        # saved-tensor metadata mismatch, and unpermute would up-cast the whole permuted activation to float32).
        routing_weights = routing_weights.to(hidden_states.dtype)
        hidden_states = self.experts(hidden_states, selected_experts, routing_weights)
        # Additional scaling
        hidden_states = hidden_states * self.routed_scaling_factor
        hidden_states = hidden_states + shared_output

        hidden_states = hidden_states.reshape(batch_size, sequence_length, hidden_dim)
        return hidden_states


__all__ = [
    "MiniMaxM31FlashExperts",
    "MiniMaxM31FlashSparseMoeBlock",
    "MiniMaxM31FlashTopKRouter",
]
