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

"""Portable sparse Lightning Indexer KL gradient reference."""

import torch

from fsdp_turbo.ops.registry import register_op


@register_op("sparse_lightning_indexer_kl_loss_grad", "eager")
def sparse_lightning_indexer_kl_loss_grad_eager(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    indices: torch.Tensor,
    teacher: torch.Tensor,
    *,
    compress_ratio: int = 4,
    residual: int = 0,
    layout: str = "BSND",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiate raw-teacher cross entropy, preserving its attention mass."""
    del compress_ratio, residual, layout
    indices = indices.squeeze(2) if indices.ndim == 4 else indices
    teacher = teacher.squeeze(2) if teacher.ndim == 4 else teacher
    with torch.enable_grad():
        local_query, local_key, local_weights = tuple(
            tensor.detach().requires_grad_() for tensor in (query, key, weights)
        )
        batch = torch.arange(query.shape[0], device=query.device).view(-1, 1, 1)
        selected = local_key[batch, indices.clamp_min(0).long()]
        scores = torch.einsum("bshd,bskd->bshk", local_query.float(), selected.float()).relu()
        scores = (scores * local_weights.float().unsqueeze(-1)).sum(2)
        valid = indices >= 0
        scores = scores.masked_fill(~valid, -torch.inf)
        scores = torch.where(valid.any(-1, keepdim=True), scores, torch.zeros_like(scores))
        log_probs = scores.log_softmax(-1)
        objective = -(teacher.detach() * log_probs.masked_fill(~valid, 0)).sum()
        gradients = torch.autograd.grad(objective, (local_query, local_key, local_weights))
    return *gradients, log_probs.detach().exp()
