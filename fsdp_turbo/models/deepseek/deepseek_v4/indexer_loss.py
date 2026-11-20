# Copyright (c) 2026, HUAWEI CORPORATION. All rights reserved.
#
# Portions of this file are derived from the DeepSeek Sparse Attention
# indexer-loss implementation in megatron-glm5.2 (Copyright (c) 2025,
# NVIDIA CORPORATION. All rights reserved., Apache-2.0,
# https://github.com/mindlab-research/megatron-glm5.2), adapted for
# FSDP2 training in MindSpeed-LLM.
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

"""Per-model indexer KL objective, scaled through the final model loss."""

from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Iterator

import torch
import torch.nn.functional as F


_indexer_losses: ContextVar[list[torch.Tensor] | None] = ContextVar("deepseek_v4_indexer_losses", default=None)


@contextmanager
def collect_indexer_losses() -> Iterator[list[torch.Tensor]]:
    """Collect this forward's KL terms without leaking across microbatches.

    PR recomputation is non-reentrant. Its backward recompute runs outside
    this context; the original forward's KL graph already participates in loss.
    """
    losses: list[torch.Tensor] = []
    token = _indexer_losses.set(losses)
    try:
        yield losses
    finally:
        _indexer_losses.reset(token)


def attach_indexer_loss(output: torch.Tensor, loss: torch.Tensor) -> torch.Tensor:
    """Record a KL term for the causal-LM loss without changing attention values.

    Recompute outside the owning forward must not inject a second auxiliary
    backward path. Standalone callers can use collect_indexer_losses explicitly.
    """
    losses = _indexer_losses.get()
    if losses is not None:
        losses.append(loss)
    return output


class IndexerLossAutoScaler(torch.autograd.Function):
    """Attach the LLM KL gradient with a scale supplied by the training owner.

    The KL term is already a token mean. Megatron's non-per-token-loss schedule
    supplies only the main backward scale divided by the microbatch count.
    """

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx, output: torch.Tensor, loss: torch.Tensor, scale: float
    ) -> torch.Tensor:
        """Preserve the displayed loss and retain the auxiliary gradient scale."""
        ctx.save_for_backward(loss)
        ctx.scale = scale
        return output

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        """Apply the LLM auxiliary scale once, regardless of upstream loss scaling."""
        (loss,) = ctx.saved_tensors
        return grad_output, torch.ones_like(loss) * ctx.scale, None


@torch.no_grad()
def _selected_attention_teacher(
    query,
    key,
    indices,
    positions,
    softmax_scale,
    sparse_loss,
    pg_group,
    compress_ratio,
    raw_key,
    raw_attention_mask,
    sinks,
    sliding_window,
):
    batch, heads, length, _ = query.shape
    key_length = key.shape[2]
    key = key.float().repeat_interleave(heads // key.shape[1], dim=1)
    valid = (indices >= 0) & (indices < key_length)
    valid &= indices < ((positions + 1) // compress_ratio).unsqueeze(-1)
    safe_indices = indices.clamp(0, key_length - 1).long()
    result, masses = [], []
    total_heads = heads * (torch.distributed.get_world_size(pg_group) if pg_group is not None else 1)
    if raw_key is not None:
        raw_key = raw_key.float().repeat_interleave(heads // raw_key.shape[1], dim=1)
    # Bound the detached teacher's temporary [B,H,Q,K] attention storage.
    for start in range(0, length, 128):
        stop = min(start + 128, length)
        chunk_query = query[:, :, start:stop].float()
        logits = torch.matmul(chunk_query, key.transpose(-1, -2)) * softmax_scale
        selected = safe_indices[:, start:stop]
        selected_valid = valid[:, start:stop]
        counts = torch.zeros((batch, stop - start, key_length), dtype=torch.int32, device=query.device)
        counts.scatter_add_(-1, selected, selected_valid.int())
        visible = torch.arange(key_length, device=query.device) < (
            (positions[:, start:stop] + 1) // compress_ratio
        ).unsqueeze(-1)
        allowed = visible & (counts > 0) if sparse_loss else visible
        logits = logits.masked_fill(~allowed.unsqueeze(1), -torch.inf)
        denominator = logits.logsumexp(-1, keepdim=True)
        if raw_key is not None:
            raw_logits = torch.matmul(chunk_query, raw_key.transpose(-1, -2)) * softmax_scale
            distance = positions[:, start:stop, None] - torch.arange(raw_key.shape[2], device=query.device)
            raw_allowed = distance >= 0
            if sliding_window is not None:
                raw_allowed &= distance < sliding_window
            raw_logits = raw_logits.masked_fill(~raw_allowed.unsqueeze(1), -torch.inf)
            if raw_attention_mask is not None:
                mask = raw_attention_mask[..., start:stop, : raw_key.shape[2]]
                raw_logits = (
                    raw_logits.masked_fill(~mask, -torch.inf) if mask.dtype == torch.bool else raw_logits + mask.float()
                )
            denominator = torch.logaddexp(denominator, raw_logits.logsumexp(-1, keepdim=True))
            if sinks is not None:
                denominator = torch.logaddexp(denominator, sinks.float().view(1, -1, 1, 1))
        denominator = torch.where(torch.isfinite(denominator), denominator, torch.zeros_like(denominator))
        probabilities = (logits - denominator).exp().sum(1)
        if pg_group is not None:
            torch.distributed.all_reduce(probabilities, group=pg_group)
        masses.append(
            probabilities.sum(-1) / total_heads if raw_key is not None else torch.ones_like(probabilities[..., 0])
        )
        probabilities = F.normalize(probabilities, p=1, dim=-1)
        result.append(probabilities.gather(-1, selected).masked_fill(~selected_valid, 0.0))
    return torch.cat(result, dim=1), valid, torch.cat(masses, dim=1)


def compute_dsa_indexer_loss(
    index_scores: torch.Tensor,
    topk_indices: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    softmax_scale: float,
    loss_coeff: float,
    sparse_loss: bool,
    pg_group: torch.distributed.ProcessGroup | None,
    compress_ratio: int = 1,
    position_ids: torch.Tensor | None = None,
    *,
    raw_key: torch.Tensor | None = None,
    raw_attention_mask: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    sliding_window: int | None = None,
) -> torch.Tensor:
    """Return the Megatron V4 KL token mean, multiplied by the configured coefficient.

    Query/key use BHSD; scores and indices use BSK. With raw_key, the detached
    teacher uses the joint sliding/compressed attention denominator, including
    sinks, as the fused LLM path does. Otherwise it matches compressed-only eager
    supervision. Empty causal rows contribute zero but remain in the token count.
    The caller applies accumulation scaling once; no global-token divisor follows.
    """
    if not key.shape[2] or not index_scores.shape[-1]:
        return index_scores.sum() * 0.0
    positions = torch.arange(query.shape[2], device=query.device).unsqueeze(0) if position_ids is None else position_ids
    teacher, valid, mass = _selected_attention_teacher(
        query,
        key,
        topk_indices,
        positions,
        softmax_scale,
        sparse_loss,
        pg_group,
        compress_ratio,
        raw_key,
        raw_attention_mask,
        sinks,
        sliding_window,
    )
    selected_scores = index_scores
    if index_scores.shape[-1] != topk_indices.shape[-1]:
        selected_scores = index_scores.gather(-1, topk_indices.clamp(0, key.shape[2] - 1).long())
    selected_scores = selected_scores.masked_fill(~valid, -torch.inf)
    has_score = valid.any(-1, keepdim=True)
    selected_scores = torch.where(has_score, selected_scores, torch.zeros_like(selected_scores))
    prediction = F.softmax(selected_scores, dim=-1, dtype=torch.float32)
    eps = 1e-9
    normalized = teacher / (teacher.sum(-1, keepdim=True) + eps)
    kl = (normalized.clamp_min(eps).log() - (prediction + eps).log()) * teacher
    per_token = kl.sum(-1)
    # LLM logs normalized KL; its fused backward retains the compressed attention mass.
    per_token = per_token * mass + (per_token * (1.0 - mass)).detach()
    return per_token.mean() * loss_coeff
