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

"""FSDPTurbo modeling for GLM-5.2 (transformers ``glm_moe_dsa``).

All acceleration is implemented by subclassing the stock ``transformers``
``glm_moe_dsa`` classes and overriding ``__init__``/``forward`` — no
runtime patching.  Fused kernels are reached exclusively through the
``fsdp_turbo.ops`` dispatch registry (this module never imports
``torch_npu`` directly); every op has an eager PyTorch fallback, so the
whole model also runs on CPU.  Local subclasses keep the stock names (the
imported stock classes are aliased as ``HFxxx``).

GLM-5.2 architecture: MLA attention (compressed KV) + a DSA sparse-attention
indexer with cross-layer top-k sharing + DeepSeek-style sigmoid-routing MoE
with one shared expert.  Overrides, by concern:

  - Glm52RMSNorm: fused RMSNorm (``npu_rms_norm``) on NPU
  - Glm52Indexer: split build/select so the indexer KL loss can keep
    gradients; top-k selection via the ``lightning_indexer_topk`` operator
  - Glm52Attention: interleaved RoPE via the ``rope`` operator, MLA-absorbed
    sparse attention via the ``sparse_flash_attention`` operator (eager
    expanded-attention fallback), the fused indexer KL loss attached with an
    autograd autoscaler, and native Ulysses context-parallel support (the
    indexer runs on the all-gathered sequence, attention exchanges
    heads/sequence with all-to-all)
  - Glm52Experts: fused MoE pipeline (permute → grouped_matmul → swiglu →
    grouped_matmul → unpermute); the expert-parallel dispatcher replaces
    this forward under EP
  - Glm52ForCausalLM: sequence-chunked LM loss (chunkloss) with CP-aware
    label alignment and normalization
"""

import logging

import torch
import torch.distributed as dist
from torch import nn

from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import (
    GlmMoeDsaAttention as HFGlmMoeDsaAttention,
    GlmMoeDsaDecoderLayer as HFGlmMoeDsaDecoderLayer,
    GlmMoeDsaExperts as HFGlmMoeDsaExperts,
    GlmMoeDsaForCausalLM as HFGlmMoeDsaForCausalLM,
    GlmMoeDsaIndexer as HFGlmMoeDsaIndexer,
    GlmMoeDsaMLP,
    GlmMoeDsaMoE as HFGlmMoeDsaMoE,
    GlmMoeDsaModel as HFGlmMoeDsaModel,
    GlmMoeDsaPreTrainedModel,
    GlmMoeDsaRMSNorm as HFGlmMoeDsaRMSNorm,
    GlmMoeDsaRotaryEmbedding,
    GlmMoeDsaTopkRouter,
    eager_attention_forward,
)

from fsdp_turbo.distributed.context_parallel.batch import split_tensor_to_cp_group
from fsdp_turbo.distributed.context_parallel.kv_allgather.utils import (
    gather_kv_axis_and_reorder,
    interleave_macro_blocks,
    regroup_macro_blocks,
)
from fsdp_turbo.distributed.context_parallel.loss import cp_all_reduce_forward_backward
from fsdp_turbo.distributed.context_parallel.ulysses.utils import (
    get_ulysses_context,
    ulysses_all_to_all,
)
from fsdp_turbo.distributed.parallel_state import get_parallel_state
from fsdp_turbo.memory.chunk_loss.chunk_loss import calculate_lm_loss, chunk_loss
from fsdp_turbo.ops.lightning_indexer import lightning_indexer_kl_loss, lightning_indexer_topk
from fsdp_turbo.ops.sparse_flash_attention import sparse_flash_attention
from fsdp_turbo.ops.moe import grouped_matmul, permute, swiglu, unpermute
from fsdp_turbo.ops.rms_norm import rms_norm
from fsdp_turbo.ops.rope import rope
from fsdp_turbo.utils.model import split_kv_b_proj_weight

logger = logging.getLogger(__name__)


class IndexerLossAutoScaler(torch.autograd.Function):
    """Attach the indexer loss to an attention output without changing its value."""

    @staticmethod
    def forward(ctx, output: torch.Tensor, indexer_loss: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(indexer_loss)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (indexer_loss,) = ctx.saved_tensors
        return grad_output, torch.ones_like(indexer_loss)


_indexer_loss_tracker = {"value": None, "count": 0}


def _track_indexer_loss(loss: torch.Tensor) -> None:
    """Accumulate the detached indexer loss for step-level logging."""
    tracker = _indexer_loss_tracker
    if tracker["value"] is None or tracker["value"].device != loss.device:
        # 1-element accumulator: aclnnInplaceAdd rejects 0-dim tensors on NPU.
        tracker["value"] = torch.zeros(1, dtype=torch.float32, device=loss.device)
        tracker["count"] = 0
    tracker["value"] += loss.detach().float()
    tracker["count"] += 1


def pop_indexer_loss_mean() -> float | None:
    """Return and reset the mean indexer loss accumulated by ``_track_indexer_loss``."""
    tracker = _indexer_loss_tracker
    if tracker["value"] is None or tracker["count"] == 0:
        return None
    mean_loss = tracker["value"].item() / tracker["count"]
    tracker["value"] = None
    tracker["count"] = 0
    return mean_loss


def _rotate_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Interleaved RoPE on [B, S, H, D] with half-width cos/sin, in plain torch.

    The rotated even/odd lanes are concatenated (de-interleaved layout); q and
    k share the layout, so dot products are unchanged — matching the stock
    ``apply_rotary_pos_emb_interleave`` formulation.
    """
    cos_half = cos[..., : cos.shape[-1] // 2].unsqueeze(-2)
    sin_half = sin[..., : sin.shape[-1] // 2].unsqueeze(-2)
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    return torch.cat([x_even * cos_half - x_odd * sin_half, x_odd * cos_half + x_even * sin_half], dim=-1)


def apply_glm52_interleaved_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Interleaved RoPE on [B, S, H, D]; the fused NPU path keeps the eager
    lane layout.

    The fused formulation de-interleaves the adjacent even/odd pairs into
    concatenated halves and rotates them in "half" mode,
    so the fused output is lane-identical to ``_rotate_interleaved`` (both put
    the rotated even lanes first, then the rotated odd lanes — q/k share the
    layout, so attention scores are unchanged).
    """
    if x.device.type != "npu":
        return _rotate_interleaved(x, cos, sin)
    half = cos.shape[-1] // 2
    half_cos = cos[..., :half].unsqueeze(-2)
    half_sin = sin[..., :half].unsqueeze(-2)
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    return rope(torch.cat([x_even, x_odd], dim=-1), half_cos, half_sin, interleaved=False)


def gather_sequence(tensor: torch.Tensor, group: dist.ProcessGroup, dim: int = 1) -> torch.Tensor:
    """All-gather a sequence-sharded tensor along ``dim`` (autograd-aware)."""
    from fsdp_turbo.distributed.context_parallel.kv_allgather.utils import kv_allgather

    return kv_allgather(tensor, group, gather_dim=dim)


def current_ulysses_context() -> tuple[dist.ProcessGroup | None, int, int]:
    """Ulysses context; ``(None, 0, 1)`` outside an initialized process group.

    The parallel-state singleton requires a real accelerator mesh, so bare
    CPU runs (unit tests) must not construct it; without a process group
    context parallelism is simply off.
    """
    if not (dist.is_available() and dist.is_initialized()):
        return None, 0, 1
    return get_ulysses_context()


def current_kvallgather_context() -> tuple[dist.ProcessGroup | None, int, int]:
    """KV-AllGather context; ``(None, 0, 1)`` when it is disabled."""
    if not (dist.is_available() and dist.is_initialized()):
        return None, 0, 1
    parallel_state = get_parallel_state()
    if parallel_state.is_group_enable("kvallgather"):
        return (
            parallel_state.get_kvallgather_group(),
            parallel_state.get_kvallgather_rank(),
            parallel_state.get_kvallgather_group_size(),
        )
    return None, 0, 1


def current_cp_group() -> dist.ProcessGroup | None:
    """The context-parallel process group, or ``None`` when CP is off."""
    if not (dist.is_available() and dist.is_initialized()):
        return None
    parallel_state = get_parallel_state()
    if parallel_state.is_group_enable("cp"):
        return parallel_state.get_cp_group()
    return None


class Glm52RMSNorm(HFGlmMoeDsaRMSNorm):
    """RMSNorm on the fused ``npu_rms_norm`` kernel (NPU), stock math otherwise."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.device.type != "npu":
            return super().forward(hidden_states)
        return rms_norm(hidden_states, self.weight, self.variance_epsilon).type_as(hidden_states)


class Glm52Indexer(HFGlmMoeDsaIndexer):
    """DSA indexer with a split build/select forward.

    ``build_index_tensors`` returns the rotated indexer query/key and the head
    weights (pre-scaled by ``H**-0.5 * softmax_scale`` so the same tensors feed
    the fused lightning-indexer kernel, the eager top-k and the KL loss).
    ``select_topk`` dispatches to the ``lightning_indexer_topk`` operator: the
    fused kernel when ``use_fused_lightning_indexer`` is set, otherwise the
    torch reference implementation (which also backs the CUDA path, since the
    operator registry falls back to it when no fused registration matches the
    device).
    """

    def __init__(self, config, layer_idx: int):
        super().__init__(config, layer_idx)
        self.use_fused_lightning_indexer = bool(getattr(config, "use_fused_lightning_indexer", False))

    def build_index_tensors(
        self,
        hidden_states: torch.Tensor,
        q_resid: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        past_key_values=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = hidden_states.shape
        cos, sin = position_embeddings
        query = self.wq_b(q_resid).view(batch_size, seq_len, self.n_heads, self.head_dim)
        query_rot, query_pass = torch.split(
            query, [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], dim=-1
        )
        key = self.k_norm(self.wk(hidden_states)).unsqueeze(2)
        key_rot, key_pass = torch.split(key, [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], dim=-1)
        query_rot = apply_glm52_interleaved_rope(query_rot, cos, sin)
        key_rot = apply_glm52_interleaved_rope(key_rot, cos, sin)
        query = torch.cat([query_rot, query_pass], dim=-1)
        key = torch.cat([key_rot, key_pass], dim=-1).squeeze(2)
        if past_key_values is not None:
            key = past_key_values.update_indexer(key, self.layer_idx)
        weights = self.weights_proj(hidden_states.to(self.weights_proj.weight.dtype))
        weights = weights * (self.n_heads**-0.5) * self.softmax_scale
        return query, key.unsqueeze(2), weights

    def select_topk(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        weights: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The fused kernel has no padding-mask input; the reference path
        # applies the mask. The ops config selects the backend.
        mask = None if self.use_fused_lightning_indexer else attention_mask
        indices, scores = lightning_indexer_topk(
            query,
            key,
            weights,
            self.index_topk,
            position_ids=position_ids,
            attention_mask=mask,
            return_scores=True,
        )
        # The operator keeps the BSND singleton key dim; attention consumes [B, S, K].
        return indices.squeeze(2), scores.squeeze(2)

    @torch.no_grad()
    def forward(
        self,
        hidden_states: torch.Tensor,
        q_resid: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor,
        past_key_values=None,
    ) -> torch.Tensor:
        query, key, weights = self.build_index_tensors(hidden_states, q_resid, position_embeddings, past_key_values)
        topk_indices, _ = self.select_topk(query, key, weights, attention_mask, position_ids)
        return topk_indices


class Glm52Attention(HFGlmMoeDsaAttention):
    """MLA + DSA attention with fused kernels and native context parallelism.

    With ``use_sparse_flash_attn`` the attention runs in the MLA-absorbed form
    through the ``sparse_flash_attention`` operator (NPU fused kernel, eager
    PyTorch fallback elsewhere).  Otherwise the stock expanded-KV eager
    attention is used as the reference path.  Under Ulysses CP the indexer
    always sees the all-gathered full sequence (its top-k indices are global)
    and the attention exchanges head/sequence dimensions with all-to-all.
    Under KV-AllGather CP (optionally combined with Ulysses) each rank owns
    the micro chunk ``u`` of macro chunks ``k`` and ``2K-1-k``: Ulysses runs
    first, then KV is all-gathered over the ``kvallgather`` ranks, and each
    macro block attends to its causal prefix.
    """

    def __init__(self, config, layer_idx: int):
        super().__init__(config, layer_idx)
        self.use_sparse_flash_attn = bool(getattr(config, "use_sparse_flash_attn", False))
        self.indexer_loss_coeff = float(getattr(config, "indexer_loss_coeff", 0.0))
        # Replace the stock norms/indexer with the fused variants.
        self.q_a_layernorm = Glm52RMSNorm(config.q_lora_rank)
        self.kv_a_layernorm = Glm52RMSNorm(config.kv_lora_rank)
        if self.indexer is not None:
            self.indexer = Glm52Indexer(config, layer_idx)

    def _topk_attention_mask(
        self,
        topk_indices: torch.Tensor,
        dtype: torch.dtype,
        key_length: int,
        *,
        base_mask: torch.Tensor | None = None,
        query_positions: torch.Tensor | None = None,
        padding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Additive ``[B, 1, S, T]`` mask that keeps only the selected top-k keys.

        ``base_mask`` is used when the caller already holds a causal/padding
        mask (non-CP eager path). Otherwise the mask is built from
        ``query_positions`` (global positions, required under CP) plus the
        optional 2D ``padding``. ``-1`` placeholders used by short DSA prefixes
        never select a key.
        """
        batch_size, query_length = topk_indices.shape[:2]
        if base_mask is None:
            mask = torch.zeros((batch_size, 1, query_length, key_length), dtype=dtype, device=topk_indices.device)
            key_positions = torch.arange(key_length, device=topk_indices.device)
            if query_positions is not None:
                causal = key_positions[None, None, None, :] > query_positions[:, None, :, None]
            else:
                causal = key_positions[None, None, None, :] > key_positions[None, None, :, None]
            mask = mask.masked_fill(causal, torch.finfo(dtype).min)
            if padding is not None:
                padding = padding if padding.dtype == torch.bool else padding.bool()
                mask = mask.masked_fill(~padding[:, None, None, :], torch.finfo(dtype).min)
        else:
            mask = base_mask

        valid = topk_indices.ge(0) & topk_indices.lt(key_length)
        safe_indices = topk_indices.clamp(0, key_length - 1)
        selected_counts = torch.zeros(
            (batch_size, query_length, key_length), dtype=torch.int32, device=topk_indices.device
        )
        selected_counts.scatter_add_(-1, safe_indices, valid.to(torch.int32))
        return mask.masked_fill(selected_counts.eq(0).unsqueeze(1), torch.finfo(dtype).min)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values=None,
        position_ids: torch.Tensor | None = None,
        prev_topk_indices: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        ulysses_group, _, ulysses_size = current_ulysses_context()
        batch_size, seq_length = hidden_states.shape[:-1]
        dropout = 0.0 if not self.training else self.attention_dropout
        cos, sin = position_embeddings

        q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
        query_states = self.q_b_proj(q_resid).view(batch_size, seq_length, -1, self.qk_head_dim).transpose(1, 2)
        q_pass, q_rot = torch.split(query_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_latent = self.kv_a_layernorm(kv_pass)
        k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)
        # BHSD in, BHSD out; the fused op rotates the BSHD view.
        q_rot = apply_glm52_interleaved_rope(q_rot.transpose(1, 2), cos, sin).transpose(1, 2)
        k_rot = apply_glm52_interleaved_rope(k_rot.transpose(1, 2), cos, sin).transpose(1, 2)

        use_absorbed_attention = self.use_sparse_flash_attn and past_key_values is None and dropout == 0.0
        indexer_loss_requested = (
            use_absorbed_attention
            and self.training
            and torch.is_grad_enabled()
            and self.indexer_loss_coeff > 0.0
            and self.indexer is not None
        )

        kv_group, kv_rank, kv_size = current_kvallgather_context()
        if kv_size > 1:
            if not use_absorbed_attention:
                raise ValueError(
                    "KV-AllGather CP for GLM-5.2 requires use_sparse_flash_attn and does not support cache inputs."
                )
            return self._kv_allgather_attention_forward(
                hidden_states=hidden_states,
                q_resid=q_resid,
                q_pass=q_pass,
                q_rot=q_rot,
                kv_latent=kv_latent,
                k_rot=k_rot,
                cos=cos,
                sin=sin,
                position_ids=position_ids,
                indexer_loss_requested=indexer_loss_requested,
                prev_topk_indices=prev_topk_indices,
                ulysses_group=ulysses_group,
                ulysses_size=ulysses_size,
                kv_group=kv_group,
                kv_rank=kv_rank,
                kv_size=kv_size,
            )

        # ---- DSA top-k selection (on the full sequence under Ulysses CP) ----
        # The fused lightning-indexer kernel masks causally in-kernel
        # (sparse_mode=3) and ignores position_ids/attention_mask, while the
        # torch implementation on CPU applies the causal mask from
        # position_ids. Gather positions (a [B, S] tensor) for both paths; the
        # eager reference attention path additionally needs the full padding
        # mask and skips the gather when the absorbed path is taken.
        if ulysses_size > 1:
            if self.indexer is not None:
                full_hidden = gather_sequence(hidden_states, ulysses_group, dim=1)
                full_q_resid = gather_sequence(q_resid, ulysses_group, dim=1)
                full_cos = gather_sequence(cos, ulysses_group, dim=1)
                full_sin = gather_sequence(sin, ulysses_group, dim=1)
            else:
                full_hidden = full_q_resid = full_cos = full_sin = None
            full_position_ids = (
                gather_sequence(position_ids, ulysses_group, dim=1) if position_ids is not None else None
            )
            gathered_padding = (
                gather_sequence(attention_mask, ulysses_group, dim=1) if attention_mask is not None else None
            )
        else:
            if self.indexer is not None:
                full_hidden, full_q_resid = hidden_states, q_resid
                full_cos, full_sin = cos, sin
            else:
                full_hidden = full_q_resid = full_cos = full_sin = None
            full_position_ids = position_ids
            gathered_padding = attention_mask

        if self.indexer is not None:
            build_context = torch.enable_grad() if indexer_loss_requested else torch.no_grad()
            with build_context:
                # The indexer loss trains only the indexer projections, so its
                # inputs are detached from the main attention stream.
                query_index, key_index, indexer_weights = self.indexer.build_index_tensors(
                    full_hidden.detach() if indexer_loss_requested else full_hidden,
                    full_q_resid.detach() if indexer_loss_requested else full_q_resid,
                    (full_cos, full_sin),
                    past_key_values,
                )
            with torch.no_grad():
                topk_indices, topk_scores = self.indexer.select_topk(
                    query_index, key_index, indexer_weights, gathered_padding, full_position_ids
                )
                # Slots the indexer masked out (padding, or a causal prefix
                # shorter than top-k) carry the dtype's minimum score, not -inf.
                # Rewrite them to the -1 sentinel so the sparse attention ignores
                # them too; otherwise padded keys selected to fill those slots
                # still contribute. Rows with no valid slot at all keep their
                # indices: a fully masked row (e.g. a left-padded position) would
                # otherwise make the softmax NaN.
                masked_out = topk_scores <= -1e30
                empty_rows = masked_out.all(dim=-1, keepdim=True)
                topk_indices = topk_indices.masked_fill(masked_out & ~empty_rows, -1)
        else:
            if prev_topk_indices is None:
                raise ValueError("Shared DSA layers require top-k indices from a previous full indexer layer.")
            topk_indices = prev_topk_indices

        if use_absorbed_attention:
            attn_output = self._absorbed_attention_forward(
                q_pass,
                q_rot,
                kv_latent,
                k_rot,
                topk_indices,
                indexer_loss_requested,
                query_index if indexer_loss_requested else None,
                key_index if indexer_loss_requested else None,
                indexer_weights if indexer_loss_requested else None,
                ulysses_group,
                ulysses_size,
            )
            return attn_output, None, topk_indices

        # ---- reference path: expanded-KV eager attention ----
        query_states = torch.cat((q_pass, q_rot), dim=-1)
        key_states, value_states = self.expand_kv(kv_latent.view(batch_size, 1, seq_length, self.kv_lora_rank), k_rot)
        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        if ulysses_size > 1:
            query_states = ulysses_all_to_all(query_states, ulysses_group, scatter_dim=1, gather_dim=2)
            key_states = ulysses_all_to_all(key_states, ulysses_group, scatter_dim=1, gather_dim=2)
            value_states = ulysses_all_to_all(value_states, ulysses_group, scatter_dim=1, gather_dim=2)
            full_mask = self._topk_attention_mask(
                topk_indices,
                query_states.dtype,
                key_states.shape[2],
                query_positions=full_position_ids,
                padding=gathered_padding,
            )
        else:
            if attention_mask is not None and attention_mask.dtype == torch.bool:
                additive = torch.zeros(attention_mask.shape, dtype=query_states.dtype, device=query_states.device)
                attention_mask = additive.masked_fill(~attention_mask, torch.finfo(query_states.dtype).min)
            full_mask = self._topk_attention_mask(
                topk_indices,
                query_states.dtype,
                key_states.shape[2],
                base_mask=attention_mask,
                query_positions=position_ids,
            )

        attn_output, attn_weights = eager_attention_forward(
            self,
            query_states,
            key_states,
            value_states,
            full_mask,
            dropout=dropout,
            scaling=self.scaling,
            **kwargs,
        )
        if ulysses_size > 1:
            # eager_attention_forward returns [B, S, H, D]: exchange sequence
            # for heads directly in this layout (scatter seq on dim 1, gather
            # heads on dim 2).
            attn_output = ulysses_all_to_all(attn_output, ulysses_group, scatter_dim=1, gather_dim=2)
        attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights, topk_indices

    def _absorbed_attention_forward(
        self,
        q_pass,
        q_rot,
        kv_latent,
        k_rot,
        topk_indices,
        indexer_loss_requested,
        query_index,
        key_index,
        indexer_weights,
        ulysses_group,
        ulysses_size,
    ) -> torch.Tensor:
        """MLA-absorbed sparse attention through the ``sparse_flash_attention`` op."""
        key_weight, value_weight = split_kv_b_proj_weight(self)
        q_absorbed = torch.einsum("bhsq,hqr->bhsr", q_pass, key_weight)

        if ulysses_size > 1:
            q_absorbed = ulysses_all_to_all(q_absorbed, ulysses_group, scatter_dim=1, gather_dim=2)
            q_rot = ulysses_all_to_all(q_rot, ulysses_group, scatter_dim=1, gather_dim=2)
            kv_latent = gather_sequence(kv_latent, ulysses_group, dim=1)
            # k_rot is [B, 1, S, dr]: the sequence lives on dim 2.
            k_rot = gather_sequence(k_rot, ulysses_group, dim=2)

        # BSHD layout for the operator; the shared latent is the single-head KV.
        # Always request the softmax LSE stats: without them the aclnn
        # SparseFlashAttentionGrad backward kernel faults (aicore fixpipe
        # error 161) — including on the shared-indexer layers where no
        # indexer loss is requested. The stats are cached softmax
        # intermediates: the attention output and its true gradient are
        # unchanged.
        attn_output, softmax_max, softmax_sum = sparse_flash_attention(
            q_absorbed.transpose(1, 2),
            kv_latent.unsqueeze(2),
            kv_latent.unsqueeze(2),
            topk_indices,
            self.scaling,
            rope_head_dim=self.qk_rope_head_dim,
            query_rope=q_rot.transpose(1, 2),
            key_rope=k_rot.transpose(1, 2),
            return_softmax_stats=True,
        )
        if ulysses_size > 1:
            attn_output = ulysses_all_to_all(
                attn_output.transpose(1, 2), ulysses_group, scatter_dim=2, gather_dim=1
            ).transpose(1, 2)

        if indexer_loss_requested:
            indexer_loss = lightning_indexer_kl_loss(
                query_index,
                key_index,
                indexer_weights,
                q_absorbed.transpose(1, 2),
                kv_latent.unsqueeze(2),
                query_rope=q_rot.transpose(1, 2),
                key_rope=k_rot.transpose(1, 2),
                indices=topk_indices,
                maximum=softmax_max,
                denominator=softmax_sum,
                scale=self.scaling,
            )
            indexer_loss = indexer_loss * self.indexer_loss_coeff
            _track_indexer_loss(indexer_loss)
            attn_output = IndexerLossAutoScaler.apply(attn_output, indexer_loss)

        attn_output = torch.einsum("bshr,hrv->bshv", attn_output, value_weight.transpose(1, 2))
        batch_size, seq_length = q_pass.shape[0], q_pass.shape[2]
        attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        return self.o_proj(attn_output)

    def _kv_allgather_attention_forward(
        self,
        *,
        hidden_states,
        q_resid,
        q_pass,
        q_rot,
        kv_latent,
        k_rot,
        cos,
        sin,
        position_ids,
        indexer_loss_requested,
        prev_topk_indices,
        ulysses_group,
        ulysses_size,
        kv_group,
        kv_rank,
        kv_size,
    ):
        """Ulysses-all-to-all + KV-all-gather attention (GLM-5.2).

        Local layout is ``[macro A micro || macro B micro]`` with
        ``macro = S/(2K)`` and ``micro = macro/U``.  Ulysses first gathers the
        U micro chunks into the two contiguous macro blocks (and splits
        heads); KV-AllGather then gathers the K macro pairs into the global
        sequence.  Each macro block attends to its causal prefix.
        """
        if position_ids is None:
            raise ValueError("KV-AllGather CP for GLM-5.2 requires explicit position_ids.")
        if q_pass.shape[1] % ulysses_size != 0:
            raise ValueError(f"Ulysses size ({ulysses_size}) must divide the attention head count ({q_pass.shape[1]}).")
        batch_size, local_seq = hidden_states.shape[:2]
        if local_seq % 2 != 0:
            raise ValueError(f"KV-AllGather CP expects an even local sequence length; got {local_seq}.")
        micro_len = local_seq // 2
        macro_len = micro_len * ulysses_size

        # ---- Indexer inputs and DSA top-k on the global prefixes ----------
        if self.indexer is not None:
            if ulysses_size > 1:
                full_hidden = regroup_macro_blocks(
                    gather_sequence(hidden_states, ulysses_group, dim=1), 1, ulysses_size, micro_len
                )
                full_q_resid = regroup_macro_blocks(
                    gather_sequence(q_resid, ulysses_group, dim=1), 1, ulysses_size, micro_len
                )
                full_cos = regroup_macro_blocks(gather_sequence(cos, ulysses_group, dim=1), 1, ulysses_size, micro_len)
                full_sin = regroup_macro_blocks(gather_sequence(sin, ulysses_group, dim=1), 1, ulysses_size, micro_len)
                full_position_ids = regroup_macro_blocks(
                    gather_sequence(position_ids, ulysses_group, dim=1), 1, ulysses_size, micro_len
                )
            else:
                full_hidden = hidden_states
                full_q_resid = q_resid
                full_cos, full_sin = cos, sin
                full_position_ids = position_ids

            build_context = torch.enable_grad() if indexer_loss_requested else torch.no_grad()
            with build_context:
                query_index, key_index, indexer_weights = self.indexer.build_index_tensors(
                    full_hidden.detach() if indexer_loss_requested else full_hidden,
                    full_q_resid.detach() if indexer_loss_requested else full_q_resid,
                    (full_cos, full_sin),
                )
            # Indexer keys span the U macro pair; gather them over K and
            # restore global order before selecting per-macro prefixes.
            # An early macro prefix can be shorter than index_topk; the CPU
            # indexer pads those slots with -1 and the sparse attention
            # ignores them (the NPU fused kernel returns its own padding).
            key_index_global = gather_kv_axis_and_reorder(key_index, kv_group, seq_dim=1, kv_size=kv_size)
            topk_chunks = []
            with torch.no_grad():
                for index, chunk_id in enumerate((kv_rank, 2 * kv_size - 1 - kv_rank)):
                    start = index * macro_len
                    kv_len = (chunk_id + 1) * macro_len
                    chunk_topk, _ = self.indexer.select_topk(
                        query_index[:, start : start + macro_len],
                        key_index_global[:, :kv_len],
                        indexer_weights[:, start : start + macro_len],
                        None,
                        full_position_ids[:, start : start + macro_len],
                    )
                    topk_chunks.append(chunk_topk)
            topk_indices = torch.cat(topk_chunks, dim=1)
        else:
            if prev_topk_indices is None:
                raise ValueError("Shared DSA layers require top-k indices from a previous full indexer layer.")
            topk_indices = prev_topk_indices

        # ---- Ulysses: scatter heads / gather the U macro pair -------------
        key_weight, value_weight = split_kv_b_proj_weight(self)
        q_absorbed = torch.einsum("bhsq,hqr->bhsr", q_pass, key_weight)
        if ulysses_size > 1:
            q_absorbed = ulysses_all_to_all(q_absorbed, ulysses_group, scatter_dim=1, gather_dim=2)
            q_rot_full = ulysses_all_to_all(q_rot, ulysses_group, scatter_dim=1, gather_dim=2)
            q_absorbed = regroup_macro_blocks(q_absorbed, 2, ulysses_size, micro_len)
            q_rot_full = regroup_macro_blocks(q_rot_full, 2, ulysses_size, micro_len)
        else:
            q_rot_full = q_rot

        # ---- KV-AllGather: K macro pairs -> global sequence ----------------
        if ulysses_size > 1:
            kv_full = regroup_macro_blocks(gather_sequence(kv_latent, ulysses_group, dim=1), 1, ulysses_size, micro_len)
            k_rot_full = regroup_macro_blocks(gather_sequence(k_rot, ulysses_group, dim=2), 2, ulysses_size, micro_len)
        else:
            kv_full, k_rot_full = kv_latent, k_rot
        kv_full = gather_kv_axis_and_reorder(kv_full, kv_group, seq_dim=1, kv_size=kv_size)
        k_rot_full = gather_kv_axis_and_reorder(k_rot_full, kv_group, seq_dim=2, kv_size=kv_size)

        # ---- Per-macro prefix attention + indexer KL loss ------------------
        outputs = []
        losses = []
        for index, chunk_id in enumerate((kv_rank, 2 * kv_size - 1 - kv_rank)):
            start = index * macro_len
            kv_len = (chunk_id + 1) * macro_len
            q_abs_chunk = q_absorbed[:, :, start : start + macro_len, :]
            q_rot_chunk = q_rot_full[:, :, start : start + macro_len, :]
            topk_chunk = topk_indices[:, start : start + macro_len]
            attn_chunk, softmax_max, softmax_sum = sparse_flash_attention(
                q_abs_chunk.transpose(1, 2),
                kv_full[:, :kv_len].unsqueeze(2),
                kv_full[:, :kv_len].unsqueeze(2),
                topk_chunk,
                self.scaling,
                rope_head_dim=self.qk_rope_head_dim,
                query_rope=q_rot_chunk.transpose(1, 2),
                key_rope=k_rot_full[:, :, :kv_len].transpose(1, 2),
                return_softmax_stats=True,
                query_offset=chunk_id * macro_len,
            )
            outputs.append(attn_chunk)
            if indexer_loss_requested:
                losses.append(
                    lightning_indexer_kl_loss(
                        query_index[:, start : start + macro_len],
                        key_index_global[:, :kv_len],
                        indexer_weights[:, start : start + macro_len],
                        q_abs_chunk.transpose(1, 2),
                        kv_full[:, :kv_len].unsqueeze(2),
                        query_rope=q_rot_chunk.transpose(1, 2),
                        key_rope=k_rot_full[:, :, :kv_len].transpose(1, 2),
                        indices=topk_chunk,
                        maximum=softmax_max,
                        denominator=softmax_sum,
                        scale=self.scaling,
                    )
                )

        attn_output = torch.cat(outputs, dim=1)
        if indexer_loss_requested:
            indexer_loss = torch.stack(losses).mean() * self.indexer_loss_coeff
            _track_indexer_loss(indexer_loss)
            attn_output = IndexerLossAutoScaler.apply(attn_output, indexer_loss)

        # ---- Inverse Ulysses ----------------------------------------------
        if ulysses_size > 1:
            attn_output = interleave_macro_blocks(attn_output, 1, ulysses_size, micro_len)
            attn_output = ulysses_all_to_all(
                attn_output.transpose(1, 2), ulysses_group, scatter_dim=2, gather_dim=1
            ).transpose(1, 2)

        attn_output = torch.einsum("bshr,hrv->bshv", attn_output, value_weight.transpose(1, 2))
        attn_output = attn_output.reshape(batch_size, local_seq, -1).contiguous()
        return self.o_proj(attn_output), None, topk_indices


class Glm52Experts(HFGlmMoeDsaExperts):
    """MoE experts on the fused grouped-matmul pipeline.

    With ``use_grouped_expert_matmul`` the per-expert Python loop is replaced
    by permute → grouped_matmul → swiglu → grouped_matmul → unpermute (NPU
    fused kernels, eager fallback elsewhere).  Under expert parallelism the
    generic dispatcher replaces this forward entirely.
    """

    def __init__(self, config):
        super().__init__(config)
        self.use_grouped_expert_matmul = bool(getattr(config, "use_grouped_expert_matmul", False))

    def _forward_grouped_matmul(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Run the permute/grouped-matmul expert pipeline.

        Token counts use the inclusive histogram (``max=num_experts - 1``) so
        the last expert is counted correctly.
        """
        permuted_hidden, row_ids_map = permute(hidden_states, top_k_index.to(torch.int32))
        tokens_per_expert = torch.histc(top_k_index.float(), bins=self.num_experts, min=0, max=self.num_experts - 1).to(
            torch.int64
        )
        intermediate = grouped_matmul(permuted_hidden, tokens_per_expert, self.gate_up_proj)
        intermediate = swiglu(intermediate, dim=-1)
        output = grouped_matmul(intermediate, tokens_per_expert, self.down_proj)
        return unpermute(output, row_ids_map, probs=top_k_weights)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_grouped_expert_matmul:
            return super().forward(hidden_states, top_k_index, top_k_weights)
        return self._forward_grouped_matmul(hidden_states, top_k_index, top_k_weights)


class Glm52MoE(HFGlmMoeDsaMoE):
    """Sparse MoE block assembling the fused experts module."""

    def __init__(self, config):
        # Replicates the stock constructor with the fused experts class; the
        # stock parent __init__ would transiently allocate the expert weights.
        nn.Module.__init__(self)
        self.config = config
        self.experts = Glm52Experts(config)
        self.gate = GlmMoeDsaTopkRouter(config)
        self.shared_experts = GlmMoeDsaMLP(
            config=config, intermediate_size=config.moe_intermediate_size * config.n_shared_experts
        )


class Glm52DecoderLayer(HFGlmMoeDsaDecoderLayer):
    """Decoder layer assembling the fused attention, MoE and RMSNorm modules."""

    def __init__(self, config, layer_idx: int):
        # Replicates the stock constructor with the fused submodule classes.
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.self_attn = Glm52Attention(config, layer_idx)
        self.mlp = Glm52MoE(config) if config.mlp_layer_types[layer_idx] == "sparse" else GlmMoeDsaMLP(config)
        self.input_layernorm = Glm52RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Glm52RMSNorm(config.hidden_size, config.rms_norm_eps)


class Glm52Model(HFGlmMoeDsaModel):
    """Language backbone assembling the fused decoder layers.

    Under Ulysses CP the 2D padding mask is passed through untouched —
    ``Glm52Attention`` rebuilds the full-sequence global mask itself, so the
    local ``create_causal_mask`` output would be wrong.
    """

    def __init__(self, config):
        # Replicates the stock constructor with the fused decoder layer.
        GlmMoeDsaPreTrainedModel.__init__(self, config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Glm52DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Glm52RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = GlmMoeDsaRotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.post_init()

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values=None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        _, _, ulysses_size = current_ulysses_context()
        _, _, kvallgather_size = current_kvallgather_context()
        cp_size = ulysses_size * kvallgather_size
        if cp_size > 1:
            if past_key_values is not None:
                raise ValueError("Context parallel for GLM-5.2 does not support cache inputs.")
            if position_ids is None:
                # The DSA indexer and causal masks need each query's global
                # position; a locally-defaulted arange would be wrong.
                raise ValueError("Context parallel for GLM-5.2 requires explicit position_ids.")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        if isinstance(attention_mask, dict):
            causal_mask_mapping = attention_mask
        elif cp_size > 1:
            # The local causal mask is wrong under CP; the attention rebuilds
            # the global mask from the padding mask and global positions.
            causal_mask_mapping = {"deepseek_sparse_attention": attention_mask}
        else:
            causal_mask_mapping = {
                "deepseek_sparse_attention": create_causal_mask(
                    config=self.config,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    position_ids=position_ids,
                )
            }

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)

        topk_indices = None
        for layer_idx, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            hidden_states, topk_indices = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[self.config.layer_types[layer_idx]],
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                prev_topk_indices=topk_indices,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


class Glm52ForCausalLM(HFGlmMoeDsaForCausalLM):
    """GLM-5.2 causal LM with fused modules and the chunked LM loss.

    With ``enable_chunk_loss`` the LM head and cross entropy run in sequence
    chunks (``fsdp_turbo.memory.chunk_loss``), avoiding the full
    ``[batch, seq, vocab]`` logits tensor.  Labels are aligned globally under
    Ulysses CP and normalized by the CP-wide valid-token count.
    """

    def __init__(self, config):
        # Replicates the stock constructor with the fused backbone.
        GlmMoeDsaPreTrainedModel.__init__(self, config)
        self.model = Glm52Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()
        self.enable_chunk_loss = bool(getattr(config, "enable_chunk_loss", False))
        self.chunk_loss_size = int(getattr(config, "chunk_loss_size", 8192))

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        if labels is None or not self.enable_chunk_loss:
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )

        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=inputs_embeds,
            use_cache=False,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state

        cp_group = current_cp_group()
        if cp_group is not None:
            # Global shift first, then take this rank's shard — the boundary
            # token of each shard keeps its cross-shard target.
            shifted_labels = torch.full_like(labels, -100)
            shifted_labels[..., :-1] = labels[..., 1:]
            shifted_labels = split_tensor_to_cp_group(shifted_labels, cp_group, dim=1, pad_value=-100)
            if num_items_in_batch is not None:
                valid_token_count = num_items_in_batch.to(device=hidden_states.device, dtype=torch.float32)
            else:
                valid_token_count = shifted_labels.ne(-100).sum().to(device=hidden_states.device, dtype=torch.float32)
                dist.all_reduce(valid_token_count, op=dist.ReduceOp.SUM, group=cp_group)
        else:
            shifted_labels = labels[:, 1:]
            hidden_states = hidden_states[:, :-1, :]
            valid_token_count = (
                num_items_in_batch.to(device=hidden_states.device, dtype=torch.float32)
                if num_items_in_batch is not None
                else shifted_labels.ne(-100).sum().to(device=hidden_states.device, dtype=torch.float32)
            )
        valid_token_count = valid_token_count.clamp_min(1.0)

        loss_kwargs_chunks = [
            {"shift_labels": label_chunk, "alpha": valid_token_count, "reduction": "sum"}
            for label_chunk in torch.split(shifted_labels, self.chunk_loss_size, dim=1)
        ]
        # chunk_loss reads the head weight directly, bypassing lm_head.forward,
        # so an FSDP2-managed head must be unsharded explicitly (this also
        # applies the mixed-precision cast); reshard frees it right after.
        lm_head = self.lm_head
        is_fsdp_managed = callable(getattr(lm_head, "unshard", None))
        if is_fsdp_managed:
            lm_head.unshard()
        loss = chunk_loss(
            hidden_states,
            lm_head.weight,
            None,
            calculate_lm_loss,
            loss_kwargs_chunks,
            self.chunk_loss_size,
        )
        if is_fsdp_managed:
            lm_head.reshard()
        if cp_group is not None:
            # Compensate FSDP's gradient averaging across the CP ranks.
            loss = cp_all_reduce_forward_backward(loss, cp_group)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=None,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


def restore_glm52_fp32_modules(model: nn.Module) -> None:
    """Restore the fp32-strict router bias after a blanket dtype cast.

    ``convert_model_dtype`` (and ``from_pretrained(torch_dtype=...)``) cast
    every parameter and buffer; GLM-5.2 keeps the router bias in fp32 under
    any half precision (``_keep_in_fp32_modules_strict``).  The indexer weight
    projection follows the model dtype instead — ``_keep_in_fp32_modules``
    only applies to fp16, and an fp32 parameter inside a bf16 FSDP2 unit
    violates FSDP2's uniform-dtype constraint (FSDP2 requires one dtype per
    unit, so it is trained in bf16 as well).
    """
    for module in model.modules():
        if hasattr(module, "e_score_correction_bias") and module.e_score_correction_bias is not None:
            if module.e_score_correction_bias.dtype != torch.float32:
                module.e_score_correction_bias.data = module.e_score_correction_bias.data.to(torch.float32)


__all__ = [
    "Glm52ForCausalLM",
    "Glm52Model",
    "Glm52DecoderLayer",
    "Glm52Attention",
    "Glm52Indexer",
    "Glm52MoE",
    "Glm52Experts",
    "Glm52RMSNorm",
    "IndexerLossAutoScaler",
    "pop_indexer_loss_mean",
    "restore_glm52_fp32_modules",
]
