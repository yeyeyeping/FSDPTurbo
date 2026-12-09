# Copyright 2026 Huawei Technologies Co., Ltd.
# Copyright 2025 The MiniMax Team and The HuggingFace Team. All rights reserved.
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

"""MiniMax-H3-Image transformer structure, aligned with diffusers PR #15230.

The module tree, parameter names and forward contract mirror
``diffusers.models.transformers.transformer_minimax_h3_image.MiniMaxH3ImageTransformer2DModel``
so that HuggingFace checkpoints can be mapped without renaming. Diffusers-only
infrastructure (ModelMixin, attention dispatch, TP/CP plans) is replaced by plain
torch equivalents; fusion operators fall back to eager implementations on NPU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from fsdp_turbo.distributed.context_parallel.batch import cal_split_sizes
from fsdp_turbo.distributed.context_parallel.communication import (
    gather_forward_split_backward,
    split_forward_gather_backward,
)
from fsdp_turbo.distributed.context_parallel.ulysses.ulysses_attention import (
    ulysses_context_parallel_attention,
)
from fsdp_turbo.ops.flash_attn import flash_attention_forward
from fsdp_turbo.ops.quantize import swiglu as fused_swiglu

from .constants import (
    IMGVID_COND_NOISE_AUG,
    MINIMAX_H3_IMAGE_SAMPLE_SIGMAS,
    MINIMAX_H3_MODALITY_NUM,
)
from .flow_match import FlowMatchScheduler

PATCH_SIZE = (1, 2, 2)


def _parameter_dtype(module: nn.Module) -> torch.dtype:
    return next(module.parameters()).dtype


def _apply_rotary_emb(hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the leading rotary channels of every head, pass the rest through."""
    rotary_dim = cos.shape[-1]
    rotary, passthrough = hidden_states[..., :rotary_dim], hidden_states[..., rotary_dim:]
    cos = cos.to(hidden_states.dtype)[None, :, None, :]
    sin = sin.to(hidden_states.dtype)[None, :, None, :]
    first, second = rotary.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    return torch.cat((rotary * cos + rotated * sin, passthrough), dim=-1).contiguous()


class MiniMaxH3ImageSwiGLU(nn.Module):
    """Gated feed-forward projection with the diffusers ``net.0.proj`` layout."""

    def __init__(self, dim_in: int, dim_out: int, bias: bool = False) -> None:
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2, bias=bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        projected = self.proj(hidden_states)
        if projected.device.type == "npu":
            # Fused npu_swiglu computes silu(first) * second along dim. H3 needs
            # first * silu(second), so feed [gate, hidden] instead of [hidden, gate].
            hidden_part, gate_part = projected.chunk(2, dim=-1)
            return fused_swiglu(torch.cat((gate_part, hidden_part), dim=-1), dim=-1)
        hidden_states, gate = projected.chunk(2, dim=-1)
        return hidden_states * F.silu(gate)


class MiniMaxH3ImageFeedForward(nn.Module):
    """SwiGLU feed-forward with the diffusers ``net`` module list."""

    def __init__(self, dim: int, inner_dim: int, bias: bool = False) -> None:
        super().__init__()
        self.net = nn.ModuleList(
            [MiniMaxH3ImageSwiGLU(dim, inner_dim, bias=bias), nn.Dropout(0.0), nn.Linear(inner_dim, dim, bias=bias)]
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for module in self.net:
            hidden_states = module(hidden_states)
        return hidden_states


class MiniMaxH3ImageTimesteps(nn.Module):
    """Sinusoidal timestep embedding with the diffusers settings."""

    def __init__(self, num_channels: int = 256) -> None:
        super().__init__()
        self.num_channels = num_channels

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half_dim = self.num_channels // 2
        exponent = -math.log(10000.0) * torch.arange(0, half_dim, dtype=torch.float32, device=timesteps.device)
        exponent = exponent / half_dim
        emb = torch.exp(exponent)
        emb = timesteps[:, None].float() * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return torch.cat([emb[:, half_dim:], emb[:, :half_dim]], dim=-1)


class MiniMaxH3ImageTimestepEmbedding(nn.Module):
    """Two-layer timestep MLP with ``linear_1`` / ``linear_2`` keys."""

    def __init__(self, in_channels: int, time_embed_dim: int, out_dim: int) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim, bias=True)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, out_dim, bias=True)

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.act(self.linear_1(sample)))


class MiniMaxH3ImageRotaryPosEmbed(nn.Module):
    """3-axis rotary embedding over the packed ``(t, h, w)`` grid."""

    def __init__(self, rope_freq_dim: int = 16, rope_theta: float = 10000.0) -> None:
        super().__init__()
        self.rope_freq_dim = rope_freq_dim
        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, 2 * rope_freq_dim, 2, dtype=torch.float32) / (2 * rope_freq_dim))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        position_ids = position_ids.to(torch.float32)
        freqs = position_ids.unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        freqs_t, freqs_h, freqs_w = freqs.unbind(dim=1)
        freqs = torch.cat((freqs_t, freqs_h, freqs_w), dim=-1)
        freqs = torch.cat((freqs, freqs), dim=-1)
        return freqs.cos(), freqs.sin()


class MiniMaxH3ImageAdaLayerNormModulation(nn.Module):
    """Project temb into six per-(timestep, modality) modulation parameters."""

    def __init__(self, time_embed_dim: int, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.linear = nn.Linear(time_embed_dim, 6 * hidden_size * MINIMAX_H3_MODALITY_NUM, bias=True)

    def forward(self, temb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        temb = self.linear(F.silu(temb).to(_parameter_dtype(self.linear)))
        temb = temb.view(-1, 6 * self.hidden_size)
        return temb.chunk(6, dim=-1)


class MiniMaxH3ImageAdaLayerNormOut(nn.Module):
    """Final norm with per-timestep shift/scale modulation."""

    def __init__(self, hidden_size: int, time_embed_dim: int, eps: float) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size, eps=eps)
        self.linear = nn.Linear(time_embed_dim, 2 * hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor, temb: torch.Tensor, timestep_indices: torch.Tensor) -> torch.Tensor:
        shift, scale = self.linear(F.silu(temb).to(_parameter_dtype(self.linear))).chunk(2, dim=-1)
        hidden_states = self.norm(hidden_states)
        return hidden_states * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(0, timestep_indices)


class MiniMaxH3ImageAttention(nn.Module):
    """Full self-attention over one packed sequence, no cross-attention."""

    def __init__(self, hidden_size: int, heads: int, dim_head: int, qk_norm_eps: float = 1e-5) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim_head
        self.inner_dim = heads * dim_head
        self.to_q = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.to_k = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.to_v = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.norm_q = nn.RMSNorm(dim_head, eps=qk_norm_eps)
        self.norm_k = nn.RMSNorm(dim_head, eps=qk_norm_eps)
        self.to_out = nn.ModuleList([nn.Linear(self.inner_dim, hidden_size, bias=False), nn.Dropout(0.0)])
        self.config = type("AttentionConfig", (), {"_attn_implementation": "eager"})()
        self.ulysses_group = None  # bound by configure_context_parallel when CP>1

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        query = self.to_q(hidden_states).unflatten(-1, (-1, self.head_dim))
        key = self.to_k(hidden_states).unflatten(-1, (-1, self.head_dim))
        value = self.to_v(hidden_states).unflatten(-1, (-1, self.head_dim))
        query = self.norm_q(query)
        key = self.norm_k(key)
        if rotary_emb is not None:
            query = _apply_rotary_emb(query, *rotary_emb)
            key = _apply_rotary_emb(key, *rotary_emb)

        # q/k/v are BSND [B, S_local, H_local, D]; attention_fn consumes BNSD
        # [B, H_local_or_full, S_local_or_full, D] and returns BSND.
        def attention_fn(q_bnsd, k_bnsd, v_bnsd, **_):
            if self.config._attn_implementation in ("eager", "sdpa"):
                out = F.scaled_dot_product_attention(q_bnsd, k_bnsd, v_bnsd, is_causal=False)
                return out.transpose(1, 2)  # BNSD -> BSND
            out, _ = flash_attention_forward(
                self,
                q_bnsd,
                k_bnsd,
                v_bnsd,
                scaling=self.head_dim**-0.5,
                is_causal=False,
            )
            return out  # fused op returns BSND

        q_bnsd = query.transpose(1, 2)
        k_bnsd = key.transpose(1, 2)
        v_bnsd = value.transpose(1, 2)
        if self.ulysses_group is not None:
            cp_size = dist.get_world_size(self.ulysses_group)
            output = ulysses_context_parallel_attention(
                attention_fn,
                q_bnsd,
                k_bnsd,
                v_bnsd,
                ulysses_group=self.ulysses_group,
                is_causal=False,
                flash_attention=self.config._attn_implementation not in ("eager", "sdpa"),
                total_seq_len=hidden_states.shape[1] * cp_size,
            )
        else:
            output = attention_fn(q_bnsd, k_bnsd, v_bnsd)
        output = output.flatten(2, 3).type_as(query)
        return self.to_out[1](self.to_out[0](output))


class MiniMaxH3ImageTokenRefinerBlock(nn.Module):
    """Plain pre-norm transformer block for the projected text stream."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        attention_head_dim: int,
        ffn_dim: int,
        norm_eps: float,
        qk_norm_eps: float,
    ) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.attn = MiniMaxH3ImageAttention(hidden_size, num_attention_heads, attention_head_dim, qk_norm_eps)
        self.norm2 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.ff = MiniMaxH3ImageFeedForward(hidden_size, ffn_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states))
        return hidden_states + self.ff(self.norm2(hidden_states))


class MiniMaxH3ImageTokenRefiner(nn.Module):
    """Stack of refiner blocks followed by a final RMSNorm."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        attention_head_dim: int,
        ffn_dim: int,
        num_layers: int,
        norm_eps: float,
        qk_norm_eps: float,
        final_norm_eps: float,
    ) -> None:
        super().__init__()
        self.refiner_blocks = nn.ModuleList(
            [
                MiniMaxH3ImageTokenRefinerBlock(
                    hidden_size, num_attention_heads, attention_head_dim, ffn_dim, norm_eps, qk_norm_eps
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.RMSNorm(hidden_size, eps=final_norm_eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for block in self.refiner_blocks:
            hidden_states = block(hidden_states)
        return self.final_norm(hidden_states)


class MiniMaxH3ImageTransformerBlock(nn.Module):
    """Pre-norm self-attention and feed-forward with per-row AdaLN modulation."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        attention_head_dim: int,
        ffn_dim: int,
        time_embed_dim: int,
        norm_eps: float,
        qk_norm_eps: float,
    ) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.attn = MiniMaxH3ImageAttention(hidden_size, num_attention_heads, attention_head_dim, qk_norm_eps)
        self.norm2 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.ff = MiniMaxH3ImageFeedForward(hidden_size, ffn_dim)
        self.adaln_proj = MiniMaxH3ImageAdaLayerNormModulation(time_embed_dim, hidden_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        adaln_indices: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(temb)

        residual = hidden_states
        normed = self.norm1(hidden_states)
        normed = normed * (1.0 + scale_msa.index_select(0, adaln_indices)) + shift_msa.index_select(0, adaln_indices)
        attn_output = self.attn(normed, rotary_emb)
        hidden_states = residual + gate_msa.index_select(0, adaln_indices) * attn_output

        residual = hidden_states
        normed = self.norm2(hidden_states)
        normed = normed * (1.0 + scale_mlp.index_select(0, adaln_indices)) + shift_mlp.index_select(0, adaln_indices)
        ff_output = self.ff(normed)
        return residual + gate_mlp.index_select(0, adaln_indices) * ff_output


class MiniMaxH3ImageTransformer2DModel(nn.Module):
    """Diffusion transformer for MiniMax-H3-Image, diffusers-compatible layout."""

    _supports_gradient_checkpointing = True
    _no_split_modules = [
        "MiniMaxH3ImageTransformerBlock",
        "MiniMaxH3ImageTokenRefinerBlock",
        "MiniMaxH3ImageAdaLayerNormOut",
    ]
    _repeated_blocks = ["MiniMaxH3ImageTransformerBlock", "MiniMaxH3ImageTokenRefinerBlock"]
    _keep_in_fp32_modules = ["proj_in", "time_embedder", "pdd_proj_out", "rope"]

    def __init__(
        self,
        num_attention_heads: int = 56,
        attention_head_dim: int = 128,
        hidden_size: int = 5376,
        num_layers: int = 50,
        num_refiner_layers: int = 2,
        ffn_dim: int = 14336,
        in_channels: int = 24,
        patch_size: tuple[int, int, int] = PATCH_SIZE,
        text_dim: int = 5120,
        freq_dim: int = 256,
        time_embed_hidden_dim: int = 5376,
        time_embed_dim: int = 2688,
        rope_freq_dim: int = 16,
        rope_theta: float = 10000.0,
        norm_eps: float = 1e-5,
        qk_norm_eps: float = 1e-5,
        final_norm_eps: float = 1e-5,
        num_pdd_heads: int = 6,
        attn_implementation: str = "eager",
    ) -> None:
        super().__init__()
        if attn_implementation not in ("eager", "sdpa", "flash_attention_2"):
            raise ValueError(
                f"Unsupported attn_implementation: {attn_implementation!r}. "
                "Expected one of 'eager', 'sdpa', 'flash_attention_2'."
            )
        self.attn_implementation = attn_implementation
        self.num_attention_heads = num_attention_heads
        patch_dim = in_channels * patch_size[0] * patch_size[1] * patch_size[2]

        self.proj_in = nn.Linear(patch_dim, hidden_size, bias=True)
        self.context_embedder = nn.Linear(text_dim, hidden_size, bias=True)
        self.time_proj = MiniMaxH3ImageTimesteps(freq_dim)
        self.time_embedder = MiniMaxH3ImageTimestepEmbedding(freq_dim, time_embed_hidden_dim, time_embed_dim)
        self.rope = MiniMaxH3ImageRotaryPosEmbed(rope_freq_dim, rope_theta)
        self.token_refiner = MiniMaxH3ImageTokenRefiner(
            hidden_size,
            num_attention_heads,
            attention_head_dim,
            ffn_dim,
            num_refiner_layers,
            norm_eps,
            qk_norm_eps,
            final_norm_eps,
        )
        self.transformer_blocks = nn.ModuleList(
            [
                MiniMaxH3ImageTransformerBlock(
                    hidden_size,
                    num_attention_heads,
                    attention_head_dim,
                    ffn_dim,
                    time_embed_dim,
                    norm_eps,
                    qk_norm_eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm_out = MiniMaxH3ImageAdaLayerNormOut(hidden_size, time_embed_dim, final_norm_eps)
        self.pdd_proj_out = nn.ModuleList([nn.Linear(hidden_size, patch_dim, bias=True) for _ in range(num_pdd_heads)])
        self.patch_dim = patch_dim
        self.num_pdd_heads = num_pdd_heads
        self.hidden_size = hidden_size
        self.gradient_checkpointing = False
        for module in self.modules():
            if isinstance(module, MiniMaxH3ImageAttention):
                module.config._attn_implementation = attn_implementation

    def configure_context_parallel(self, *, cp_group: dist.ProcessGroup, ulysses_group: dist.ProcessGroup) -> None:
        """Bind context-parallel groups for Ulysses sequence sharding.

        CP=1 leaves the forward path untouched. For CP>1, both cp_group and
        ulysses_group must be present and of the same size, attention heads
        must be divisible by that size, and flash_attention_2 is required.
        The packed sequence (and its per-row RoPE / AdaLN / timestep indices)
        is sharded over the Ulysses group in forward, then gathered before the
        output projection.
        """
        if cp_group is None or ulysses_group is None:
            raise ValueError("H3-Image CP requires explicit CP and Ulysses process groups.")
        cp_size = dist.get_world_size(cp_group)
        if dist.get_world_size(ulysses_group) != cp_size:
            raise ValueError("H3-Image supports Ulysses only: CP and Ulysses group sizes must match.")
        if cp_size > 1:
            if self.attn_implementation != "flash_attention_2":
                raise NotImplementedError("H3-Image CP requires flash_attention_2.")
            if self.num_attention_heads % cp_size:
                raise ValueError("H3-Image attention heads must be divisible by the Ulysses group size.")
        self.cp_group = cp_group
        self.ulysses_group = ulysses_group
        for module in self.modules():
            if isinstance(module, MiniMaxH3ImageAttention):
                module.ulysses_group = ulysses_group if cp_size > 1 else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        image_indices: torch.Tensor,
        text_indices: torch.Tensor,
        pdd_step_index: int,
    ) -> torch.Tensor:
        """Return the velocity of every image row in ``image_indices`` order."""
        if position_ids.ndim != 2 or position_ids.shape[-1] != 3:
            raise ValueError(f"`position_ids` must be a `(seq_len, 3)` tensor, got {list(position_ids.shape)}.")
        sequence_length = position_ids.shape[0]
        if token_tags.shape != (sequence_length,) or timestep_indices.shape != (sequence_length,):
            raise ValueError("`token_tags` and `timestep_indices` must both be `(seq_len,)` tensors.")

        rotary_emb = self.rope(position_ids)

        image_embeds = self.proj_in(hidden_states.to(_parameter_dtype(self.proj_in)))
        text_embeds = self.context_embedder(encoder_hidden_states.to(_parameter_dtype(self.context_embedder)))
        text_embeds = self.token_refiner(text_embeds)

        packed = text_embeds.new_zeros((text_embeds.shape[0], sequence_length, text_embeds.shape[-1]))
        packed = packed.index_copy(1, text_indices, text_embeds)
        packed = packed.index_copy(1, image_indices, image_embeds.to(text_embeds.dtype))

        temb = self.time_embedder(self.time_proj(timestep).to(_parameter_dtype(self.time_embedder)))
        adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags

        use_ulysses = getattr(self, "ulysses_group", None) is not None
        if use_ulysses:
            cp_size = dist.get_world_size(self.ulysses_group)
            split_sizes = cal_split_sizes(sequence_length, cp_size)
            # packed is [B, S, C]; rotary/adaln are per-row [S, ...] / [S].
            packed = split_forward_gather_backward(packed, self.ulysses_group, dim=1, split_sizes=split_sizes)
            rotary_emb = tuple(
                split_forward_gather_backward(r, self.ulysses_group, dim=0, split_sizes=split_sizes) for r in rotary_emb
            )
            adaln_indices = split_forward_gather_backward(
                adaln_indices, self.ulysses_group, dim=0, split_sizes=split_sizes
            )

        for block in self.transformer_blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                packed = torch.utils.checkpoint.checkpoint(
                    block, packed, temb, adaln_indices, rotary_emb, use_reentrant=False
                )
            else:
                packed = block(packed, temb, adaln_indices, rotary_emb)

        if use_ulysses:
            packed = gather_forward_split_backward(
                packed,
                self.ulysses_group,
                dim=1,
                gather_sizes=cal_split_sizes(sequence_length, cp_size),
            )

        proj_out = self.pdd_proj_out[pdd_step_index]
        packed = self.norm_out(packed, temb, timestep_indices).to(_parameter_dtype(proj_out))
        return proj_out(packed).index_select(1, image_indices)


@dataclass
class MiniMaxH3ImageTrainingOutput:
    """Image flow-matching loss returned to the trainer."""

    loss: torch.Tensor


class MiniMaxH3ImageForTraining(MiniMaxH3ImageTransformer2DModel):
    """Add the flow-matching training objective on top of the diffusers structure."""

    def __init__(
        self,
        *args: object,
        loss_replay_seed: int | None = None,
        loss_replay_data_parallel_rank: int = 0,
        loss_replay_data_parallel_size: int = 1,
        **kwargs: object,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.loss_replay_seed = loss_replay_seed
        # Persistent buffer so the replay stream resumes correctly after checkpoint restore.
        # The annotation makes the dynamically registered buffer visible to static analysis.
        self.loss_replay_step: torch.Tensor
        self.register_buffer("loss_replay_step", torch.zeros((), dtype=torch.long), persistent=True)
        self.loss_replay_data_parallel_rank = loss_replay_data_parallel_rank
        self.loss_replay_data_parallel_size = loss_replay_data_parallel_size
        # Align with DiffSynth-Studio's MiniMax-H3-Image training schedule (shift=2.22).
        self.scheduler = FlowMatchScheduler("MiniMax-H3-Image")
        self.scheduler.set_timesteps(1000, training=True)

    # pylint: disable-next=arguments-differ,arguments-renamed
    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids_bits: torch.Tensor,
        image_indices: torch.Tensor,
        text_indices: torch.Tensor,
        pdd_step_index: int,
        update_mask: torch.Tensor,
        use_cache: bool = False,
        **_: object,
    ) -> MiniMaxH3ImageTrainingOutput:
        """Compute the flow-matching loss over generated image rows."""
        del use_cache, pdd_step_index  # head is bound to the sampled sigma, not to data
        generator = None
        if self.loss_replay_seed is not None:
            replay_step = int(self.loss_replay_step.item())
            seed = (
                self.loss_replay_seed
                + replay_step * self.loss_replay_data_parallel_size
                + self.loss_replay_data_parallel_rank
            )
            self.loss_replay_step += 1
            generator = torch.Generator("cpu").manual_seed(seed)
        timestep_id = torch.randint(0, len(self.scheduler.timesteps), (1,), generator=generator)
        timestep_value = self.scheduler.timesteps[timestep_id].to(dtype=hidden_states.dtype)

        # Select the PDD head bound to the sampled sigma, matching DiffSynth's
        # model_fn (argmin over the six sample sigmas). The head/sigma binding is
        # part of the distilled checkpoint semantics; a data-provided index
        # cannot know the internally sampled timestep.
        sample_sigmas = torch.tensor(MINIMAX_H3_IMAGE_SAMPLE_SIGMAS, dtype=torch.float32, device=timestep_value.device)
        sigma = timestep_value.float().reshape(1) / self.scheduler.num_train_timesteps
        pdd_step = int(torch.argmin((sample_sigmas - sigma).abs()).item())

        if generator is None:
            noise = torch.randn_like(hidden_states)
        else:
            noise = torch.randn(hidden_states.shape, generator=generator, dtype=hidden_states.dtype).to(
                hidden_states.device
            )
        noisy = self.scheduler.add_noise(hidden_states, noise, timestep_value)
        velocity_target = self.scheduler.training_target(hidden_states, noise, timestep_value)

        distinct_timesteps = torch.tensor(
            [
                1.0 - float(timestep_value) / self.scheduler.num_train_timesteps,
                IMGVID_COND_NOISE_AUG,
            ],
            dtype=torch.float32,
            device=hidden_states.device,
        )
        # The AdaLN timestep above tells the model that condition rows sit at
        # IMGVID_COND_NOISE_AUG (t = 1 - sigma, i.e. sigma = 1 - AUG ~ 0.001).
        # Noise those rows with the same sigma instead of the sampled one, so
        # the conditioning level the model sees matches the input it receives.
        image_ts = timestep_indices.to(hidden_states.device)[image_indices.to(hidden_states.device)]
        condition_rows = image_ts == 1
        if condition_rows.any():
            condition_sigma = 1.0 - IMGVID_COND_NOISE_AUG
            noisy = noisy.clone()
            noisy[:, condition_rows] = (1.0 - condition_sigma) * hidden_states[
                :, condition_rows
            ] + condition_sigma * noise[:, condition_rows]

        position_ids = position_ids_bits.view(torch.float32).to(hidden_states.device)
        # update_mask is aligned to image rows (N_img), not to the packed
        # sequence; validate explicitly to avoid silent row misalignment.
        if update_mask.shape != (hidden_states.shape[0], hidden_states.shape[1]):
            raise ValueError(
                f"`update_mask` must be `(batch, n_image_rows)` = "
                f"({hidden_states.shape[0]}, {hidden_states.shape[1]}), got {list(update_mask.shape)}."
            )
        mask = update_mask.to(hidden_states.device).unsqueeze(-1)

        prediction = super().forward(
            hidden_states=noisy,
            encoder_hidden_states=encoder_hidden_states,
            timestep=distinct_timesteps,
            timestep_indices=timestep_indices.to(hidden_states.device),
            token_tags=token_tags.to(hidden_states.device),
            position_ids=position_ids,
            image_indices=image_indices.to(hidden_states.device),
            text_indices=text_indices.to(hidden_states.device),
            pdd_step_index=pdd_step,
        )
        # The DiT emits a data-ward velocity (x0 = x_t + sigma * v). DiffSynth's
        # model_fn flips the sign to a noise-ward velocity so it matches the
        # flow-matching target `noise - x0`. Apply the same flip here.
        prediction = -prediction
        loss = F.mse_loss(prediction.float() * mask, velocity_target.float() * mask)
        loss = loss * self.scheduler.training_weight(timestep_value)
        return MiniMaxH3ImageTrainingOutput(loss=loss)
