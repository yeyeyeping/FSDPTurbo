# Copyright 2026 Black Forest Labs and The HuggingFace Team. All rights reserved.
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
#
# This file is adapted from the Apache-2.0 diffusers FLUX.3 implementation.

"""FLUX.3 Image Klein transformer and training objective.

Adapted from the Apache-2.0 diffusers FLUX.3 implementation. The module tree
and parameter names match the released diffusers checkpoint.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from fsdp_turbo.utils.log import print_rank

from .flow_match import Flux3FlowMatchScheduler


logger = logging.getLogger(__name__)


def _timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """Build the flipped cosine/sine timestep embedding used by FLUX.3."""
    half = dim // 2
    exponent = -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=timesteps.device)
    exponent = exponent / half
    emb = torch.exp(exponent)
    emb = timesteps[:, None].float() * emb[None, :]
    emb = torch.cat((torch.sin(emb), torch.cos(emb)), dim=-1)
    return torch.cat((emb[:, half:], emb[:, :half]), dim=-1)


class Flux3TimestepEmbedding(nn.Module):
    """Two-layer MLP applied to the sinusoidal timestep embedding."""

    def __init__(self, in_channels: int, time_embed_dim: int) -> None:
        """Initialize the projection layers without bias."""
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim, bias=False)
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim, bias=False)

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        """Project the timestep embedding."""
        return self.linear_2(F.silu(self.linear_1(sample)))


class Flux3Modulation(nn.Module):
    """Project one activated conditioning embedding into shift/scale/gate."""

    def __init__(self, dim: int) -> None:
        """Initialize the modulation projection."""
        super().__init__()
        self.linear = nn.Linear(dim, dim * 3, bias=False)

    def forward(self, temb: torch.Tensor) -> torch.Tensor:
        """Return the concatenated modulation tensor."""
        return self.linear(temb)


class Flux3RMSNorm(nn.Module):
    """RMSNorm that keeps the normalization math in FP32."""

    def __init__(self, dim: int, eps: float) -> None:
        """Initialize the learnable scale."""
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize the last dimension in FP32."""
        x_float = x.float()
        variance = x_float.pow(2).mean(dim=-1, keepdim=True)
        x_float = x_float * torch.rsqrt(variance + self.eps)
        return x_float * self.weight.float()


def _apply_rotary(x: torch.Tensor, rotary_emb: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Apply interleaved real RoPE to ``[batch, heads, seq, dim]``."""
    cos, sin = rotary_emb
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    x_real, x_imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
    x_rotated = torch.stack((-x_imag, x_real), dim=-1).flatten(3)
    return (x.float() * cos + x_rotated.float() * sin).to(x.dtype)


class Flux3Attention(nn.Module):
    """Multi-head self-attention with QK RMSNorm and RoPE."""

    def __init__(
        self,
        query_dim: int,
        heads: int,
        dim_head: int,
        eps: float,
        dropout: float = 0.0,
    ) -> None:
        """Initialize the attention projections."""
        super().__init__()
        self.heads = heads
        self.head_dim = dim_head
        inner_dim = heads * dim_head
        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(query_dim, inner_dim, bias=False)
        self.norm_q = Flux3RMSNorm(dim_head, eps)
        self.norm_k = Flux3RMSNorm(dim_head, eps)
        self.to_out = nn.ModuleList((nn.Linear(inner_dim, query_dim, bias=False), nn.Dropout(dropout)))

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Run non-causal self-attention."""
        # Normalize and rotate in [batch, heads, seq, dim], the reference FLUX.3
        # layout, so the QK-norm weight gradients reduce in the same order.
        query = self.to_q(hidden_states).unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
        key = self.to_k(hidden_states).unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
        value = self.to_v(hidden_states).unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
        query = self.norm_q(query)
        key = self.norm_k(key)
        if rotary_emb is not None:
            query = _apply_rotary(query, rotary_emb)
            key = _apply_rotary(key, rotary_emb)
        query = query.to(value.dtype)
        key = key.to(value.dtype)
        output = F.scaled_dot_product_attention(query, key, value)
        output = output.transpose(1, 2).flatten(2, 3)
        output = self.to_out[0](output)
        return self.to_out[1](output)


class Flux3FeedForward(nn.Module):
    """SwiGLU feed-forward block with a fused input projection."""

    def __init__(self, dim: int, mult: float = 3.0) -> None:
        """Initialize the gated feed-forward layers."""
        super().__init__()
        inner_dim = int(dim * mult)
        self.linear_in = nn.Linear(dim, inner_dim * 2, bias=False)
        self.linear_out = nn.Linear(inner_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the gated feed-forward transform."""
        hidden = self.linear_in(x)
        gate, value = hidden.chunk(2, dim=-1)
        return self.linear_out(F.silu(gate) * value)


class Flux3ModeTransformerBlock(nn.Module):
    """Per-mode transformer block with parallel attention and feed-forward."""

    def __init__(self, dim: int, heads: int, head_dim: int, mlp_ratio: float, eps: float) -> None:
        """Initialize the per-mode block."""
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.attn = Flux3Attention(dim, heads, head_dim, eps)
        self.ff = Flux3FeedForward(dim, mlp_ratio)

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb_mod: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Run the per-mode block."""
        shift, scale, gate = temb_mod.chunk(3, dim=-1)
        norm_hidden = self.norm(hidden_states)
        norm_hidden = (1.0 + scale) * norm_hidden + shift
        output = self.attn(norm_hidden, rotary_emb) + self.ff(norm_hidden)
        return hidden_states + gate * output


class Flux3SingleTransformerBlock(nn.Module):
    """Joint transformer block over text and image content tokens."""

    def __init__(self, dim: int, heads: int, head_dim: int, mlp_ratio: float, eps: float) -> None:
        """Initialize the joint block."""
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.attn = Flux3Attention(dim, heads, head_dim, eps)
        self.ff = Flux3FeedForward(dim, mlp_ratio)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb_mod: torch.Tensor,
        temb_mod_context: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the joint block and split text from content tokens."""
        shift, scale, gate = temb_mod.chunk(3, dim=-1)
        context_shift, context_scale, context_gate = temb_mod_context.chunk(3, dim=-1)

        norm_hidden = self.norm(hidden_states)
        norm_hidden = (1.0 + scale) * norm_hidden + shift
        norm_context = self.norm(encoder_hidden_states)
        norm_context = (1.0 + context_scale) * norm_context + context_shift

        # The reference FLUX.3 DiT orders joint tokens as image, image_cond, text.
        combined = torch.cat((norm_hidden, norm_context), dim=1)
        output = self.attn(combined, rotary_emb) + self.ff(combined)
        content_output, context_output = torch.split(
            output, (hidden_states.shape[1], encoder_hidden_states.shape[1]), dim=1
        )
        return encoder_hidden_states + context_gate * context_output, hidden_states + gate * content_output


class Flux3PosEmbed(nn.Module):
    """Four-axis rotary position embedding for image and text tokens."""

    def __init__(self, theta: int, axes_dim: tuple[int, ...]) -> None:
        """Store the RoPE base and per-axis dimensions."""
        super().__init__()
        self.theta = theta
        self.axes_dim = axes_dim

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cosine and sine tables for ``[seq, 4]`` position ids."""
        # Match the reference FLUX.3 implementation: build the frequency table
        # in float64 and only round the cos/sin values to float32.
        cos_parts = []
        sin_parts = []
        for axis, dim in enumerate(self.axes_dim):
            scale = torch.arange(0, dim, 2, dtype=torch.float64, device=ids.device) / dim
            freqs = torch.einsum("...i,j->...ij", ids[..., axis], 1.0 / (self.theta**scale))
            cos_parts.append(freqs.cos().float().repeat_interleave(2, dim=-1))
            sin_parts.append(freqs.sin().float().repeat_interleave(2, dim=-1))
        return torch.cat(cos_parts, dim=-1), torch.cat(sin_parts, dim=-1)


class Flux3AdaLayerNorm(nn.Module):
    """Adaptive layer norm conditioned on a per-token timestep embedding."""

    def __init__(self, dim: int, eps: float) -> None:
        """Initialize the output modulation and norm."""
        super().__init__()
        self.linear = nn.Linear(dim, dim * 2, bias=False)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)

    def forward(self, hidden_states: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        """Apply adaptive normalization."""
        scale, shift = self.linear(F.silu(temb)).chunk(2, dim=-1)
        return self.norm(hidden_states) * (1.0 + scale) + shift


@dataclass
class Flux3TransformerOutput:
    """Output container matching the diffusers transformer API."""

    sample: torch.Tensor


class Flux3Transformer2DModel(nn.Module):
    """FLUX.3 transformer with per-mode and joint attention blocks."""

    def __init__(
        self,
        in_channels: int = 128,
        cond_in_channels: int = 128,
        num_layers: int = 5,
        num_single_layers: int = 28,
        attention_head_dim: int = 128,
        num_attention_heads: int = 24,
        joint_attention_dim: int = 20480,
        timestep_channels: int = 256,
        mlp_ratio: float = 3.0,
        axes_dims_rope: tuple[int, ...] = (32, 32, 32, 32),
        rope_theta: int = 10000,
        eps: float = 1e-6,
        flow_map: bool = False,
        **_: Any,
    ) -> None:
        """Build the transformer module tree."""
        super().__init__()
        self.inner_dim = num_attention_heads * attention_head_dim
        self.timestep_channels = timestep_channels
        self.config = SimpleNamespace(
            in_channels=in_channels,
            cond_in_channels=cond_in_channels,
            num_layers=num_layers,
            num_single_layers=num_single_layers,
            attention_head_dim=attention_head_dim,
            num_attention_heads=num_attention_heads,
            joint_attention_dim=joint_attention_dim,
            flow_map=flow_map,
        )

        self.pos_embed = Flux3PosEmbed(rope_theta, axes_dims_rope)
        self.timestep_embedder = Flux3TimestepEmbedding(timestep_channels, self.inner_dim)
        self.target_timestep_embedder = Flux3TimestepEmbedding(timestep_channels, self.inner_dim) if flow_map else None

        modes = ("image", "image_cond")
        self.early_stream_modulations = nn.ModuleDict(
            {name: Flux3Modulation(self.inner_dim) for name in (*modes, "txt")}
        )
        self.single_stream_modulations = nn.ModuleDict(
            {name: Flux3Modulation(self.inner_dim) for name in (*modes, "txt")}
        )
        self.x_embedders = nn.ModuleDict(
            {
                "image": nn.Linear(in_channels, self.inner_dim, bias=False),
                "image_cond": nn.Linear(cond_in_channels, self.inner_dim, bias=False),
            }
        )
        self.context_embedder = nn.Linear(joint_attention_dim, self.inner_dim, bias=False)
        self.mode_blocks = nn.ModuleDict(
            {
                name: nn.ModuleList(
                    [
                        Flux3ModeTransformerBlock(
                            self.inner_dim, num_attention_heads, attention_head_dim, mlp_ratio, eps
                        )
                        for _ in range(num_layers)
                    ]
                )
                for name in modes
            }
        )
        self.txt_mode_blocks = nn.ModuleList(
            [
                Flux3ModeTransformerBlock(self.inner_dim, num_attention_heads, attention_head_dim, mlp_ratio, eps)
                for _ in range(num_layers)
            ]
        )
        self.single_transformer_blocks = nn.ModuleList(
            [
                Flux3SingleTransformerBlock(self.inner_dim, num_attention_heads, attention_head_dim, mlp_ratio, eps)
                for _ in range(num_single_layers)
            ]
        )
        self.norm_out = Flux3AdaLayerNorm(self.inner_dim, eps)
        self.proj_out = nn.Linear(self.inner_dim, in_channels, bias=False)
        self.gradient_checkpointing = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        img_ids: torch.Tensor,
        txt_ids: torch.Tensor,
        image_cond_hidden_states: torch.Tensor | None = None,
        image_cond_ids: torch.Tensor | None = None,
        target_timestep: torch.Tensor | None = None,
        return_dict: bool = True,
        **_: Any,
    ) -> Flux3TransformerOutput | tuple[torch.Tensor]:
        """Predict the flow velocity for the image tokens."""
        if hidden_states.dim() == 2:
            hidden_states = hidden_states.unsqueeze(0)
        if encoder_hidden_states.dim() == 2:
            encoder_hidden_states = encoder_hidden_states.unsqueeze(0)
        if image_cond_hidden_states is not None and image_cond_hidden_states.dim() == 2:
            image_cond_hidden_states = image_cond_hidden_states.unsqueeze(0)
        if (image_cond_hidden_states is None) != (image_cond_ids is None):
            raise ValueError("image_cond_hidden_states and image_cond_ids must be provided together.")
        if target_timestep is not None and not self.config.flow_map:
            raise ValueError("target_timestep is only supported by a flow-map transformer.")
        if self.config.flow_map and target_timestep is None:
            raise ValueError("target_timestep is required by a flow-map transformer.")

        batch_size, image_seq_len = hidden_states.shape[:2]
        dtype = hidden_states.dtype
        if timestep.dim() == 0:
            timestep = timestep.expand(batch_size)
        if target_timestep is not None and target_timestep.dim() == 0:
            target_timestep = target_timestep.expand(batch_size)

        # Follow the reference FLUX.3 DiT graph: embed the timestep per token for
        # every mode, add the flow-map target embedding per token, and let each
        # modulation apply its own SiLU. The math matches the per-sample form, but
        # this keeps every gradient reduction in the reference order.
        txt_seq_len = encoder_hidden_states.shape[1]

        def _per_token_temb(t_tokens: torch.Tensor) -> torch.Tensor:
            emb = _timestep_embedding(t_tokens.reshape(-1).to(dtype) * 1000.0, self.timestep_channels).to(dtype)
            return self.timestep_embedder(emb).view(batch_size, t_tokens.shape[1], -1)

        image_temb = _per_token_temb(timestep[:, None].expand(batch_size, image_seq_len))
        if image_cond_hidden_states is not None:
            cond_temb = _per_token_temb(
                torch.zeros(batch_size, image_cond_hidden_states.shape[1], dtype=dtype, device=hidden_states.device)
            )
        txt_temb = _per_token_temb(torch.zeros(batch_size, txt_seq_len, dtype=dtype, device=hidden_states.device))
        if target_timestep is not None:
            target_temb = self.target_timestep_embedder(
                _timestep_embedding(target_timestep.to(dtype) * 1000.0, self.timestep_channels).to(dtype)
            )[:, None, :]
            image_temb = image_temb + target_temb.expand(batch_size, image_seq_len, -1)
            if image_cond_hidden_states is not None:
                cond_temb = cond_temb + target_temb.expand(batch_size, image_cond_hidden_states.shape[1], -1)
            txt_temb = txt_temb + target_temb.expand(batch_size, txt_seq_len, -1)

        image_early_mod = self.early_stream_modulations["image"](F.silu(image_temb))
        if image_cond_hidden_states is not None:
            cond_early_mod = self.early_stream_modulations["image_cond"](F.silu(cond_temb))
        txt_early_mod = self.early_stream_modulations["txt"](F.silu(txt_temb))
        image_single_mod = self.single_stream_modulations["image"](F.silu(image_temb))
        if image_cond_hidden_states is not None:
            cond_single_mod = self.single_stream_modulations["image_cond"](F.silu(cond_temb))
        txt_single_mod = self.single_stream_modulations["txt"](F.silu(txt_temb))

        hidden_states = self.x_embedders["image"](hidden_states)
        if image_cond_hidden_states is not None:
            image_cond_hidden_states = self.x_embedders["image_cond"](image_cond_hidden_states)
        encoder_hidden_states = self.context_embedder(encoder_hidden_states)
        image_rotary = self.pos_embed(img_ids)
        if image_cond_hidden_states is not None:
            cond_rotary = self.pos_embed(image_cond_ids)
        txt_rotary = self.pos_embed(txt_ids)

        for depth, txt_block in enumerate(self.txt_mode_blocks):
            hidden_states = self.mode_blocks["image"][depth](hidden_states, image_early_mod, image_rotary)
            if image_cond_hidden_states is not None:
                image_cond_hidden_states = self.mode_blocks["image_cond"][depth](
                    image_cond_hidden_states, cond_early_mod, cond_rotary
                )
            encoder_hidden_states = txt_block(encoder_hidden_states, txt_early_mod, txt_rotary)

        if image_cond_hidden_states is not None:
            content_states = torch.cat((hidden_states, image_cond_hidden_states), dim=1)
            content_mod = torch.cat((image_single_mod, cond_single_mod), dim=1)
            joint_rotary = (
                torch.cat((image_rotary[0], cond_rotary[0], txt_rotary[0]), dim=0),
                torch.cat((image_rotary[1], cond_rotary[1], txt_rotary[1]), dim=0),
            )
        else:
            content_states = hidden_states
            content_mod = image_single_mod
            joint_rotary = (
                torch.cat((image_rotary[0], txt_rotary[0]), dim=0),
                torch.cat((image_rotary[1], txt_rotary[1]), dim=0),
            )

        for block in self.single_transformer_blocks:
            encoder_hidden_states, content_states = block(
                content_states,
                encoder_hidden_states,
                content_mod,
                txt_single_mod,
                joint_rotary,
            )

        hidden_states = content_states[:, :image_seq_len]
        output = self.proj_out(self.norm_out(hidden_states, image_temb))
        if not return_dict:
            return (output,)
        return Flux3TransformerOutput(sample=output)


@dataclass
class Flux3TrainingOutput:
    """Training output consumed by the FSDP trainers."""

    loss: torch.Tensor


class Flux3ForTraining(Flux3Transformer2DModel):
    """FLUX.3 transformer with the flow-map training objective.

    Every training-objective switch is a constructor argument, so the consumer
    keeps them in its own model configuration instead of the environment.
    """

    def __init__(
        self,
        *args: Any,
        loss_replay_seed: int | None = None,
        loss_replay_data_parallel_rank: int = 0,
        loss_replay_data_parallel_size: int = 1,
        num_sigma_steps: int = 16,
        enable_bsmntw_weight: bool = False,
        enable_deterministic_timestep: bool = False,
        enable_loss_replay_debug: bool = False,
        **kwargs: Any,
    ) -> None:
        """Initialize the transformer and its flow-map training objective.

        Args:
            loss_replay_seed: Base seed of the replayed noise draw; ``None`` draws fresh noise.
            loss_replay_data_parallel_rank: Data parallel rank that offsets the replayed seed.
            loss_replay_data_parallel_size: Data parallel size that separates replayed seeds.
            num_sigma_steps: Number of sigma intervals in the flow-map schedule.
            enable_bsmntw_weight: Scale the loss with the BSMNTW weight of the reference recipe.
            enable_deterministic_timestep: Derive the sigma step from the replay counter instead of
                sampling it at random. Requires ``loss_replay_seed``.
            enable_loss_replay_debug: Log the replayed sigma, noise and loss of every rank.

        Raises:
            ValueError: If ``enable_deterministic_timestep`` is set without ``loss_replay_seed``.
        """
        if enable_deterministic_timestep and loss_replay_seed is None:
            raise ValueError(
                "enable_deterministic_timestep requires loss_replay_seed: without a seed the replay "
                "counter never advances, so every step would use sigmas[0] (sigma=1.0)."
            )
        super().__init__(*args, **kwargs)
        self.loss_replay_seed = loss_replay_seed
        self.loss_replay_step = 0
        self.loss_replay_data_parallel_rank = loss_replay_data_parallel_rank
        self.loss_replay_data_parallel_size = loss_replay_data_parallel_size
        self.scheduler = Flux3FlowMatchScheduler(num_steps=num_sigma_steps)
        self.enable_bsmntw_weight = enable_bsmntw_weight
        self.enable_deterministic_timestep = enable_deterministic_timestep
        self.enable_loss_replay_debug = enable_loss_replay_debug

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        dtype: torch.dtype = torch.bfloat16,
        **kwargs: Any,
    ) -> "Flux3ForTraining":
        """Build the model and stream the diffusers safetensors into it."""
        model_path = Path(model_path)
        config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
        config = {key: value for key, value in config.items() if not key.startswith("_")}
        model = cls(**config, **kwargs).to(dtype=dtype)
        index_path = model_path / "diffusion_pytorch_model.safetensors.index.json"
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
            shard_names = sorted(set(weight_map.values()))
        else:
            shard_names = ["diffusion_pytorch_model.safetensors"]
        state = model.state_dict()
        for shard_name in shard_names:
            with safe_open(model_path / shard_name, framework="pt", device="cpu") as shard:
                for key in shard.keys():
                    state[key].copy_(shard.get_tensor(key))
        return model

    def _sample_noise(self, latents: torch.Tensor) -> torch.Tensor:
        """Draw reproducible noise when a replay seed is configured."""
        if self.loss_replay_seed is None:
            return torch.randn_like(latents)
        seed = (
            self.loss_replay_seed
            + self.loss_replay_step * self.loss_replay_data_parallel_size
            + self.loss_replay_data_parallel_rank
        )
        self.loss_replay_step += 1
        generator = torch.Generator("cpu").manual_seed(seed)
        noise = torch.randn(latents.shape, generator=generator, dtype=torch.float32)
        return noise.to(latents.device, latents.dtype)

    # Training consumes cached latents and returns the loss, so the signature differs
    # from Flux3Transformer2DModel.forward on purpose.
    def forward(  # pylint: disable=arguments-differ
        self,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        img_ids: torch.Tensor,
        txt_ids: torch.Tensor,
        image_cond_latents: torch.Tensor | None = None,
        image_cond_ids: torch.Tensor | None = None,
        use_cache: bool = False,
        **_: Any,
    ) -> Flux3TrainingOutput:
        """Compute the flow-map MSE loss for one cached sample."""
        del use_cache
        if latents.dim() == 2:
            latents = latents.unsqueeze(0)
        if prompt_embeds.dim() == 2:
            prompt_embeds = prompt_embeds.unsqueeze(0)
        if image_cond_latents is not None and image_cond_latents.dim() == 2:
            image_cond_latents = image_cond_latents.unsqueeze(0)
        batch_size = latents.shape[0]
        if self.enable_deterministic_timestep:
            step = (self.loss_replay_step * 37) % self.scheduler.num_steps
        else:
            step = int(torch.randint(0, self.scheduler.num_steps, (1,), dtype=torch.int64).item())
        sigma = self.scheduler.sigmas[step].to(latents.device)
        # DiffSynth exposes num_steps sigmas and clamps the next-sigma lookup
        # at the terminal grid point. Match that terminal behavior exactly.
        target_step = min(step + 1, self.scheduler.num_steps - 1)
        target_sigma = self.scheduler.sigmas[target_step].to(latents.device)

        noise = self._sample_noise(latents)
        noisy_latents = self.scheduler.add_noise(latents, noise, sigma).to(latents.dtype)
        target = self.scheduler.training_target(latents, noise).to(latents.dtype)
        timestep = sigma.expand(batch_size).to(latents.dtype)
        target_timestep = target_sigma.expand(batch_size).to(latents.dtype)

        prediction = super().forward(
            hidden_states=noisy_latents,
            encoder_hidden_states=prompt_embeds,
            timestep=timestep,
            img_ids=img_ids,
            txt_ids=txt_ids,
            image_cond_hidden_states=image_cond_latents,
            image_cond_ids=image_cond_ids,
            target_timestep=target_timestep,
            return_dict=False,
        )[0]
        loss = F.mse_loss(prediction.float(), target.float())
        if self.enable_bsmntw_weight:
            loss = loss * self.scheduler.training_weight(step).to(loss.device)
        if self.enable_loss_replay_debug:
            ranks = range(dist.get_world_size()) if dist.is_initialized() else 0
            print_rank(
                logger.info,
                f"loss replay step={step} sigma={float(sigma):.6f} "
                f"latent_sum={float(latents.float().sum()):.4f} "
                f"noise_sum={float(noise.float().sum()):.4f} loss={float(loss):.12f}",
                ranks=ranks,
            )
        return Flux3TrainingOutput(loss=loss)
