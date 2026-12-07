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

"""Single-stage LTX-2.5 I2AV flow-matching objective for post-connector caches."""

import math
from functools import lru_cache
from typing import NamedTuple

import torch
from torch.utils._pytree import register_dataclass

from .ltx2_dit import LTXModel, TransformerArgs


register_dataclass(TransformerArgs)


@lru_cache(maxsize=1)
def _training_schedule() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sigmas = torch.linspace(1, 0, 1001, device="cpu", dtype=torch.float32)[:-1]
    shift = math.exp(2.05)
    sigmas = shift / (shift + (1 / sigmas - 1))
    sigmas = 1 - (1 - sigmas) / ((1 - sigmas[-1]) / 0.9)
    timesteps = sigmas * 1000
    weights = torch.exp(-2 * ((timesteps - 500) / 1000) ** 2)
    weights = weights - weights.min()
    return sigmas, timesteps, weights * (1000 / weights.sum())


class LTX25Output(NamedTuple):
    """Weighted batch loss and the two streams' predicted velocities."""

    loss: torch.Tensor
    video_pred: torch.Tensor
    audio_pred: torch.Tensor


def _noisy_latents(
    clean: torch.Tensor, noise: torch.Tensor | None, amounts: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if noise is None:
        noise = torch.randn_like(clean)
    noisy = torch.cat(
        [
            (1 - amount) * sample + amount * eps
            for amount, sample, eps in zip(amounts, clean.split(1), noise.split(1), strict=True)
        ]
    )
    return noisy, noise - clean


class LTX25ForTraining(torch.nn.Module):
    """Train the joint DiT on cached first-frame, video, audio and text features."""

    _checkpoint_conversion_mapping = {r"^model\.diffusion_model\.": "transformer."}

    def __init__(self, transformer: LTXModel) -> None:
        super().__init__()
        self.transformer = transformer

    def forward(
        self,
        video_latents: torch.Tensor,
        first_frame_latents: torch.Tensor,
        video_positions: torch.Tensor,
        video_keyframes_mask: torch.Tensor,
        video_fps_numerator: torch.Tensor,
        video_fps_denominator: torch.Tensor,
        video_prompt_embeds: torch.Tensor,
        audio_latents: torch.Tensor,
        audio_positions: torch.Tensor,
        audio_prompt_embeds: torch.Tensor,
        prompt_attention_mask: torch.Tensor,
        sigma: torch.Tensor | None = None,
        video_noise: torch.Tensor | None = None,
        audio_noise: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> LTX25Output:
        """Predict velocities for both streams; score all tokens including the conditioned first frame.

        Latents are patchified [batch, tokens, channels]. Video time bounds are in frames,
        audio bounds in 16 kHz samples. Optional per-sample sigma and noise fix the draw.
        """
        sigmas, times, weights = _training_schedule()
        if sigma is None:
            indices = torch.randint(len(times), (video_latents.size(0),), device="cpu")
            sigma = times[indices].to(device=video_latents.device, dtype=torch.bfloat16).float() / 1000.0
        sigma = sigma.to(video_latents.device, torch.float32).reshape(-1)
        if sigma.numel() != video_latents.size(0):
            raise ValueError("Expected one sigma per sample")
        rounded = (sigma.detach() * 1000).to(torch.bfloat16).cpu().float()
        indices = (times[None, :] - rounded[:, None]).abs().argmin(1)
        amounts = sigmas[indices]
        noisy_video, video_target = _noisy_latents(video_latents, video_noise, amounts)
        noisy_audio, audio_target = _noisy_latents(audio_latents, audio_noise, amounts)

        count = first_frame_latents.size(1)
        if not 0 < count <= video_latents.size(1) or video_latents.size(1) % count:
            raise ValueError("Expected one complete first frame of video tokens")
        video_times = sigma[:, None].expand(-1, video_latents.size(1)).clone()
        video_times[:, :count] = 0
        positions = video_positions.float().clone()
        fps = video_fps_numerator.float() / video_fps_denominator.float()
        positions[:, 0] /= fps.reshape((-1,) + (1,) * (positions.ndim - 2))
        video_pred, audio_pred = self.transformer(
            video_latents=torch.cat((first_frame_latents, noisy_video[:, count:]), dim=1),
            video_positions=positions,
            video_context=video_prompt_embeds,
            video_timesteps=video_times,
            video_keyframes_mask=video_keyframes_mask,
            audio_latents=noisy_audio,
            audio_positions=audio_positions.float() / 16000,
            audio_context=audio_prompt_embeds,
            audio_timesteps=sigma[:, None].expand(-1, audio_latents.size(1)),
            sigma=sigma,
            context_mask=None if prompt_attention_mask.all() else prompt_attention_mask.to(torch.int64),
        )
        video_loss = (video_pred.float() - video_target.float()).square().mean((1, 2))
        audio_loss = (audio_pred.float() - audio_target.float()).square().mean((1, 2))
        loss = ((video_loss + audio_loss) * weights[indices].to(video_loss.device)).mean()
        return LTX25Output(loss, video_pred, audio_pred)
