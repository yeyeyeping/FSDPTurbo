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

"""H3 flow-matching schedule for MiniMax-H3-Image training."""

import torch


class FlowMatchScheduler:
    """Pinned H3 sigma schedule for Flow Matching training.

    ``MiniMax-H3-Image`` mirrors DiffSynth-Studio's ``FlowMatchScheduler`` with the
    ``MiniMax-H3-Image`` template (shift=2.22), which is the schedule the image
    checkpoint was distilled and trained on. ``MiniMax-H3`` keeps the original
    video/audio default (shift=12.0) for backward compatibility.
    """

    NUM_TRAIN_TIMESTEPS = 1000

    def __init__(self, template: str = "MiniMax-H3-Image") -> None:
        """Initialize the flow-matching schedule with CPU timestep lookup."""
        if template not in ("MiniMax-H3", "MiniMax-H3-Image"):
            raise ValueError(f"Unsupported template: {template!r}.")
        self.template = template
        self.num_train_timesteps = self.NUM_TRAIN_TIMESTEPS
        self.set_timesteps_fn = (
            self.set_timesteps_minimax_h3 if template == "MiniMax-H3" else self.set_timesteps_minimax_h3_image
        )

    @classmethod
    def _shifted_sigmas(
        cls, num_inference_steps: int, denoising_strength: float, shift: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build shifted sigmas and corresponding diffusion timesteps."""
        base = torch.linspace(denoising_strength, 0.0, num_inference_steps + 1, dtype=torch.float32)[:-1]
        sigmas = shift * base / (1 + (shift - 1) * base)
        timesteps = sigmas * cls.NUM_TRAIN_TIMESTEPS
        return (sigmas, timesteps)

    @staticmethod
    def set_timesteps_minimax_h3(
        num_inference_steps: int = 50, denoising_strength: float = 1.0, shift: float = 12.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """MiniMax-H3 video/audio schedule (shift=12.0)."""
        return FlowMatchScheduler._shifted_sigmas(num_inference_steps, denoising_strength, shift)

    @staticmethod
    def set_timesteps_minimax_h3_image(
        num_inference_steps: int = 50, denoising_strength: float = 1.0, shift: float = 2.22
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """MiniMax-H3-Image schedule (shift=2.22), matching DiffSynth-Studio."""
        return FlowMatchScheduler._shifted_sigmas(num_inference_steps, denoising_strength, shift)

    def set_training_weight(self) -> None:
        """Normalize timestep-dependent weights for the training schedule."""
        steps = self.num_train_timesteps
        x = self.sigmas * steps
        y = torch.exp(-2 * ((x - steps / 2) / steps) ** 2)
        y_shifted = y - y.min()
        bsmntw_weighing = y_shifted * (steps / y_shifted.sum())
        if len(self.timesteps) != steps:
            bsmntw_weighing = bsmntw_weighing * (len(self.timesteps) / steps)
            bsmntw_weighing = bsmntw_weighing + bsmntw_weighing[1]
        self.linear_timesteps_weights = bsmntw_weighing

    def set_timesteps(
        self, num_inference_steps: int = 100, denoising_strength: float = 1.0, training: bool = False, **kwargs: float
    ) -> None:
        """Set diffusion timesteps and optional training weights."""
        self.sigmas, self.timesteps = self.set_timesteps_fn(
            num_inference_steps=num_inference_steps, denoising_strength=denoising_strength, **kwargs
        )
        if training:
            self.set_training_weight()
            self.training = True
        else:
            self.training = False

    def add_noise(self, original_samples: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        """Interpolate between clean samples and noise at a diffusion timestep."""
        if isinstance(timestep, torch.Tensor):
            timestep = timestep.cpu()
        timestep_id = torch.argmin((self.timesteps - timestep).abs())
        sigma = self.sigmas[timestep_id]
        sample = (1 - sigma) * original_samples + sigma * noise
        return sample

    def training_target(self, sample: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        """Return the flow-matching target velocity (independent of ``timestep``)."""
        del timestep  # flow-matching target is sigma-independent by construction
        return noise - sample

    def training_weight(self, timestep: torch.Tensor) -> torch.Tensor:
        """Look up the loss weight for a diffusion timestep."""
        timestep_id = torch.argmin((self.timesteps - timestep.to(self.timesteps.device)).abs())
        weights = self.linear_timesteps_weights[timestep_id]
        return weights
