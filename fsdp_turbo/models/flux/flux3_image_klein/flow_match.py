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

"""FLUX.3 Image Klein flow-matching schedule."""

import torch


class Flux3FlowMatchScheduler:
    """Flow-map sigma schedule used by the step-distilled FLUX.3 checkpoint."""

    def __init__(self, num_steps: int = 16, alpha: float = 6.93) -> None:
        """Build the official FLUX.3 flow-map schedule and its terminal zero.

        Args:
            num_steps: Number of sigma intervals, matching the distillation step count.
            alpha: Sharpness of the flow-map transform applied to the linear grid.
        """
        self.num_steps = num_steps
        self.alpha = alpha
        # Keep the schedule on CPU even when the model is built under a meta
        # device context for FSDPTraining's meta initialization path.
        t = torch.linspace(1.0, 0.0, num_steps + 1, dtype=torch.float32, device="cpu")
        self.sigmas = alpha * t / (1.0 + (alpha - 1.0) * t)
        self.timesteps = self.sigmas * 1000.0

    def add_noise(self, clean: torch.Tensor, noise: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """Interpolate clean latents toward noise at ``sigma``."""
        return (1.0 - sigma) * clean.float() + sigma * noise.float()

    def training_target(self, clean: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Return the constant flow velocity from clean latents to noise."""
        return noise.float() - clean.float()

    def training_weight(self, step: int) -> torch.Tensor:
        """Return the BSMNTW weight the reference FLUX.3 recipe applies to the loss."""
        if not hasattr(self, "_bsmntw"):
            steps = 1000
            x = self.sigmas[: self.num_steps] * steps
            y = torch.exp(-2.0 * ((x - steps / 2) / steps) ** 2)
            y = y - y.min()
            weight = y * (steps / y.sum())
            if len(x) != steps:
                weight = weight * (len(x) / steps)
                weight = weight + weight[1]
            self._bsmntw = weight
        return self._bsmntw[step]
