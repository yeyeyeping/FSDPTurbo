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

"""DS4.1 Engram variant wired to the fused operator through the ops layer."""

import torch

from fsdp_turbo.ops.engram import fused_engram_wkv

from .engram import Engram


class FusedEngram(Engram):
    """Engram variant whose wkv gating runs through the fused NPU kernels."""

    def forward(self, x: torch.Tensor, hash_ids: torch.Tensor, token_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Fetch n-grams and apply the fused projection and residual gate."""
        memory = self.embed(hash_ids).flatten(-2).to(dtype=x.dtype)
        return fused_engram_wkv(
            x,
            memory,
            self.wkv.weight,
            self.k_weight,
            self.q_weight,
            clamp_value=self.clamp_value,
            eps=self.eps,
            token_mask=token_mask,
        )
