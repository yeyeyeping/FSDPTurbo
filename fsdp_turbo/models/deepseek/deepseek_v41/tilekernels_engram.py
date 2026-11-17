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

"""Engram specialization using the TileKernels gate backend."""

import torch

from fsdp_turbo.ops.tilekernels import tilekernels_engram_gate

from .engram import Engram


class TileKernelsEngram(Engram):
    """Reuse reference lookup and WKV projection, replacing only residual gating."""

    def forward(
        self,
        x: torch.Tensor,
        hash_ids: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fetch n-grams, project packed KV and apply TileKernels gating."""
        memory = self.embed(hash_ids).flatten(-2).to(dtype=x.dtype)
        kv = self.wkv(memory)
        return tilekernels_engram_gate(
            x,
            kv,
            self.q_weight,
            self.k_weight,
            self.eps,
            self.clamp_value,
            token_mask,
        )
