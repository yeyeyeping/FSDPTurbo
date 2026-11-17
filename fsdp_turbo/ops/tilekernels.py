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

"""Semantic entry points for explicitly enabled TileKernels operators."""

import torch

from fsdp_turbo.ops.registry import dispatch_op


def tilekernels_mhc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    """Compute mHC post and its four first-order gradients via the registry.

    The owning block's switch selects this entry point, without shape-based
    fallback. NPU uses TileKernels; CPU provides a differentiable reference.
    Unsupported NPU inputs or missing dependencies fail explicitly.
    """
    return dispatch_op("tilekernels_mhc_post", x, residual, post, comb, device_type=residual.device.type)


def tilekernels_engram_gate(
    hidden: torch.Tensor,
    kv: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    eps: float,
    clamp_value: float,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run TileKernels Engram residual gating over precomputed packed KV."""
    return dispatch_op(
        "tilekernels_engram_gate",
        hidden,
        kv,
        query_weight,
        key_weight,
        eps,
        clamp_value,
        token_mask,
        device_type=hidden.device.type,
    )
