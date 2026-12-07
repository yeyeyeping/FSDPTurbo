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

"""Semantic mHC interfaces; native dependencies are loaded by implementations."""

import torch

from fsdp_turbo.ops.registry import dispatch_op

from . import mhc_eager, mhc_tilekernels  # noqa: F401

try:
    from . import mhc_ascendc  # noqa: F401
except ImportError:
    pass


def mhc_pre_sinkhorn(
    x: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    *,
    hc_mult: int = 4,
    num_iters: int = 20,
    hc_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    sequence_tile_size: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project and collapse streams using this call's Sinkhorn pre weights.

    x is [B,S,N,D], phi [N*N+2*N,N*D], alpha [3], bias [N*N+2*N].
    Returns h_in [B,S,D] in x.dtype and FP32 h_post [B,S,N] and
    h_res [B,S,N,N]. All four inputs receive gradients. AscendC sequence
    tiles bound saved activation memory; zero disables tiling.
    """
    return dispatch_op(
        "mhc_pre_sinkhorn",
        x,
        phi,
        alpha,
        bias,
        hc_mult=hc_mult,
        num_iters=num_iters,
        hc_eps=hc_eps,
        norm_eps=norm_eps,
        sequence_tile_size=sequence_tile_size,
    )


def mhc_pre_sinkhorn_premix(
    x: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    premix: torch.Tensor,
    *,
    hc_mult: int = 4,
    num_iters: int = 20,
    hc_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    sequence_tile_size: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project streams, compute Sinkhorn mixes and collapse with previous premix.

    x is [B,S,N,D]; phi is [N*N+2*N,N*D], alpha is [3], bias is
    [N*N+2*N] and premix is [B,S,N]. Returns h_in [B,S,D], h_post
    [B,S,N], h_res [B,S,N,N] and h_pre [B,S,N]. h_in retains x.dtype;
    coefficients compute in FP32. Backend selection reads args.ops via the registry.
    sequence_tile_size limits AscendC sequence chunks; zero disables tiling.
    """
    return dispatch_op(
        "mhc_pre_sinkhorn_premix",
        x,
        phi,
        alpha,
        bias,
        premix,
        hc_mult=hc_mult,
        num_iters=num_iters,
        hc_eps=hc_eps,
        norm_eps=norm_eps,
        sequence_tile_size=sequence_tile_size,
    )


def mhc_post(
    h_out: torch.Tensor,
    residual: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
) -> torch.Tensor:
    """Mix residual [B,S,N,D] and h_out [B,S,D], preserving h_out.dtype.

    h_post [B,S,N] and h_res [B,S,N,N] are FP32 coefficients;
    h_res axes are input stream then output stream. All four inputs have
    gradients. Backend selection reads args.ops via the registry, using default
    priority when unspecified and falling back when an implementation is missing.
    """
    return dispatch_op("mhc_post", h_out, residual, h_post, h_res)
