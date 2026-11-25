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

"""Backend-dispatched interface for compressed-key Lightning Indexer V2."""

import torch

from fsdp_turbo.ops.registry import dispatch_op

from . import lightning_indexer_v2_eager  # noqa: F401

try:
    from . import lightning_indexer_v2_ascendc  # noqa: F401
except ImportError:
    pass


def lightning_indexer_v2(
    query: torch.Tensor,
    compressed_kv: torch.Tensor,
    weights: torch.Tensor,
    *,
    topk: int,
    compress_ratio: int,
    layout: str = "BSND",
) -> torch.Tensor:
    """Select full-sequence compressed keys using the original BSND contract.

    Q[B,S,H,D], KV[B,K,D], W[B,S,H] produce int32[B,S,topk], padded
    with -1. Layout is passed to native metadata and computation. Other
    layouts are not implemented by this wrapper. Selection has no gradient.
    """
    if layout != "BSND":
        raise NotImplementedError("Compressed-key selection currently implements only BSND")
    if topk < 0 or compress_ratio < 1:
        raise ValueError("topk must be non-negative and compress_ratio positive")
    return dispatch_op(
        "lightning_indexer_v2",
        query,
        compressed_kv,
        weights,
        topk,
        compress_ratio=compress_ratio,
        layout=layout,
    )
