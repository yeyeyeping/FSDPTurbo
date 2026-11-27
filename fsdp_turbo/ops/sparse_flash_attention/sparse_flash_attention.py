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

"""Backend-dispatched sparse flash attention over selected keys."""

import torch

from fsdp_turbo.ops.registry import dispatch_op

from . import sparse_flash_attention_eager  # noqa: F401

try:  # NPU backends import torch_npu; skip them where it is unavailable
    from . import sparse_flash_attention_ascendc  # noqa: F401
except ImportError:
    pass

# rightDownCausal: the causal triangle anchored at the bottom right, matching
# the NPU operator's sparse_mode=3.
SFA_SPARSE_MODE_CAUSAL = 3


def sparse_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    rope_head_dim: int = 0,
    query_rope: torch.Tensor | None = None,
    key_rope: torch.Tensor | None = None,
    sparse_mode: int = SFA_SPARSE_MODE_CAUSAL,
    *,
    cu_seqlens: torch.Tensor | None = None,
    return_softmax_stats: bool = False,
    query_offset: int | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Attend over the indexer's selected keys without building a dense mask.

    query is the absorbed [B, S, N, kv_lora_rank]; key/value the shared latent
    [B, KV, 1, kv_lora_rank]; topk_indices [B, S, topk] with -1 for unused slots.
    ``S <= KV`` is the KV-AllGather prefix (causal suffix of the key sequence;
    BSND indices are positions in the key block). int32 ``cu_seqlens=[0,...,T]``
    switches Q/K/V, RoPE and indices to unpadded TND, where each row's indices
    are local to its own sequence. Requested stats are returned detached in FP32,
    shaped [B,S,H] (BSND) or [T,H] (TND).

    ``query_offset`` is the global position of the first query row when the
    key block is a longer causal prefix; ``sparse_mode=3`` already aligns the
    kernel, and the reference path validates the suffix alignment. Backend
    selection follows ``register_op`` (override it with the ``ops`` config).
    """
    return dispatch_op(
        "sparse_flash_attention",
        query,
        key,
        value,
        topk_indices,
        softmax_scale,
        rope_head_dim=rope_head_dim,
        query_rope=query_rope,
        key_rope=key_rope,
        sparse_mode=sparse_mode,
        cu_seqlens=cu_seqlens,
        return_softmax_stats=return_softmax_stats,
        query_offset=query_offset,
    )
