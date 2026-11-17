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
"""NPU backend of the DSA (lightning) indexer scoring operator.

Registers the fused Triton-Ascend implementation from
``fsdp_turbo.ops.triton.lightning_indexer_score``; arch35 devices (no cube-tile
support for this kernel) take the eager reference instead.
"""

from fsdp_turbo.ops.cpu.lightning_indexer_score import lightning_indexer_score_torch
from fsdp_turbo.ops.registry import register_op
from fsdp_turbo.ops.triton.lightning_indexer_score import lightning_indexer_score_triton
from fsdp_turbo.ops.triton.utils import is_arch35


@register_op("lightning_indexer_score", "npu")
def lightning_indexer_score_npu(
    q,
    pool_keys,
    weights,
    valid_candidates=None,
    scale=None,
):
    """Run DSA indexer scoring with the Triton-Ascend fast path."""
    if is_arch35():
        return lightning_indexer_score_torch(q, pool_keys, weights, valid_candidates, scale)
    return lightning_indexer_score_triton(q, pool_keys, weights, valid_candidates, scale)


__all__ = ["lightning_indexer_score_npu"]
