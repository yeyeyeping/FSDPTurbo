# Copyright 2026 Huawei Technologies Co., Ltd.
#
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

"""Causal region attention scores with a fused logsumexp reduction."""

import torch

from fsdp_turbo.ops.registry import dispatch_op

from . import region_attention_logsumexp_eager  # noqa: F401

try:
    from . import region_attention_logsumexp_triton  # noqa: F401
except ImportError:
    pass


def region_attention_logsumexp(
    query: torch.Tensor,
    region_keys: torch.Tensor,
    query_start: int,
) -> torch.Tensor:
    """Return FP32 [query, group, region] logsumexp scores.

    ``query`` is [C,G,H,D] and ``region_keys`` is [R,T,G,D]. Regions
    starting at or after ``absolute_query // T`` receive negative infinity.
    Eager supports autograd, while the Triton kernel is forward-only. Callers
    that use the scores as fixed targets should disable gradient recording.
    """
    if query.ndim != 4 or region_keys.ndim != 4:
        raise ValueError("Region attention Q and region K must be four-dimensional")
    if not region_keys.shape[1] or not all(query.shape[1:]):
        raise ValueError("Region attention requires positive region width, group count, head count and head dimension")
    if query.shape[1] != region_keys.shape[2] or query.shape[3] != region_keys.shape[3]:
        raise ValueError("Region attention Q/K group or head dimensions do not match")
    if query.device != region_keys.device or query_start < 0:
        raise ValueError("Region attention Q/K must share a device and have a valid query start")
    return dispatch_op("region_attention_logsumexp", query, region_keys, query_start)
