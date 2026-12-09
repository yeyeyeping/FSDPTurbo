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

"""Device-dispatched historical-region selection (non-differentiable)."""

import torch

from fsdp_turbo.ops.registry import dispatch_op

from . import select_indexer_regions_eager

from . import select_indexer_regions_ascendc  # noqa: F401


def select_indexer_regions(
    query: torch.Tensor,
    weights: torch.Tensor,
    key_summary: torch.Tensor,
    query_start: int,
    region_size: int,
    topk: int,
    *,
    force_eager: bool = False,
) -> torch.Tensor:
    """Return ascending logical IDs [G,T,K], padded with -1.

    Query is [T,G,H,D], weights [T,G,H], and summary [R,D]. Weights
    already contain the model's head scaling. Use ``force_eager`` when
    the caller has opted out of native selection. Selection has no gradient.
    """
    args = (query, weights, key_summary, query_start, region_size, topk)
    if force_eager:
        return select_indexer_regions_eager.select_indexer_regions_eager(*args)
    return dispatch_op("select_indexer_regions", *args)
