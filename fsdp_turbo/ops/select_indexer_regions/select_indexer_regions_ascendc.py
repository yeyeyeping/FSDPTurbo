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

"""AscendC IndexerRegionScore adapter; no dependency on model code."""

from functools import lru_cache
from importlib import import_module
import sys
from typing import Callable

import torch

from fsdp_turbo.ops.registry import register_op
from .select_indexer_regions_eager import select_indexer_regions_eager


@lru_cache(maxsize=1)
def _load_indexer_region_score() -> Callable:
    # Lazy loading leaves the package optional when the feature is disabled.
    try:
        package = import_module("cann_ops_transformer")
    except ImportError as error:
        raise ModuleNotFoundError("The CANN IndexerRegionScore bindings could not be loaded") from error
    operator = getattr(package, "indexer_region_score", None)
    if callable(operator):
        return operator
    # Full wheels also expose a per-operator module. Vendor wheels can expose
    # only the public top-level entry point, like the GBSA provider does.
    module_name = "cann_ops_transformer.ops.attention.indexer_region_score"
    try:
        module = import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name not in (module_name, "cann_ops_transformer.ops.attention", "cann_ops_transformer.ops"):
            raise  # Do not disguise a missing dependency inside an installed op.
        raise ModuleNotFoundError(
            "IndexerRegionScore Python binding is unavailable. "
            f"python={sys.executable}; cann_ops_transformer={getattr(package, '__file__', None)}. "
            "Build the migrated operator repository with `bash build.sh --torch_extension` "
            "(without --ops), then install its full cann_ops_transformer wheel using this "
            "Python's `python -m pip install --force-reinstall --no-deps <wheel>`. "
            "Sourcing the OPP package alone does not install Python bindings. "
            "If already installed, check whether PYTHONPATH selects an older package."
        ) from error
    except ImportError as error:
        raise ModuleNotFoundError("The CANN IndexerRegionScore bindings could not be loaded") from error
    operator = getattr(module, "indexer_region_score", None)
    if not callable(operator):
        raise ModuleNotFoundError("IndexerRegionScore Python binding is unavailable")
    return operator


@register_op("select_indexer_regions", "ascendc", devices=("npu",))
def select_indexer_regions_ascendc(
    query: torch.Tensor,
    weights: torch.Tensor,
    key_summary: torch.Tensor,
    query_start: int,
    region_size: int,
    topk: int,
) -> torch.Tensor:
    """Call the continuous BF16/FP16 kernel without paging or host tensor reads."""
    if query.dtype not in (torch.bfloat16, torch.float16):
        return select_indexer_regions_eager(query, weights, key_summary, query_start, region_size, topk)
    actual_kv_lengths = torch.full(
        (1,),
        query_start + query.shape[0],
        dtype=torch.int32,
        device=query.device,
    )
    _, selected = _load_indexer_region_score()(
        query.contiguous(),
        weights.float().contiguous(),
        key_summary.to(query.dtype).contiguous().unsqueeze(1),
        top_k=topk,
        actual_kv_lengths=actual_kv_lengths,
        mask_mode=3,
        head_scale=1.0,
        cache_mode=0,
        max_region_len=key_summary.shape[0],
        region_size=region_size,
        sort_mode=1,
    )
    return selected
