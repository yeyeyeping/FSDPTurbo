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
"""Weight quantization cache for MXFP8 low-precision all-gather.

Caches the result of weight quantization across forward passes so the same
weight is not re-quantized every step. The cache is cleared before each
optimizer step via ``hook_optimizer_step``.
"""

import types
import warnings
from typing import Any, Callable

import torch

_weight_cache: dict[int, Any] = {}
_num_quantized: int = 0
_num_cache_hits: int = 0
_opt_hooked: bool = False


def cached_weight_quant(
    weight: torch.Tensor,
    quantizer: Callable[[torch.Tensor, Any], Any],
    *args,
    cache_source: torch.Tensor | None = None,
    **kwargs,
) -> Any:
    global _num_quantized, _num_cache_hits

    if not _opt_hooked:
        warnings.warn(
            "optimizer.step is not hooked, quantizer will be called without caching, "
            "which will impair the training performance"
        )
        return quantizer(weight, *args, **kwargs)

    source = weight if cache_source is None else cache_source
    key = (
        source.device,
        source.untyped_storage().data_ptr(),
        source.storage_offset(),
        tuple(source.shape),
        id(quantizer),
    )

    if key in _weight_cache:
        _num_cache_hits += 1
        return _weight_cache[key]

    result = quantizer(weight, *args, **kwargs)
    _weight_cache[key] = result
    _num_quantized += 1
    return result


def clear_weight_cache() -> None:
    global _num_quantized, _num_cache_hits
    for val in _weight_cache.values():
        if isinstance(val, torch.Tensor):
            val.untyped_storage().resize_(0)
        elif isinstance(val, tuple):
            for t in val:
                if isinstance(t, torch.Tensor):
                    t.untyped_storage().resize_(0)
    _weight_cache.clear()
    _num_quantized = 0
    _num_cache_hits = 0


def hook_optimizer_step(model, optimizer) -> None:
    global _opt_hooked
    if _opt_hooked:
        return

    original_step = optimizer.step

    def step_with_cache_clear(self, *args, **kwargs):
        clear_weight_cache()
        return original_step(*args, **kwargs)

    optimizer.step = types.MethodType(step_with_cache_clear, optimizer)
    _opt_hooked = True
