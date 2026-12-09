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

"""CSA region compression used by sparse attention indexers."""

import torch

from fsdp_turbo.ops.registry import dispatch_op

from . import csa_compress_regions_eager  # noqa: F401

try:
    from . import csa_compress_regions_triton  # noqa: F401
except ImportError:
    pass


def csa_compress_regions(index_k: torch.Tensor, index_z: torch.Tensor, region_size: int = 8) -> torch.Tensor:
    """Compress complete contiguous regions of [tokens, heads, proxy_dim].

    Return FP32 [tokens // region_size, heads, proxy_dim] summaries.
    Softmax is over tokens independently for each head and dimension.
    Incomplete trailing regions are discarded and receive zero gradient.
    Unlike the inference API, this training API does not quantize to FP8.
    """
    if not isinstance(region_size, int) or isinstance(region_size, bool) or region_size <= 0:
        raise ValueError("region_size must be a positive integer")
    if index_k.ndim != 3 or index_k.shape != index_z.shape:
        raise ValueError("index_k and index_z must have matching [tokens, heads, proxy_dim] shapes")
    if index_k.device != index_z.device:
        raise ValueError("index_k and index_z must be on the same device")
    if not index_k.is_floating_point() or not index_z.is_floating_point():
        raise TypeError("index_k and index_z must be floating point")
    if index_k.shape[1] == 0 or index_k.shape[2] == 0:
        raise ValueError("heads and proxy_dim must be positive")
    return dispatch_op("csa_compress_regions", index_k, index_z, region_size)
