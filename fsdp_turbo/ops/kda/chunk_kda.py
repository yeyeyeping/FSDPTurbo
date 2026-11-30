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

import torch

from fsdp_turbo.ops.registry import dispatch_op

from . import chunk_kda_eager  # noqa: F401

try:
    from . import chunk_kda_ascendc  # noqa: F401
except ImportError:
    pass
try:
    from . import chunk_kda_triton  # noqa: F401
except ImportError:
    pass


def chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *args: object,
    disable_recompute: bool | None = None,
    **kwargs: object,
) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Apply chunked Kimi Delta Attention using the configured implementation backend.

    When disable_recompute is None, use the backend default. A boolean
    controls reconstruction of KDA intermediates during the kernel backward.
    """
    if disable_recompute is not None:
        kwargs["disable_recompute"] = disable_recompute
    return dispatch_op("chunk_kda", q, k, v, g, beta, *args, **kwargs)


__all__ = ["chunk_kda"]
