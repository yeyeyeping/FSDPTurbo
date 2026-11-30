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

"""Triton Ascend KDA implementation and context-parallel entry."""

import torch
from triton_ascend_kernels.attention.fla.kda.chunk import chunk_kda as _chunk_kda

from fsdp_turbo.ops.registry import register_op


@register_op("chunk_kda", "triton", devices=("npu",))
def chunk_kda_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *args: object,
    **kwargs: object,
) -> tuple[torch.Tensor | None, ...]:
    """Run Triton KDA, applying beta sigmoid outside the kernel when needed."""
    if kwargs.get("cp_context") is not None:
        from triton_ascend_kernels.attention.fla.kda import chunk_kda as chunk_kda_cp

        from fsdp_turbo.ops.kcp import _ensure_triton_driver

        _ensure_triton_driver()
        return chunk_kda_cp(q, k, v, g, beta, *args, **kwargs)
    if kwargs.get("use_beta_sigmoid_in_kernel", False):
        beta = torch.sigmoid(beta.float()).to(beta.dtype)
        if kwargs.get("allow_neg_eigval", False):
            beta = beta * 2
        kwargs["use_beta_sigmoid_in_kernel"] = False
        kwargs["allow_neg_eigval"] = False
    return _chunk_kda(q, k, v, g, beta, *args, **kwargs)
