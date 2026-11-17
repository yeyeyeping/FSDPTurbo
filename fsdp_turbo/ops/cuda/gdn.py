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

from fsdp_turbo.ops.registry import register_op


@register_op("chunk_gated_delta_rule", "cuda")
def chunk_gdn_cuda(*args: object, **kwargs: object) -> tuple[torch.Tensor | None, ...]:
    """Call FLA chunk GDN through the active FLA backend."""
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    return chunk_gated_delta_rule(*args, **kwargs)


@register_op("fused_recurrent_gated_delta_rule", "cuda")
def fused_recurrent_gdn_cuda(*args: object, **kwargs: object) -> tuple[torch.Tensor | None, ...]:
    """Call FLA recurrent GDN while leaving backend selection to FLA."""
    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule

    return fused_recurrent_gated_delta_rule(*args, **kwargs)


__all__ = [
    "chunk_gdn_cuda",
    "fused_recurrent_gdn_cuda",
]
