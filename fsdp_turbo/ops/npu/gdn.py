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
"""NPU GDN core computation, independent of checkpoint replay and Training."""

import logging

import torch

from fsdp_turbo.ops.registry import register_op
from fsdp_turbo.utils.device import IS_FLA_NPU_AVAILABLE, IS_MINDSPEED_OPS_AVAILABLE
from fsdp_turbo.utils.log import log_warning_once


logger = logging.getLogger(__name__)


@register_op('chunk_gated_delta_rule', 'npu')
def chunk_gdn_npu(
    *args: object,
    implementation: str = 'auto',
    **kwargs: object,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Use AscendC with fla_npu and MindSpeed Ops, otherwise delegate to FLA."""
    if IS_FLA_NPU_AVAILABLE and IS_MINDSPEED_OPS_AVAILABLE:
        from fsdp_turbo.ops.npu.chunk_gdn_ascendc import chunk_gdn_ascendc

        return chunk_gdn_ascendc(*args, **kwargs)
    if implementation == 'ascendc':
        raise RuntimeError('AscendC GDN requires fla_npu and mindspeed_ops.')
    log_warning_once(logger, 'AscendC GDN is unavailable; attempting FLA fallback.')
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    return chunk_gated_delta_rule(*args, **kwargs)


@register_op('fused_recurrent_gated_delta_rule', 'npu')
def fused_recurrent_gdn_npu(*args: object, **kwargs: object) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Reuse FLA recurrent GDN for cache continuation on NPU tensors."""
    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule

    return fused_recurrent_gated_delta_rule(*args, **kwargs)


__all__ = [
    "chunk_gdn_npu",
    "fused_recurrent_gdn_npu",
]
