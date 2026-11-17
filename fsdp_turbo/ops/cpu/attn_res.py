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


@register_op('attn_res', 'cpu')
def attn_res_cpu(prefix_sum, block_residual, proj_weight, norm_weight, variance_epsilon):
    """Portable attention-residual implementation."""
    values = torch.cat((block_residual, prefix_sum.unsqueeze(1)), dim=1)
    values_float = values.float()
    variance = values_float.pow(2).mean(-1, keepdim=True)
    normalized = values_float * torch.rsqrt(variance + variance_epsilon)
    score_weight = norm_weight.float() * proj_weight.squeeze(0).float()
    scores = (normalized * score_weight).sum(-1)
    probabilities = scores.softmax(-1).unsqueeze(1)
    output = torch.matmul(probabilities, values_float).squeeze(1)
    return output.to(values.dtype)


__all__ = ['attn_res_cpu']
