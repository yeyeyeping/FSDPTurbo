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
from fsdp_turbo.ops import dispatch_op


def npu_fusion_attention(query, key, value, *, head_num, atten_mask=None, scale, keep_prob=1.0):
    """
    Fused attention with automatic device dispatch (BNSD layout).

    Args:
        query / key / value: [batch, heads, seq, dim] tensors (already padded
            to a common head dim and made contiguous by the caller).
        head_num: number of attention heads.
        atten_mask: boolean mask, True == masked out; None for full attention.
        scale: softmax scale.
        keep_prob: 1 - dropout probability.

    Returns:
        Attention output, [batch, heads, seq, dim].
    """
    return dispatch_op('npu_fusion_attention', query, key, value, head_num, atten_mask, scale, keep_prob)
