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
"""Loss operators with device dispatch."""

from fsdp_turbo.ops import dispatch_op


def cce_loss(hidden_states, head_weight, shift_labels, vocab_tile_size=4096, ignore_index=-100):
    """Compute summed linear cross-entropy for flattened, already-shifted tokens."""
    return dispatch_op(
        'cce_loss',
        hidden_states,
        head_weight,
        shift_labels,
        vocab_tile_size,
        ignore_index,
        device_type=hidden_states.device.type,
    )
