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
"""Device stream and event helpers, kept inside one API family."""

from __future__ import annotations

import torch


def device_stream_module(device_type: str):
    """Return the concrete device module (``torch.cuda`` or ``torch.npu``).

    Not ``torch.accelerator``: its generic ``torch.Stream`` is cast unchecked by
    the CUDA/NPU event bindings, which segfaults instead of raising.
    """
    return torch.get_device_module(device_type)


def _record_stream(tensor: torch.Tensor | None, stream) -> None:
    """Tie a tensor produced on the comm stream to the consuming stream."""
    if tensor is not None and stream is not None:
        tensor.record_stream(stream)
