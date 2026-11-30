# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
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

"""Muon momentum kept in each parameter's device ``muon_buffer``."""

from __future__ import annotations

import torch

from ...common.state_residency import local_of
from ..algorithm import update_flat_momentum, update_momentum_foreach
from .base import STATE_KEY, FlatGroup, MuonState


class ResidentMuonState(MuonState):
    """Lifetime groups over device-resident momentum.

    Gradients are still packed per group so inputs share one workspace; there
    is no CPU copy, so momentum H2D, D2H and reaping do nothing.
    """

    def _update_group(self, group: FlatGroup) -> None:
        buffers = []
        for slot in group.slots:
            state = self._optimizer_state[slot.param]
            if STATE_KEY not in state:
                state[STATE_KEY] = torch.zeros_like(slot.param.grad)
            buffers.append(local_of(state[STATE_KEY]).reshape(-1))
        if len(group.slots) == 1:
            gradient = local_of(group.slots[0].param.grad).reshape(-1)
            group.ns_single = update_flat_momentum(
                buffers[0], gradient, momentum=group.momentum, nesterov=group.nesterov
            )
            return
        gradients = [group.work_flat.narrow(0, slot.offset, slot.numel) for slot in group.slots]
        update_momentum_foreach(buffers, gradients, momentum=group.momentum, nesterov=group.nesterov)
