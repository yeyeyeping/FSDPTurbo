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

"""One pinned CPU buffer per AdamW swap batch: a single H2D and D2H per step."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from ..common.state_residency import StateResidency, SwapEntry


@dataclass(eq=False)
class SwapBatch:
    """Moments of one batch laid out as ``[exp_avg ... | exp_avg_sq ...]``.

    Every entry's canonical ``cpu_tensor`` is a view of ``cpu_flat`` and the
    update runs on views of ``device_flat``, whose storage exists only while
    the batch is resident; the entries' own device storage stays released.
    """

    group: dict
    params: tuple[torch.Tensor, ...]
    # Held so the entries (and the ids in the cache signature) outlive the batch.
    entries: tuple[tuple[SwapEntry, SwapEntry], ...]
    cpu_flat: torch.Tensor
    device_flat: torch.Tensor
    exp_avgs: list[torch.Tensor]
    exp_avg_sqs: list[torch.Tensor]
    ready: Any
    updated: Any
    copied: Any
    resident: bool = False
    inflight: bool = False

    @classmethod
    def build(
        cls,
        manager: StateResidency,
        group: dict,
        params: list[torch.Tensor],
        entries: list[tuple[SwapEntry, SwapEntry]],
    ) -> SwapBatch:
        shapes = [pair[0].local_tensor.shape for pair in entries]
        sample = entries[0][0].local_tensor
        total = sum(pair[0].local_tensor.numel() for pair in entries)
        cpu_flat = torch.empty(2 * total, dtype=sample.dtype, pin_memory=True)
        device_flat = torch.empty(2 * total, dtype=sample.dtype, device=sample.device)
        views: tuple[list[torch.Tensor], list[torch.Tensor]] = ([], [])
        offset = 0
        for shape, pair in zip(shapes, entries):
            count = pair[0].local_tensor.numel()
            for field, entry in enumerate(pair):
                start = field * total + offset
                manager.adopt_cpu_view(entry, cpu_flat.narrow(0, start, count).view(shape))
                views[field].append(device_flat.narrow(0, start, count).view(shape))
            offset += count
        # Views keep the storage object; its bytes come back on every prefetch.
        device_flat.untyped_storage().resize_(0)
        module = manager.backend_for(sample.device)[0]
        return cls(
            group,
            tuple(params),
            tuple(entries),
            cpu_flat,
            device_flat,
            *views,
            module.Event(),
            module.Event(),
            module.Event(),
        )

    def prefetch(self, manager: StateResidency) -> None:
        if self.resident:
            return
        module, h2d_stream, _ = manager.backend_for(self.device_flat.device)
        with module.stream(h2d_stream):
            self.device_flat.untyped_storage().resize_(self.device_flat.nbytes)
            self.device_flat.copy_(self.cpu_flat, non_blocking=True)
            self.ready.record(h2d_stream)
        self.resident = True

    def wait_ready(self, manager: StateResidency) -> None:
        manager.backend_for(self.device_flat.device)[0].current_stream().wait_event(self.ready)

    def offload(self, manager: StateResidency) -> None:
        module, _, d2h_stream = manager.backend_for(self.device_flat.device)
        self.updated.record(module.current_stream())
        with module.stream(d2h_stream):
            d2h_stream.wait_event(self.updated)
            self.cpu_flat.copy_(self.device_flat, non_blocking=True)
            self.copied.record(d2h_stream)
        self.inflight = True

    def release(self) -> None:
        """Free the device storage once its pending copy has landed."""
        if not self.resident:
            return
        pending = self.copied if self.inflight else self.ready
        if not pending.query():
            pending.synchronize()
        self.device_flat.untyped_storage().resize_(0)
        self.resident = self.inflight = False
