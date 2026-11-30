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

"""Optimizer state kept in pinned CPU memory, with device-resident copies for checkpoint I/O.

Each optimizer moves its state between CPU and device in its own flat
buffers per step; :class:`StateResidency` only owns the per-parameter CPU
copies those buffers adopt and the checkpoint-time materialization.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, MutableMapping
from dataclasses import dataclass
from types import ModuleType
from typing import cast

import torch
from torch.distributed.tensor import DTensor, Replicate as Replicate, Shard as Shard


def local_of(tensor: torch.Tensor) -> torch.Tensor:
    """Return the rank-local tensor backing a Tensor or DTensor."""
    if isinstance(tensor, DTensor):
        return tensor.to_local()
    return tensor


def detached_state_dict(checkpoint: dict[str, object]) -> dict[str, object]:
    """Copy state tensors and param groups so the snapshot outlives materialized storage."""
    checkpoint["state"] = {
        index: {
            key: value.detach().clone() if isinstance(value, torch.Tensor) else copy.deepcopy(value)
            for key, value in state.items()
        }
        for index, state in checkpoint["state"].items()
    }
    checkpoint["param_groups"] = copy.deepcopy(checkpoint["param_groups"])
    return checkpoint


@dataclass
class SwapEntry:
    """One optimizer-state field and its persistent CPU canonical copy.

    The state tensor stays in the optimizer state; ``local_tensor`` is its
    rank-local part, whose device storage is released outside checkpoint
    I/O. ``cpu_tensor`` may be a view into an optimizer's shared flat buffer.
    """

    local_tensor: torch.Tensor
    cpu_tensor: torch.Tensor
    nbytes: int
    resident: bool = False


class StateResidency:
    """Pinned CPU copies of optimizer-state fields, and their materialization for checkpoint I/O."""

    def __init__(self, optimizer_state: MutableMapping[torch.Tensor, dict[str, object]]) -> None:
        """Bind optimizer state without allocating streams or state buffers."""
        self._optimizer_state = optimizer_state
        # Streams come from the entry's device module, including CPU shims.
        self._accel_backend: tuple[ModuleType, torch.Stream, torch.Stream] | None = None
        self.entries: dict[tuple[int, str], SwapEntry] = {}
        self._materialize_depth = 0

    @property
    def is_materialized(self) -> bool:
        """Whether checkpoint contexts currently require resident entry state."""
        return self._materialize_depth > 0

    def resume_materialization(self, previous: StateResidency) -> None:
        """Hydrate replacement entries and inherit all open checkpoint contexts.

        Call after registering the replacement's entries. ``previous`` remains
        untouched; enclosing contexts evict through the optimizer's current
        residency, preserving nested loads and outermost-exit semantics.
        """
        if previous.is_materialized:
            self.materialize_all()
            self._materialize_depth = previous._materialize_depth

    def backend_for(self, device: torch.device) -> tuple[ModuleType, torch.Stream, torch.Stream]:
        """Return the lazily created device module and H2D/D2H streams."""
        backend = self._accel_backend
        if backend is None:
            module = torch.get_device_module(device.type)
            backend = (module, module.Stream(), module.Stream())
            self._accel_backend = backend
        return backend

    def ensure_state(
        self,
        p: torch.nn.Parameter,
        key: str,
        *,
        init: Callable[[], torch.Tensor] | None = None,
    ) -> SwapEntry:
        """Create a state shell and pinned canonical copy, then release storage.

        Fresh states use ``init`` or ``zeros_like(p.grad)`` and a zero CPU
        copy. Existing states are copied to CPU without reinitialization.
        """
        entry_key = (id(p), key)
        entry = self.entries.get(entry_key)
        if entry is not None:
            return entry

        state = self._optimizer_state[p]
        fresh = key not in state
        if fresh:
            state[key] = init() if init is not None else torch.zeros_like(p.grad)
        local = local_of(cast(torch.Tensor, state[key]))

        cpu_tensor = torch.empty_like(local, pin_memory=True, device="cpu")
        if fresh:
            cpu_tensor.zero_()
        else:
            cpu_tensor.copy_(local)  # Host-sync adoption, once per entry.
        entry = SwapEntry(
            local_tensor=local,
            cpu_tensor=cpu_tensor,
            nbytes=local.numel() * local.element_size(),
            resident=True,
        )
        self.entries[entry_key] = entry
        self._release_device_storage(entry)
        return entry

    def adopt_cpu_view(self, entry: SwapEntry, view: torch.Tensor) -> None:
        """Move an idle entry's canonical CPU copy into ``view`` of a shared pinned buffer."""
        view.copy_(entry.cpu_tensor)
        entry.cpu_tensor = view

    def drop_state(self, param: torch.nn.Parameter, key: str) -> None:
        """Forget a checkpoint-only field and release its storage."""
        entry = self.entries.pop((id(param), key), None)
        if entry is not None:
            self._release_device_storage(entry)

    def materialize_all(self) -> None:
        """Make all entries device-resident and host-synchronized for saving.

        Only the outermost call copies state. Matching ``evict_all`` calls
        keep it resident until the nesting depth returns to zero.
        """
        self._materialize_depth += 1
        if self._materialize_depth > 1:
            return
        for entry in self.entries.values():
            if not entry.resident:
                module, h2d_stream, _ = self.backend_for(entry.local_tensor.device)
                with module.stream(h2d_stream):
                    self._ensure_device_storage(entry)
                    entry.local_tensor.copy_(entry.cpu_tensor, non_blocking=True)
        if self._accel_backend is not None:
            self._accel_backend[1].synchronize()

    def evict_all(self) -> bool:
        """Copy back and evict at the outermost level; report whether it ran."""
        if self._materialize_depth > 0:
            self._materialize_depth -= 1
            if self._materialize_depth > 0:
                return False
        for entry in self.entries.values():
            if not entry.resident:
                continue
            module, _, d2h_stream = self.backend_for(entry.local_tensor.device)
            with module.stream(d2h_stream):
                entry.cpu_tensor.copy_(entry.local_tensor, non_blocking=True)
            d2h_stream.synchronize()
            self._release_device_storage(entry)
        return True

    def _ensure_device_storage(self, entry: SwapEntry) -> None:
        if not entry.resident:
            entry.local_tensor.untyped_storage().resize_(entry.nbytes)
            entry.resident = True

    def _release_device_storage(self, entry: SwapEntry) -> None:
        if entry.resident:
            entry.local_tensor.untyped_storage().resize_(0)
            entry.resident = False
