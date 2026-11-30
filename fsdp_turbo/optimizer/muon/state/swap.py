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

"""Muon momentum in pinned CPU memory, moved by plan lifetime group."""

from __future__ import annotations

from collections.abc import MutableMapping, Sequence
from functools import partial

import torch
from torch import nn

from ...common.state_residency import StateResidency, local_of
from ..algorithm import update_flat_momentum
from .base import STATE_KEY, FlatGroup, MuonState


class SwapMuonState(MuonState):
    """Muon momentum in pinned CPU memory, with one H2D, momentum update and D2H per lifetime group.

    Each group's ``cpu_flat`` is the canonical momentum. Every parameter's
    ``muon_buffer`` is registered with a :class:`StateResidency` whose CPU
    copy is a view into it, so checkpoint materialization works per parameter,
    including parameters outside the current plan.
    """

    def __init__(self, optimizer_state: MutableMapping[torch.Tensor, dict[str, object]]) -> None:
        super().__init__(optimizer_state)
        self._residency = StateResidency(optimizer_state)

    def _bind(self, group: FlatGroup) -> FlatGroup:
        """Move each parameter's canonical CPU state into the group's pinned ``cpu_flat``.

        ``ensure_state`` first creates the pinned canonical values; each
        ``entry.cpu_tensor`` is then rebound to a view of ``cpu_flat``. This
        runs when the layout changes, not per step.
        """
        group.cpu_flat = torch.empty(group.total_numel, dtype=group.dtype, device="cpu", pin_memory=True)
        # Zero-storage shell: HBM is allocated only in the H2D -> momentum -> D2H window.
        group.device_flat = torch.empty(0, dtype=group.dtype, device=group.device)
        for slot in group.slots:
            entry = self._residency.ensure_state(slot.param, STATE_KEY)
            cpu_view = group.cpu_flat.narrow(0, slot.offset, slot.numel).view(slot.local_shape)
            self._residency.adopt_cpu_view(entry, cpu_view)
        return group

    # ---- per-wave state movement ----------------------------------------------------
    def prefetch_momentum(self, params: Sequence[int]) -> None:
        """Submit the H2D of ``params``' momentum, then pack their gradients.

        Packing writes only ``work_flat``, so it overlaps the H2D into
        ``device_flat``. Idempotent within a step.
        """
        groups = self._groups_of(params)
        for group in groups:
            self._prefetch_group(group)
        self._pack_wave_grads(groups)

    def _prefetch_group(self, group: FlatGroup) -> None:
        if group.resident or group.h2d_inflight:
            return
        module, h2d_stream, _ = self._residency.backend_for(group.device)
        with module.stream(h2d_stream):
            if group.d2h_inflight and group.d2h_event is not None:
                h2d_stream.wait_event(group.d2h_event)
                group.d2h_inflight = False
            self._ensure_flat_device_storage(group)
            group.device_flat.copy_(group.cpu_flat, non_blocking=True)
            group.h2d_event = module.current_stream().record_event()
        group.h2d_inflight = True

    def update_momentum(self, params: Sequence[int]) -> None:
        """Run the momentum update after each group's H2D.

        Records ``momentum_event`` right after each group so the D2H that
        :meth:`offload_momentum` submits waits for momentum only.
        """
        groups = self._groups_of(params)
        if not groups:
            return
        self._pack_wave_grads(groups)
        compute_stream = self._residency.backend_for(groups[0].device)[0].current_stream()
        for group in groups:
            if group.h2d_inflight and group.h2d_event is not None:
                compute_stream.wait_event(group.h2d_event)
                group.h2d_inflight = False
            self._update_group(group)
            group.momentum_event = compute_stream.record_event()

    def _update_group(self, group: FlatGroup) -> None:
        """Multi-slot groups read the packed G from ``work_flat`` in place; single-slot ones read the grad."""
        if len(group.slots) == 1:
            grad_flat = local_of(group.slots[0].param.grad).reshape(-1)
            group.ns_single = update_flat_momentum(
                group.device_flat, grad_flat, momentum=group.momentum, nesterov=group.nesterov
            )
            return
        update_flat_momentum(
            group.device_flat, group.work_flat, momentum=group.momentum, nesterov=group.nesterov, reuse_gradient=True
        )

    def offload_momentum(self, params: Sequence[int]) -> None:
        """Submit one D2H per group of ``params``, ordered after its momentum; idempotent."""
        for group in self._groups_of(params):
            if group.d2h_inflight or not group.resident:
                continue
            self._enqueue_d2h(group)

    def _enqueue_d2h(self, group: FlatGroup) -> None:
        module, _, d2h_stream = self._residency.backend_for(group.device)
        with module.stream(d2h_stream):
            if group.momentum_event is not None:
                d2h_stream.wait_event(group.momentum_event)
            group.cpu_flat.copy_(group.device_flat, non_blocking=True)
            group.d2h_event = module.current_stream().record_event()
        group.d2h_inflight = True

    # ---- release ----------------------------------------------------------------------
    def _reap_d2h(self, *, block: bool) -> int:
        """Release groups whose D2H has landed.

        Without ``block`` a finished copy is dropped after ``query()`` and a
        running one stays in flight. ``block`` is set only by ``flush``, and
        ``synchronize`` runs solely when ``query()`` is still false.
        """
        reaped = 0
        for group in self._flat_groups.values():
            if not group.d2h_inflight:
                continue
            event = group.d2h_event
            if event is not None and not event.query():
                if not block:
                    continue
                event.synchronize()
            group.d2h_inflight = False
            self._release_flat_device_storage(group)
            reaped += len(group.slots)
        return reaped

    def reap_completed(self) -> int:
        return self._reap_d2h(block=False)

    def flush(self) -> int:
        """Tail: force-wait all remaining D2H and release eligible storage."""
        return self._reap_d2h(block=True)

    # ---- checkpoint -------------------------------------------------------------------
    @property
    def is_materialized(self) -> bool:
        return self._residency.is_materialized

    def declare(self, param: nn.Parameter) -> None:
        self._residency.ensure_state(param, STATE_KEY, init=partial(torch.zeros_like, param))

    def materialize(self) -> None:
        """Settle every group into its CPU canonical state before the outermost materialization."""
        if not self._residency.is_materialized:
            self._settle_groups()
        self._residency.materialize_all()

    def evict(self) -> None:
        self._residency.evict_all()

    def drop(self, param: nn.Parameter) -> None:
        self._residency.drop_state(param, STATE_KEY)
        super().drop(param)

    def resume_from(self, previous: SwapMuonState) -> None:
        self._residency.resume_materialization(previous._residency)

    def _settle_groups(self) -> None:
        for group in self._flat_groups.values():
            if group.h2d_inflight and group.h2d_event is not None:
                group.h2d_event.synchronize()
                group.h2d_inflight = False
            if group.resident and not group.d2h_inflight:
                self._enqueue_d2h(group)
            if group.d2h_inflight and group.d2h_event is not None:
                group.d2h_event.synchronize()
                group.d2h_inflight = False
                self._release_flat_device_storage(group)
            group.work_flat = None
            group.ns_single = None

    # ---- device storage ---------------------------------------------------------------
    def _ensure_flat_device_storage(self, group: FlatGroup) -> None:
        if group.resident:
            return
        if group.device_flat.numel() == 0:
            # First hydration grows shape and storage together.
            group.device_flat.resize_(group.total_numel)
        else:
            # The shape already matches; grow only the storage.
            group.device_flat.untyped_storage().resize_(group.nbytes)
        group.resident = True

    def _release_flat_device_storage(self, group: FlatGroup) -> None:
        if group.resident:
            # The shape stays ``total_numel`` so the next hydration reuses the shell.
            group.device_flat.untyped_storage().resize_(0)
            group.resident = False
