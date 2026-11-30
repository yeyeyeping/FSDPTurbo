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

"""Muon momentum grouped by plan lifetime, and the Newton-Schulz inputs it produces.

Parameters with the same first and last wave, type, dtype and momentum share
one flat group: their gradients are packed into one ``work_flat``, their
momentum is updated in a few ops, and their Newton-Schulz inputs live in that
workspace until :meth:`MuonState.release_inputs` at their last wave. Where
momentum lives between steps is the subclass's choice.
"""

from __future__ import annotations

from collections.abc import Iterable, MutableMapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from torch import nn

from ...common.state_residency import local_of

if TYPE_CHECKING:
    from ..plan import MuonPlan

STATE_KEY = "muon_buffer"


@dataclass(frozen=True)
class FlatSlot:
    """One parameter's slice inside a :class:`FlatGroup`."""

    param_id: int
    param: nn.Parameter
    offset: int
    numel: int
    local_shape: tuple[int, ...]


@dataclass(eq=False)
class FlatGroup:
    """One flat momentum group, from the plan layout to its live buffers.

    ``wave_id`` is the first-use wave and ``release_wave`` the last.
    ``work_flat`` holds the packed gradients before momentum and the flat
    Newton-Schulz input after it, until ``release_wave``; a single-slot group
    skips it and keeps its input in ``ns_single``. The remaining fields are
    used by swapped state only: ``cpu_flat`` is the pinned canonical
    momentum, and ``device_flat`` a device shell whose storage exists only
    from H2D to D2H.
    """

    group_id: int
    wave_id: int
    release_wave: int
    momentum: float
    nesterov: bool
    dtype: torch.dtype
    device: torch.device
    slots: list[FlatSlot] = field(default_factory=list)
    total_numel: int = 0

    work_flat: torch.Tensor | None = None
    ns_single: torch.Tensor | None = None

    cpu_flat: torch.Tensor | None = None
    device_flat: torch.Tensor | None = None
    resident: bool = False
    h2d_inflight: bool = False
    d2h_inflight: bool = False
    h2d_event: torch.Event | None = None
    momentum_event: torch.Event | None = None
    d2h_event: torch.Event | None = None

    @property
    def nbytes(self) -> int:
        return self.total_numel * self.dtype.itemsize

    def layout_key(self) -> tuple[Any, ...]:
        """What must match for a new plan to keep this group's buffers."""
        return (
            self.group_id,
            self.wave_id,
            self.release_wave,
            tuple(slot.param_id for slot in self.slots),
            self.dtype,
            self.device,
            self.momentum,
            self.nesterov,
            self.total_numel,
        )


class InputRef(NamedTuple):
    """A parameter's Newton-Schulz input inside a live flat workspace; constructing it creates no view."""

    base: torch.Tensor
    offset: int
    numel: int
    shape: tuple[int, ...]

    def view(self) -> torch.Tensor:
        """The parameter's rank-local input, shaped like its local gradient."""
        return self.base.narrow(0, self.offset, self.numel).view(self.shape)


def flat_layout(plan: MuonPlan) -> list[FlatGroup]:
    """Group a plan's parameters into flat momentum groups by lifetime and update settings.

    Slots of parameters moved by segment (not by row index) are owner-major,
    so a whole-matrix send to one owner is one contiguous run of ``work_flat``
    that can be sent without packing.
    """
    owners = {unit.param_id: unit.owner for wave in plan.waves if wave.indexed is None for unit in wave.units}
    first, last = plan.first_use_wave, plan.last_use_wave
    grouped: dict[tuple[Any, ...], list[int]] = {}
    for pid in first:
        group = plan.group_of[pid]
        options = group.options(pid)
        grad = local_of(group.param(pid).grad)
        momentum, nesterov = options.get("momentum", 0.0), options.get("nesterov", False)
        key = (first[pid], last[pid], group, grad.device, grad.dtype, momentum, nesterov)
        grouped.setdefault(key, []).append(pid)
    result = []
    for group_id, ((first_wave, release_wave, _, device, dtype, momentum, nesterov), pids) in enumerate(
        grouped.items()
    ):
        pids = [pid for _, _, pid in sorted((owners.get(pid, 0), order, pid) for order, pid in enumerate(pids))]
        slots, offset = [], 0
        for pid in pids:
            param = plan.param(pid)
            grad = local_of(param.grad)
            slots.append(FlatSlot(pid, param, offset, grad.numel(), tuple(grad.shape)))
            offset += grad.numel()
        result.append(FlatGroup(group_id, first_wave, release_wave, momentum, nesterov, dtype, device, slots, offset))
    return result


class MuonState:
    """Muon momentum by plan lifetime group; subclasses keep it on the device or in pinned CPU memory.

    Per wave the execution calls :meth:`prefetch_momentum` one target ahead,
    :meth:`update_momentum` and :meth:`input_ref` when the wave's parameters
    are first used, :meth:`offload_momentum` right after, and
    :meth:`release_inputs` after their last wave. Checkpoint I/O goes through
    :meth:`declare`, :meth:`materialize` / :meth:`evict` and :meth:`drop`.
    """

    def __init__(self, optimizer_state: MutableMapping[torch.Tensor, dict[str, object]]) -> None:
        self._optimizer_state = optimizer_state
        self._flat_groups: dict[int, FlatGroup] = {}
        self._flat_plan: MuonPlan | None = None
        self._flat_layout_key: tuple[Any, ...] | None = None
        self._slot_of: dict[int, FlatSlot] = {}
        self._group_id_of: dict[int, int] = {}

    # ---- layout -------------------------------------------------------------------
    def configure(self, plan: MuonPlan) -> None:
        """Bind the plan's flat layout to live state.

        A reused plan is a no-op. A new plan whose layout matches the bound one
        keeps the existing buffers; otherwise the previous state is flushed and
        the layout rebuilt.
        """
        if plan is self._flat_plan:
            return
        groups = flat_layout(plan)
        key = (plan.signature, tuple(group.layout_key() for group in groups))
        self._flat_plan = plan
        if key == self._flat_layout_key:
            return
        self.flush()
        self._flat_groups.clear()
        self._slot_of.clear()
        self._group_id_of.clear()
        for group in groups:
            self._add_flat_group(self._bind(group))
        self._flat_layout_key = key

    def _bind(self, group: FlatGroup) -> FlatGroup:
        """Attach storage to a freshly laid-out group."""
        return group

    def _add_flat_group(self, group: FlatGroup) -> None:
        self._flat_groups[group.group_id] = group
        for slot in group.slots:
            self._slot_of[slot.param_id] = slot
            self._group_id_of[slot.param_id] = group.group_id

    def _groups_of(self, params: Iterable[int]) -> list[FlatGroup]:
        """Flat groups holding ``params``, in layout order."""
        group_ids = sorted({self._group_id_of[pid] for pid in params})
        return [self._flat_groups[group_id] for group_id in group_ids]

    # ---- per-wave state movement ----------------------------------------------------
    def prefetch_momentum(self, params: Sequence[int]) -> None:
        """Get ``params``' momentum ready and pack their gradients; nothing is updated yet. Idempotent."""
        self._pack_wave_grads(self._groups_of(params))

    def update_momentum(self, params: Sequence[int]) -> None:
        """Run ``B = mu * B + G`` and build the inputs of ``params``, which must be first used now."""
        groups = self._groups_of(params)
        self._pack_wave_grads(groups)
        for group in groups:
            self._update_group(group)

    def _update_group(self, group: FlatGroup) -> None:
        """``B = mu * B + G``; then ``X = G + mu * B`` (Nesterov) or ``X = B`` into the input workspace."""
        raise NotImplementedError

    def input_ref(self, param_id: int) -> InputRef:
        """The metadata-only reference to a parameter's Newton-Schulz input."""
        slot = self._slot_of[param_id]
        group = self._flat_groups[self._group_id_of[param_id]]
        if len(group.slots) == 1:
            base, offset = group.ns_single, 0
        else:
            base, offset = group.work_flat, slot.offset
        if base is None:
            raise RuntimeError(f"Muon: input requested before update_momentum or after release (param {param_id})")
        return InputRef(base, offset, slot.numel, slot.local_shape)

    def offload_momentum(self, params: Sequence[int]) -> None:
        """Submit the D2H of ``params``' updated momentum; device-resident state has none."""

    def release_inputs(self, params: Sequence[int]) -> None:
        """Drop the input workspace of ``params``, whose last wave has written back.

        The caller must have dropped every view of those inputs.
        """
        for group in self._groups_of(params):
            group.work_flat = None
            group.ns_single = None

    def reap_completed(self) -> int:
        """Release device storage whose D2H has completed, without waiting; returns the count."""
        return 0

    def flush(self) -> int:
        """Settle every pending copy at the end of a step; returns the released count."""
        return 0

    # ---- checkpoint -------------------------------------------------------------------
    @property
    def is_materialized(self) -> bool:
        """Whether a checkpoint context currently holds momentum on the device."""
        return False

    def declare(self, param: nn.Parameter) -> None:
        """Give ``param`` zero momentum if it has none, so checkpoint I/O needs no step."""
        state = self._optimizer_state[param]
        if STATE_KEY not in state:
            state[STATE_KEY] = torch.zeros_like(param)

    def materialize(self) -> None:
        """Make every declared momentum device-resident in ``optimizer.state``; nestable."""

    def evict(self) -> None:
        """Close one :meth:`materialize`."""

    def drop(self, param: nn.Parameter) -> None:
        """Forget ``param``'s momentum, e.g. an HSDP copy this replica does not own."""
        state = self._optimizer_state.get(param)
        if state:
            state.pop(STATE_KEY, None)
            if not state:
                del self._optimizer_state[param]

    def resume_from(self, previous: MuonState) -> None:
        """Inherit ``previous``'s open checkpoint contexts after ``load_state_dict`` replaced the state."""

    # ---- helpers ----------------------------------------------------------------------
    def _pack_wave_grads(self, groups: Sequence[FlatGroup]) -> None:
        """Pack rank-local grads into ``work_flat`` (one concat); single-slot groups read their grad directly."""
        for group in groups:
            if group.work_flat is not None or len(group.slots) == 1:
                continue
            group.work_flat = torch.empty(group.total_numel, dtype=group.dtype, device=group.device)
            torch.cat([local_of(slot.param.grad).reshape(-1) for slot in group.slots], dim=0, out=group.work_flat)
