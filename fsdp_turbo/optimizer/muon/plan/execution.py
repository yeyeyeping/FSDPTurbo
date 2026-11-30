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

"""The Muon step: one wave pipeline for every parameter type, and HSDP broadcast order.

Each wave runs prepare inputs → gather → compute → scatter → commit; only
compute and the write-back go through the wave's parameter group, so the
pipeline never branches on the type. Adjacent waves overlap: momentum H2D
and gradient packing run one target ahead, the next gather is posted before
the current Newton-Schulz, the previous scatter is waited only after it, and
local waves fill the first gather and the last scatter. Only one gather is
in flight at a time.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from ...common.state_residency import local_of
from ..comm import CommManager, Pending, gather_control_metadata, rank_and_world
from .exchange import NS_COMM_DTYPE, ExchangeWave, IndexedExchangeWave, RegionUpdate, Wave

if TYPE_CHECKING:
    from ..param_group import NSOptions, ParamUnit
    from ..state import InputRef, MuonState
    from .planner import MuonPlan

Outputs = list[torch.Tensor | list[torch.Tensor]]


def _send_aliases(units: Sequence[ParamUnit], inputs: Mapping[int, InputRef]) -> dict[int, torch.Tensor]:
    """Gather sends that are one contiguous comm-dtype run of the input workspace.

    Momentum slots of row-moved parameters are owner-major, so the whole
    matrices sent to one owner are normally one run. Owners without such a
    run are packed by the wave.
    """
    by_owner: dict[int, list[InputRef]] = {}
    for unit in units:
        by_owner.setdefault(unit.owner, []).append(inputs[unit.param_id])
    aliases: dict[int, torch.Tensor] = {}
    for owner, refs in by_owner.items():
        base, start = refs[0].base, refs[0].offset
        end = start
        for ref in refs:
            if ref.base is not base or ref.offset != end:
                break
            end += ref.numel
        else:
            if base.dtype == NS_COMM_DTYPE:
                aliases[owner] = base.narrow(0, start, end - start)
    return aliases


class MuonExecution:
    """Runs plans against live tensors; holds the step's inputs, buffers and async handles.

    Momentum, whether device-resident or swapped, moves through ``state``:
    prefetched before a parameter's first wave, offloaded as soon as it is
    updated. A parameter's input lives until the wave that writes it back
    last. Under HSDP, broadcasts follow the plan's slot order on every
    replica; a local slot is posted once its last wave has written back.
    """

    def __init__(
        self,
        state: MuonState,
        comm: CommManager,
        ns_options: NSOptions,
        replica_group: dist.ProcessGroup | None = None,
    ) -> None:
        """``ns_options`` are the Newton-Schulz kernel options shared by every owner batch."""
        self.state = state
        self.comm = comm
        self.ns_options = ns_options
        self._replica_group = replica_group
        self._replica_rank, self._replica_size = rank_and_world(replica_group)
        self._validated_plan: MuonPlan | None = None
        self._start(None)

    @property
    def hsdp_active(self) -> bool:
        return self._replica_size > 1

    def _start(self, plan: MuonPlan | None) -> None:
        self._plan = plan
        self._inputs: dict[int, InputRef] = {}
        self._gathers: dict[int, Pending[ExchangeWave]] = {}
        self._gathered: dict[int, ExchangeWave] = {}
        self._computed: dict[int, tuple[ExchangeWave, Outputs]] = {}
        self._scatters: dict[int, Pending[list[RegionUpdate]]] = {}
        self._prefetched: set[int] = set()
        self._prepared: set[int] = set()
        self._next_slot = 0
        self._ready_slots: set[int] = set()
        self._slots_by_ready_wave: dict[int, list[int]] = {}

    def execute(self, plan: MuonPlan) -> None:
        """Update every active parameter of ``plan`` once and settle state and broadcasts."""
        self._start(plan)
        self.state.configure(plan)
        if self.hsdp_active:
            self._start_broadcasts(plan)
        comm_ids, leading, bridges, trailing = self._partition(plan.waves)
        if comm_ids:
            self._run_pipelined(comm_ids, leading, bridges, trailing)
        elif plan.waves:
            self._run_local_waves(list(range(len(plan.waves))))
        self._finish()

    @staticmethod
    def _partition(waves: Sequence[Wave]):
        """Communication waves and the local runs before, between and after them."""
        comm_ids: list[int] = []
        leading: list[int] = []
        bridges: dict[tuple[int, int], list[int]] = {}
        run: list[int] = []
        previous: int | None = None
        for wave in waves:
            if not wave.communicates:
                run.append(wave.wave_id)
                continue
            if previous is None:
                leading = run
            else:
                bridges[(previous, wave.wave_id)] = run
            comm_ids.append(wave.wave_id)
            previous, run = wave.wave_id, []
        return comm_ids, leading, bridges, run

    def _run_local_waves(self, wave_ids: list[int]) -> None:
        """Local waves in order; each one's NS covers the next one's H2D."""
        if wave_ids:
            self._prefetch(wave_ids[0])
        for index, wave_id in enumerate(wave_ids):
            self._prepare_inputs(wave_id)
            if index + 1 < len(wave_ids):
                self._prefetch(wave_ids[index + 1])
            self._run_local(wave_id)

    def _run_pipelined(self, comm_ids, leading, bridges, trailing) -> None:
        # Warmup: start the first gather, cover it with leading locals, prepare C1.
        first = comm_ids[0]
        self._prepare_inputs(first)
        self._post_gather(first)
        targets = list(leading)
        if len(comm_ids) > 1:
            targets.append(comm_ids[1])
        if targets:
            self._prefetch(targets[0])
        for index, wave_id in enumerate(targets):
            self._prepare_inputs(wave_id)
            if index + 1 < len(targets):
                self._prefetch(targets[index + 1])
            if wave_id in leading:
                self._run_local(wave_id)
        self._wait_gather(first)

        # Steady state: NS overlaps the next gather and the previous scatter.
        for index, wave_id in enumerate(comm_ids):
            if index > 0:
                self._wait_gather(wave_id)
            next_id = comm_ids[index + 1] if index + 1 < len(comm_ids) else None
            if next_id is not None:
                self._post_gather(next_id)
            bridge = bridges.get((wave_id, next_id), ()) if next_id is not None else ()
            state_targets = list(bridge)
            future_id = comm_ids[index + 2] if index + 2 < len(comm_ids) else None
            if future_id is not None:
                state_targets.append(future_id)
            if state_targets:
                self._prefetch(state_targets[0])
            self._compute(wave_id)
            # Reclaim only completed D2H copies; do not block the current NS.
            self.state.reap_completed()
            if index > 0:
                self._commit(comm_ids[index - 1])
            self._post_scatter(wave_id)
            for bridge_index, bridge_id in enumerate(bridge):
                self._prepare_inputs(bridge_id)
                if bridge_index + 1 < len(state_targets):
                    self._prefetch(state_targets[bridge_index + 1])
                self._run_local(bridge_id)
            # Prepare C[index+2] now; its gather starts in the next iteration.
            if future_id is not None:
                self._prepare_inputs(future_id)
            self.state.reap_completed()

        # Tail: cover the final scatter with trailing locals before waiting.
        self._run_local_waves(trailing)
        self._commit(comm_ids[-1])

    # ---- wave stages ------------------------------------------------------------
    def _wave(self, wave_id: int) -> Wave:
        return self._plan.waves[wave_id]

    def _prefetch(self, wave_id: int) -> None:
        """Submit H2D of the wave's first-used momentum and pack its gradients, once."""
        if wave_id in self._prefetched:
            return
        self.state.prefetch_momentum(self._wave(wave_id).first_use)
        self._prefetched.add(wave_id)

    def _prepare_inputs(self, wave_id: int) -> None:
        """Update first-used momentum, keep the Newton-Schulz inputs and submit the D2H at once, once.

        Inputs are ``G + mu * B`` with Nesterov, else ``B``, after ``B = mu * B + G``.
        """
        if wave_id in self._prepared:
            return
        self._prefetch(wave_id)
        params = self._wave(wave_id).first_use
        self.state.update_momentum(params)
        self._inputs.update({pid: self.state.input_ref(pid) for pid in params})
        self.state.reap_completed()
        self.state.offload_momentum(params)
        self._prepared.add(wave_id)

    def _gather(self, wave: Wave) -> Pending[ExchangeWave]:
        """Build the wave's transfer and post its gather; a local wave only assembles on ``take_batches``."""
        inputs = {pid: self._inputs[pid] for pid in wave.referenced_params}
        aliases = _send_aliases(wave.units, inputs) if wave.communicates and wave.indexed is None else None
        transfer_type = ExchangeWave if wave.indexed is None else IndexedExchangeWave
        transfer = transfer_type(
            wave, {pid: ref.view() for pid, ref in inputs.items()}, self.comm, send_aliases=aliases
        )
        if not wave.communicates:
            return Pending.ready(transfer)
        transfer.post_gather()

        def finish() -> ExchangeWave:
            transfer.wait_gather()
            return transfer

        return Pending(finish=finish)

    def _scatter(self, wave: Wave, transfer: ExchangeWave, outputs: Outputs) -> Pending[list[RegionUpdate]]:
        """Post the wave's scatter; the result is this rank's region updates."""
        transfer.post_scatter(outputs)
        if not wave.communicates:
            return Pending.ready(transfer.wait_scatter())
        return Pending(finish=transfer.wait_scatter)

    def _post_gather(self, wave_id: int) -> None:
        self._gathers[wave_id] = self._gather(self._wave(wave_id))

    def _wait_gather(self, wave_id: int) -> None:
        self._gathered[wave_id] = self._gathers.pop(wave_id).wait()

    def _compute(self, wave_id: int) -> None:
        wave = self._wave(wave_id)
        transfer = self._gathered.pop(wave_id) if wave.communicates else self._gather(wave).wait()
        outputs = [
            wave.group.compute(batch.matrices, batch.steps, self.ns_options) for batch in transfer.take_batches()
        ]
        self._computed[wave_id] = (transfer, outputs)

    def _post_scatter(self, wave_id: int) -> None:
        self._scatters[wave_id] = self._scatter(self._wave(wave_id), *self._computed.pop(wave_id))

    def _commit(self, wave_id: int) -> None:
        """Write the wave back, release inputs at their last use, then free its broadcast slots."""
        wave = self._wave(wave_id)
        wave.group.apply(self._scatters.pop(wave_id).wait())
        for pid in wave.last_use:
            self._inputs.pop(pid, None)
        self.state.release_inputs(wave.last_use)
        self._advance_broadcasts(wave_id)

    def _run_local(self, wave_id: int) -> None:
        self._compute(wave_id)
        self._post_scatter(wave_id)
        self._commit(wave_id)
        self.state.reap_completed()

    def _finish(self) -> None:
        self.state.flush()
        if self.hsdp_active:
            self._advance_broadcasts()
            slots = self._plan.broadcast_slots
            if self._next_slot != len(slots):
                pending = slots[self._next_slot]
                raise RuntimeError(
                    "Muon HSDP broadcast source was never completed: "
                    f"slot={self._next_slot}, coord={pending.coord}, ready_wave={pending.local_ready_wave}"
                )
            self.comm.wait_all()
        self._start(None)

    # ---- HSDP broadcasts ----------------------------------------------------------
    def _start_broadcasts(self, plan: MuonPlan) -> None:
        """Index local slots by ready wave, validate a new schedule once, and post leading foreign slots."""
        for index, slot in enumerate(plan.broadcast_slots):
            if slot.coord != self._replica_rank:
                continue
            if slot.local_ready_wave is None:
                raise RuntimeError(f"local HSDP slot {index} has no ready wave")
            self._slots_by_ready_wave.setdefault(slot.local_ready_wave, []).append(index)
        if plan is not self._validated_plan:
            self._validate_broadcast_slots(plan)
            self._validated_plan = plan
        self._advance_broadcasts()

    def _advance_broadcasts(self, completed_wave: int | None = None) -> None:
        """Post slots in order until one whose local source has not written back yet."""
        if not self.hsdp_active:
            return
        self._ready_slots.update(self._slots_by_ready_wave.get(completed_wave, ()))
        self.comm.pump()
        slots = self._plan.broadcast_slots
        while self._next_slot < len(slots):
            slot = slots[self._next_slot]
            if slot.coord == self._replica_rank and self._next_slot not in self._ready_slots:
                return
            if slot.params:
                self.comm.broadcast(slot.coord, slot.params)
            self._next_slot += 1

    def _validate_broadcast_slots(self, plan: MuonPlan) -> None:
        """Fail fast if replica ranks derived different collective batches.

        Costs one replica-group all-gather and a host sync; the schedule is a
        pure function of the plan, so each plan is checked once.
        """
        order = {pid: index for index, pid in enumerate(plan.signature)}
        payload = (
            self.comm.broadcast_batch_bytes,
            tuple(
                (
                    slot.coord,
                    tuple(
                        (
                            order[id(param)],
                            tuple(int(size) for size in local_of(param).shape),
                            str(local_of(param).dtype),
                        )
                        for param in slot.params
                    ),
                )
                for slot in plan.broadcast_slots
            ),
        )
        digest = hashlib.sha256(repr(payload).encode("utf-8")).digest()
        words = [int.from_bytes(digest[offset : offset + 4], "little") for offset in range(0, len(digest), 4)]
        gathered = gather_control_metadata(words, self._replica_group)
        if any(tuple(words) != peer for peer in gathered):
            hashes = ["".join(f"{word:08x}" for word in peer) for peer in gathered]
            raise RuntimeError("Muon HSDP broadcast schedules differ across replicas: " + ", ".join(hashes))

    def broadcast_momentum(self, momentum: Sequence[tuple[int, torch.Tensor]]) -> None:
        """Send each ``(replica owner, momentum)`` to the other replicas, for checkpoint materialization.

        Every replica must pass the same parameters in the same order.
        """
        by_coord: dict[int, list[torch.Tensor]] = {coord: [] for coord in range(self._replica_size)}
        for coord, buffer in momentum:
            by_coord[coord].append(local_of(buffer))
        self.comm.broadcast_now(by_coord)
