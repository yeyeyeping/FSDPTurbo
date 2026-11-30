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

"""Muon planner: which rank solves each matrix, in which wave, and in what order.

Planning runs in stages over :class:`~..param_group.MuonParamGroup` objects:

1. Each group describes its active members as :class:`~..param_group.ParamUnit`
   objects; units are bucketed by group, process group and column count (for
   indexed types), in the order of the PyTorch parameter groups.
2. Compute owners are fixed: a unit whole on one rank stays there, the rest go
   by LPT. Under HSDP each replica coordinate plans only the parameters whose
   momentum it owns (the replica owner).
3. Each bucket is cut into waves so no owner assembles more than the byte
   budget. A bucket without a rank-crossing unit is local and its waves post
   nothing; a type with ``split_local_params`` first moves its all-local
   parameters into local waves.
4. Communicating and local waves are ordered separately by size and
   interleaved (``Local0 + P2PGroup0 + ... + TailLocal``) so local
   Newton-Schulz hides the first gather and the last scatter.
5. First and last uses are marked on the final order, this rank's exchange
   layouts are built, and under HSDP every coordinate's waves give one
   broadcast slot order shared by all replicas.

The plan is cached by the active parameters and the group objects, so
learning rate, weight decay and AdamW-RMS changes reuse it.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, NamedTuple, Optional

import torch
import torch.distributed as dist

from ..comm import BROADCAST_ALIGNMENT_BYTES, group_key, rank_and_world
from .exchange import NS_COMM_DTYPE, Wave, build_wave

if TYPE_CHECKING:
    from ..param_group import MuonParamGroup, ParamUnit

# --------------------------------------------------------------------------
# Byte budgets.
#
#   available = e2e_peak_memory - current_memory     (reserved bytes)
#   wave_memory_limit = available * memory_fraction / peak_wave_num
#
# ``peak_wave_num = 5`` covers the 4 waves in flight in the steady-state
# pipeline plus one for the flattened gradient buffer and slack.
# --------------------------------------------------------------------------

_PEAK_WAVE_NUM = 5
_wave_base_cache: Optional[int] = None
_wave_base_ready = False


def _wave_base_limit() -> Optional[int]:
    """Cached ``available / peak_wave_num``, all-reduced MIN, read before Muon allocates."""
    global _wave_base_cache, _wave_base_ready
    if not _wave_base_ready:
        _wave_base_ready = True
        _wave_base_cache = _compute_wave_base_limit()
    return _wave_base_cache


def _compute_wave_base_limit() -> Optional[int]:
    """Per-rank headroom, or ``None`` so every rank falls back together.

    Every rank joins the MIN all-reduce (ranks without headroom send 0), so a
    single tight rank forces the global fallback and the collective cannot
    deadlock.
    """
    accelerator = getattr(torch, "accelerator", None)
    if accelerator is None:
        return None
    try:
        available = accelerator.max_memory_reserved() - accelerator.memory_reserved()
        device = accelerator.current_device()
    except Exception:
        return None
    base = int(available / _PEAK_WAVE_NUM) if available > 0 else 0
    if dist.is_available() and dist.is_initialized():
        try:
            group = dist.get_world_group() if hasattr(dist, "get_world_group") else dist.group.WORLD
            # int64 avoids float32 precision loss for multi-GiB limits.
            tensor = torch.tensor([base], dtype=torch.int64, device=device)
            dist.all_reduce(tensor, op=dist.ReduceOp.MIN, group=group)
            base = int(tensor.item())
        except Exception:
            return None
    return base if base > 0 else None


def _dynamic_limit(memory_fraction: Optional[float]) -> Optional[int]:
    base = _wave_base_limit()
    if base is None:
        return None
    fraction = memory_fraction if memory_fraction is not None and 0 < memory_fraction <= 1 else 0.8
    limit = int(base * fraction)
    return limit if limit > 0 else None


@dataclass(frozen=True)
class MuonBudgets:
    """Byte budgets for Muon waves and HSDP broadcasts.

    ``p2p_wave_bytes`` caps what one owner assembles in an exchange wave; the
    dynamic memory headroom may lower it further. ``local_wave_peak_bytes``
    overrides that headroom for waves without communication.
    ``hsdp_bc_bytes`` caps one HSDP broadcast batch; Muon batches by
    ``hsdp_bc_inflight_bytes`` when set. ``memory_fraction`` is the share of
    the headroom the waves may use.

    The headroom is measured once per process, on the first wave budget
    query, so it must be queried at the first step, before Muon allocates.
    """

    p2p_wave_bytes: int = 1 << 30
    local_wave_peak_bytes: Optional[int] = None
    hsdp_bc_bytes: int = 512 << 20
    hsdp_bc_inflight_bytes: Optional[int] = None
    memory_fraction: Optional[float] = None

    def __post_init__(self) -> None:
        def check(name: str, value: Optional[int], minimum: int, optional: bool) -> None:
            if value is None and optional:
                return
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")

        check("muon_p2p_wave_bytes", self.p2p_wave_bytes, 1, False)
        check("muon_local_wave_peak_bytes", self.local_wave_peak_bytes, 1, True)
        check("muon_hsdp_bc_bytes", self.hsdp_bc_bytes, BROADCAST_ALIGNMENT_BYTES, False)
        check("muon_hsdp_bc_inflight_bytes", self.hsdp_bc_inflight_bytes, BROADCAST_ALIGNMENT_BYTES, True)

    @property
    def swap_bc_batch_bytes(self) -> int:
        return self.hsdp_bc_inflight_bytes or self.hsdp_bc_bytes

    def exchange_wave_bytes(self) -> int:
        """Per-owner byte budget of a communicating wave: dynamic headroom capped by ``p2p_wave_bytes``."""
        dynamic = _dynamic_limit(self.memory_fraction)
        return self.p2p_wave_bytes if dynamic is None else min(dynamic, self.p2p_wave_bytes)

    def local_wave_bytes(self) -> int:
        """Per-owner byte budget of a local wave: ``local_wave_peak_bytes``, else headroom, else the P2P cap."""
        if self.local_wave_peak_bytes is not None:
            return self.local_wave_peak_bytes
        dynamic = _dynamic_limit(self.memory_fraction)
        return self.p2p_wave_bytes if dynamic is None else dynamic


# --------------------------------------------------------------------------
# Owner assignment: deterministic LPT by Newton-Schulz cost.
# --------------------------------------------------------------------------

# One item to place: (name, layer_id, numel, cost); the name only breaks ties.
LptItem = tuple[str, Optional[str], int, int]


def extract_layer_id(param_name: str) -> str | None:
    """Return the layer or block prefix used for owner assignment."""
    parts = param_name.split(".")
    for i, part in enumerate(parts):
        if part in ("layers", "blocks") and i + 1 < len(parts):
            prefix = ".".join(parts[:i]) or "_root"
            return f"{prefix}.{part}.{parts[i + 1]}"
    return None


def assign_owners(items: Sequence[LptItem], group_size: int) -> list[int]:
    """Deterministic LPT: one owner per item, in the caller's item order.

    Items are placed largest cost first. A layer spreads across owners
    before any owner is reused; ties break by cost load, then numel load,
    then a rotating rank offset.
    """
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    order = sorted(
        range(len(items)),
        key=lambda i: (-max(1, items[i][3]), -max(1, items[i][2]), items[i][1] or "", items[i][0], i),
    )
    cost_loads = [0] * group_size
    numel_loads = [0] * group_size
    layer_usage: dict[Optional[str], set] = defaultdict(set)
    owners = [0] * len(items)
    for tie_round, index in enumerate(order):
        _, layer_id, numel, cost = items[index]
        used = layer_usage[layer_id]
        owner = min(
            range(group_size),
            key=lambda r, used=used, tie_round=tie_round: (
                r in used,
                cost_loads[r],
                numel_loads[r],
                (r + tie_round) % group_size,
            ),
        )
        owners[index] = owner
        cost_loads[owner] += max(1, cost)
        numel_loads[owner] += max(1, numel)
        used.add(owner)
    return owners


def owner_wave_indices(
    shapes: Sequence[tuple[int, int]],
    owners: Sequence[int],
    *,
    world_size: int,
    element_size: int,
    byte_budget: int,
) -> list[list[int]]:
    """Split items in order so no owner assembles over ``byte_budget`` per wave.

    A single item over the budget still forms a wave; other owners may join it.
    """
    if world_size <= 0 or element_size <= 0 or byte_budget <= 0:
        raise ValueError("world_size, element_size and byte_budget must be positive")
    if len(shapes) != len(owners):
        raise ValueError("shapes and owners must have the same length")
    waves: list[list[int]] = []
    current: list[int] = []
    held = [0] * world_size
    for index, ((rows, columns), owner) in enumerate(zip(shapes, owners)):
        if not 0 <= owner < world_size:
            raise ValueError(f"owner rank {owner} outside world size {world_size}")
        matrix_bytes = int(rows) * int(columns) * element_size
        if current and held[owner] + matrix_bytes > byte_budget:
            waves.append(current)
            current = []
            held = [0] * world_size
        current.append(index)
        held[owner] += matrix_bytes
    if current:
        waves.append(current)
    return waves


class BroadcastSlot(NamedTuple):
    """One entry in the rank-stable HSDP broadcast schedule.

    ``local_ready_wave`` is the local wave after which this rank may source
    the slot; ``None`` on receiving replica coordinates.
    """

    coord: int
    params: tuple[torch.nn.Parameter, ...]
    local_ready_wave: int | None = None


@dataclass(frozen=True, eq=False)
class MuonPlan:
    """This rank's ordered waves, the group of every active parameter, and the HSDP broadcast slots."""

    signature: tuple[int, ...]
    waves: tuple[Wave, ...]
    group_of: Mapping[int, MuonParamGroup]
    broadcast_slots: tuple[BroadcastSlot, ...] = ()

    @cached_property
    def first_use_wave(self) -> dict[int, int]:
        """The wave that updates each parameter's momentum."""
        return {pid: wave.wave_id for wave in self.waves for pid in wave.first_use}

    @cached_property
    def last_use_wave(self) -> dict[int, int]:
        """The wave after which each parameter's input is released."""
        return {pid: wave.wave_id for wave in self.waves for pid in wave.last_use}

    def param(self, param_id: int) -> torch.nn.Parameter:
        return self.group_of[param_id].param(param_id)

    def validate(self) -> None:
        """Raise ``RuntimeError`` if the static plan is internally broken."""
        problems: list[str] = []
        first_users = [pid for wave in self.waves for pid in wave.first_use]
        if len(first_users) != len(set(first_users)):
            problems.append("a param is first-used by more than one wave")
        for wave in self.waves:
            for pid in wave.referenced_params:
                if pid not in self.group_of:
                    problems.append(f"wave {wave.wave_id} references unknown param {pid}")
                elif not self.first_use_wave[pid] <= wave.wave_id <= self.last_use_wave[pid]:
                    problems.append(f"wave {wave.wave_id} uses param {pid} outside its lifetime")
        active = {pid for pid in self.group_of if self.param(pid).grad is not None}
        if {pid for wave in self.waves for pid in wave.referenced_params} != active:
            problems.append("waves do not cover every active Muon param")
        if problems:
            raise RuntimeError("Muon plan validation failed: " + "; ".join(problems))


class _Draft(NamedTuple):
    """A wave before ordering: the rank-shared part every replica coordinate agrees on."""

    group: MuonParamGroup
    units: tuple[ParamUnit, ...]
    process_group: Optional[dist.ProcessGroup]
    communicates: bool
    nbytes: int

    @property
    def params(self) -> tuple[int, ...]:
        return tuple(dict.fromkeys(unit.param_id for unit in self.units))


class MuonPlanner:
    """Builds and caches the :class:`MuonPlan` of one optimizer."""

    def __init__(self, budgets: MuonBudgets, replica_group: dist.ProcessGroup | None = None) -> None:
        self._budgets = budgets
        self._replica_rank, self._replica_size = rank_and_world(replica_group)
        self._cache: dict[tuple[Any, ...], MuonPlan] = {}

    @staticmethod
    def active_signature(params: Sequence[torch.nn.Parameter]) -> tuple[int, ...]:
        """Ordered ids of the active parameters."""
        return tuple(id(param) for param in params if param.grad is not None)

    def get_plan(self, groups: Sequence[MuonParamGroup], params: Sequence[torch.nn.Parameter]) -> MuonPlan:
        """Reuse the plan unless the active set or the parameter groups change.

        ``params`` lists every member in PyTorch parameter-group order, which
        fixes the bucket and wave order on every rank.
        """
        signature = self.active_signature(params)
        key = (signature, tuple(groups))
        plan = self._cache.get(key)
        if plan is None:
            plan = self._build_plan(signature, groups, params)
            self._cache.clear()  # one live plan keeps memory bounded
            self._cache[key] = plan
        return plan

    # ---- describe -------------------------------------------------------------
    @staticmethod
    def _describe(groups, params, replica_coord: int | None):
        """Active parameters' groups, and their units bucketed by group, process group and column key."""
        group_of = {id(param): group for group in groups for param in group.members}
        active = [
            param
            for param in params
            if param.grad is not None
            and (replica_coord is None or group_of[id(param)].specs[id(param)].replica_coord == replica_coord)
        ]
        units_of: dict[int, list[ParamUnit]] = {}
        for group in groups:
            specs = [group.specs[id(param)] for param in active if group_of[id(param)] is group]
            for unit in group.describe(specs) if specs else ():
                units_of.setdefault(unit.param_id, []).append(unit)
        # Process groups with the same ranks share a bucket; the first one carries its traffic.
        buckets: dict[tuple[Any, ...], tuple[Optional[dist.ProcessGroup], list[ParamUnit]]] = {}
        for param in active:
            group = group_of[id(param)]
            for unit in units_of.get(id(param), ()):
                key = (group, group_key(unit.process_group), unit.cols if group.indexed_exchange else None)
                buckets.setdefault(key, (unit.process_group, []))[1].append(unit)
        return {id(param): group_of[id(param)] for param in active}, buckets

    # ---- owners and waves -----------------------------------------------------
    @staticmethod
    def _assign_owners(group: MuonParamGroup, units: Sequence[ParamUnit], world: int):
        """Fix every unit's compute owner.

        A unit with an owner keeps it, one without a process group is local,
        one whole on one rank stays there, and the rest go by LPT. Also
        returns the parameters that have an LPT-placed (rank-crossing) unit.
        """
        placed: list[ParamUnit] = []
        lpt_index: list[int] = []
        lpt_items: list[LptItem] = []
        position: dict[int, int] = {}
        for unit in units:
            index_in_param = position.get(unit.param_id, 0)
            position[unit.param_id] = index_in_param + 1
            if unit.owner is None:
                if unit.process_group is None:
                    unit = replace(unit, owner=0)
                else:
                    holders = [rank for rank, *_ in unit.segments(world)]
                    if len(holders) == 1:
                        unit = replace(unit, owner=holders[0])
                    else:
                        name = group.specs[unit.param_id].name
                        lpt_index.append(len(placed))
                        lpt_items.append(
                            (f"{name}#{index_in_param:06d}", extract_layer_id(name), unit.numel, unit.cost)
                        )
            placed.append(unit)
        for index, owner in zip(lpt_index, assign_owners(lpt_items, world)):
            placed[index] = replace(placed[index], owner=owner)
        return placed, {placed[index].param_id for index in lpt_index}

    def _build_waves(self, group: MuonParamGroup, process_group, units: Sequence[ParamUnit]) -> list[_Draft]:
        """Cut one bucket into budgeted waves."""
        world = process_group.size() if process_group is not None else 1
        units, split_params = self._assign_owners(group, units, world)
        if group.split_local_params and split_params:
            # Keep each parameter on one path so indexed regions stay contiguous.
            local = [unit for unit in units if unit.param_id not in split_params]
            if local:
                exchanged = [unit for unit in units if unit.param_id in split_params]
                return self._cut_waves(group, process_group, local, world, communicates=False) + self._cut_waves(
                    group, process_group, exchanged, world, communicates=True
                )
        communicates = process_group is not None and any(
            rank != unit.owner for unit in units for rank, *_ in unit.segments(world)
        )
        return self._cut_waves(group, process_group, units, world, communicates=communicates)

    def _cut_waves(self, group, process_group, units, world, *, communicates: bool) -> list[_Draft]:
        budget = self._budgets.exchange_wave_bytes() if communicates else self._budgets.local_wave_bytes()
        drafts = []
        for indices in owner_wave_indices(
            [(unit.rows, unit.cols) for unit in units],
            [unit.owner for unit in units],
            world_size=world,
            element_size=NS_COMM_DTYPE.itemsize,
            byte_budget=budget,
        ):
            chunk = tuple(units[index] for index in indices)
            nbytes = sum(unit.numel for unit in chunk) * NS_COMM_DTYPE.itemsize
            drafts.append(_Draft(group, chunk, process_group, communicates, nbytes))
        return drafts

    # ---- one rank-stable order ------------------------------------------------
    @staticmethod
    def _atomic_blocks(waves: list[_Draft]) -> list[list[_Draft]]:
        """Consecutive waves sharing a parameter stay together, in order; blocks sorted by size."""
        blocks: list[list[_Draft]] = []
        for wave in waves:
            if blocks and set(wave.params) & set(blocks[-1][-1].params):
                blocks[-1].append(wave)
            else:
                blocks.append([wave])
        blocks.sort(key=lambda block: sum(wave.nbytes for wave in block))
        return blocks

    @staticmethod
    def _partition(blocks: list[list[_Draft]], n_groups: int) -> list[list[list[_Draft]]]:
        """Split size-sorted blocks into ``n_groups`` contiguous groups of about equal bytes."""
        groups: list[list[list[_Draft]]] = [[] for _ in range(n_groups)]
        if not blocks or n_groups <= 0:
            return groups
        sizes = [sum(wave.nbytes for wave in block) for block in blocks]
        base, extra = divmod(sum(sizes), n_groups)
        targets = [base + (1 if i < extra else 0) for i in range(n_groups)]
        group_index = count = 0
        for block, size in zip(blocks, sizes):
            if group_index < n_groups - 1 and count >= targets[group_index]:
                group_index, count = group_index + 1, 0
            groups[group_index].append(block)
            count += size
        return groups

    @staticmethod
    def _order_waves(waves: list[_Draft], *, small_scatter_tail: bool = False) -> list[_Draft]:
        """``Local0 + P2PGroup0 + Local1 + ... + TailLocal``.

        The largest local block covers the final scatter and each middle local
        hides its group's first gather. ``small_scatter_tail`` (HSDP when every
        active type allows it) runs every local but the smallest first, then
        all exchanges, then the smallest local, so local broadcasts are not
        left until after the last scatter.
        """
        locals_ = MuonPlanner._atomic_blocks([w for w in waves if not w.communicates])
        exchanges = MuonPlanner._atomic_blocks([w for w in waves if w.communicates])
        ordered_blocks: list[list[_Draft]] = []
        if small_scatter_tail and locals_ and exchanges:
            ordered_blocks = locals_[1:] + exchanges + locals_[:1]
        elif len(locals_) <= 1:
            ordered_blocks = locals_ + exchanges
        else:
            for local, group in zip(locals_[:-1], MuonPlanner._partition(exchanges, len(locals_) - 1)):
                ordered_blocks += [local, *group]
            ordered_blocks.append(locals_[-1])
        return [wave for block in ordered_blocks for wave in block]

    @staticmethod
    def _lifetimes(ordered: Sequence[_Draft]) -> tuple[dict[int, int], dict[int, int]]:
        """Each parameter's first and last wave index in ``ordered``."""
        first: dict[int, int] = {}
        last: dict[int, int] = {}
        for index, wave in enumerate(ordered):
            for pid in wave.params:
                first.setdefault(pid, index)
                last[pid] = index
        return first, last

    def _waves(self, groups, params, replica_coord: int | None = None):
        """Active groups by parameter and ordered drafts for one replica coordinate."""
        group_of, buckets = self._describe(groups, params, replica_coord)
        drafts = [
            draft
            for (group, *_), (process_group, units) in buckets.items()
            for draft in self._build_waves(group, process_group, units)
        ]
        small_tail = self._replica_size > 1 and all(group.hsdp_small_scatter_tail for group in group_of.values())
        return group_of, self._order_waves(drafts, small_scatter_tail=small_tail)

    @staticmethod
    def _final_waves(ordered: Sequence[_Draft]) -> tuple[Wave, ...]:
        """Number the ordered drafts, mark parameter lifetimes and build this rank's exchange layouts."""
        first, last = MuonPlanner._lifetimes(ordered)
        return tuple(
            build_wave(
                index,
                draft.group,
                draft.units,
                draft.process_group,
                communicates=draft.communicates,
                first_use=tuple(pid for pid in draft.params if first[pid] == index),
                last_use=tuple(pid for pid in draft.params if last[pid] == index),
                nbytes=draft.nbytes,
                indexed_device=(
                    draft.group.param(draft.units[0].param_id).device if draft.group.indexed_exchange else None
                ),
            )
            for index, draft in enumerate(ordered)
        )

    # ---- HSDP broadcast order -------------------------------------------------
    @staticmethod
    def _broadcast_atoms(ordered, group_of) -> list[tuple[int, tuple[torch.nn.Parameter, ...]]]:
        """``(ready_wave, params)``: a parameter is broadcast after the last wave updating it."""
        _, last = MuonPlanner._lifetimes(ordered)
        atoms = []
        for index, wave in enumerate(ordered):
            params = tuple(group_of[pid].param(pid) for pid in wave.params if last[pid] == index)
            if params:
                atoms.append((index, params))
        return atoms

    @staticmethod
    def _build_broadcast_slots(atoms_by_coord, local_coord: int) -> tuple[BroadcastSlot, ...]:
        """Zip every coordinate's atoms into one collective order shared by all replicas."""
        width = max((len(atoms) for atoms in atoms_by_coord), default=0)
        return tuple(
            BroadcastSlot(coord, atoms[i][1], atoms[i][0] if coord == local_coord else None)
            for i in range(width)
            for coord, atoms in enumerate(atoms_by_coord)
            if i < len(atoms)
        )

    def _build_plan(self, signature: tuple[int, ...], groups, params) -> MuonPlan:
        """Order waves per replica coordinate, then build this rank's waves for its own coordinate.

        Under HSDP every coordinate is ordered so all replicas agree on the
        broadcast schedule; only the local coordinate's waves run here, so
        only they get exchange layouts.
        """
        slots: tuple[BroadcastSlot, ...] = ()
        if self._replica_size > 1:
            atoms_by_coord, local = [], None
            for coord in range(self._replica_size):
                group_of, ordered = self._waves(groups, params, replica_coord=coord)
                atoms_by_coord.append(self._broadcast_atoms(ordered, group_of))
                if coord == self._replica_rank:
                    local = (group_of, ordered)
            group_of, ordered = local
            slots = self._build_broadcast_slots(atoms_by_coord, self._replica_rank)
        else:
            group_of, ordered = self._waves(groups, params)
        plan = MuonPlan(signature, self._final_waves(ordered), group_of, slots)
        plan.validate()
        return plan
