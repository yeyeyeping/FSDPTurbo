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

"""What a Muon parameter is, and the rule a parameter type follows.

Each parameter is described once by a :class:`ParamSpec`. A
:class:`MuonParamGroup` type finds its parameters in the model before the
optimizer exists (:meth:`~MuonParamGroup.discover`), claims them
(:meth:`~MuonParamGroup.match`), splits each into :class:`ParamUnit`
matrices for the planner (:meth:`~MuonParamGroup.describe`), orthogonalizes
owner batches (:meth:`~MuonParamGroup.compute`) and writes updates back
(:meth:`~MuonParamGroup.apply`). Moving matrices between ranks belongs to the
execution, so a new type only describes and computes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import torch
import torch.distributed as dist
from torch import nn

from ...common.state_residency import DTensor, Replicate, Shard, local_of
from ..algorithm import apply_param_updates_foreach

if TYPE_CHECKING:
    from ..plan.exchange import RegionUpdate

Update = torch.Tensor | list[torch.Tensor]


def chunk_range(size: int, chunks: int, index: int) -> tuple[int, int]:
    """Return the contiguous range used by DTensor chunk sharding."""
    chunk_size = (int(size) + int(chunks) - 1) // int(chunks)
    start = min(int(index) * chunk_size, int(size))
    return start, min(start + chunk_size, int(size))


def newton_schulz_flops(rows: int, columns: int, steps: int = 5) -> int:
    """Estimate Newton-Schulz FLOPs for a matrix and iteration count."""
    short, long_side = sorted((max(1, int(rows)), max(1, int(columns))))
    return int(steps) * (4 * short * short * long_side + 2 * short * short * short)


def matrix_shard(tensor: torch.Tensor) -> tuple[dist.ProcessGroup, int] | None:
    """The mesh group and matrix dimension (``0`` rows / ``1`` cols) a weight is sharded on.

    ``None`` means every rank holds whole matrices: a plain tensor, size-1
    groups, or a 3-D fused expert weight sharded only on its leading expert
    axis. For 3-D weights the matrix dimensions are the last two. Layouts no
    owner exchange can serve (other placements, two matrix-cutting shards)
    raise ``ValueError``.
    """
    if not isinstance(tensor, DTensor):
        return None
    offset = 1 if tensor.ndim == 3 else 0
    result: tuple[dist.ProcessGroup, int] | None = None
    for mesh_dim, placement in enumerate(tensor.placements):
        if isinstance(placement, Replicate):
            continue
        if placement.__class__ is not Shard:
            raise ValueError(f"unsupported placement {placement}")
        matrix_dim = placement.dim - offset
        if matrix_dim < 0:
            continue
        group = tensor.device_mesh.get_group(mesh_dim)
        if group.size() > 1:
            if result is not None:
                raise ValueError("matrix is sharded on more than one mesh dimension")
            result = (group, matrix_dim)
    return result


@dataclass(frozen=True, eq=False)
class ParamSpec:
    """The static description of one Muon parameter.

    ``source_group`` indexes the optimizer's ``param_groups``, whose live
    coefficients are read at every step. ``claimed_by`` is the type whose
    :meth:`MuonParamGroup.discover` found the parameter, and ``layout`` what
    it found. ``replica_coord`` is the HSDP replica that keeps its momentum
    and runs its Newton-Schulz.
    """

    param: nn.Parameter
    name: str
    source_group: int
    claimed_by: type[MuonParamGroup] | None = None
    layout: Any = None
    replica_coord: int = 0

    @property
    def param_id(self) -> int:
        return id(self.param)


@dataclass(frozen=True)
class ParamUnit:
    """Rows ``[row0, row0 + rows)`` of one ``[total_rows, cols]`` matrix: one Newton-Schulz input.

    A unit is a whole 2-D weight, a head or an expert. ``index`` selects an
    expert of a batched local tensor. ``process_group`` is the group the
    rows are sharded on (``None`` when every rank holds them whole)
    and ``owner`` the group rank that orthogonalizes the unit; ``None`` lets
    the planner choose.
    """

    param_id: int
    rows: int
    cols: int
    total_rows: int
    steps: int
    row0: int = 0
    index: int | None = None
    process_group: dist.ProcessGroup | None = None
    owner: int | None = None

    @property
    def numel(self) -> int:
        return self.rows * self.cols

    @property
    def cost(self) -> int:
        return newton_schulz_flops(self.rows, self.cols, self.steps)

    def segments(self, world: int) -> Iterator[tuple[int, int, int, int]]:
        """Yield ``(rank, start, end, local_start)`` for every rank holding rows of this unit."""
        chunk = -(-self.total_rows // world)
        if chunk == 0 or self.rows == 0:
            return
        stop = self.row0 + self.rows
        for rank in range(self.row0 // chunk, min(world, -(-stop // chunk))):
            band_start, band_end = chunk_range(self.total_rows, world, rank)
            start, end = max(self.row0, band_start), min(stop, band_end)
            if start < end:
                yield rank, start - self.row0, end - self.row0, start - band_start

    def view(self, local: torch.Tensor) -> torch.Tensor:
        """The ``[local_rows, cols]`` view of this unit's matrix on this rank."""
        return local if self.index is None else local[self.index]

    def region(self, local: torch.Tensor, start: int, stop: int) -> torch.Tensor:
        """Experts ``[start, stop)`` of an expert unit's tensor, else local rows ``[start, stop)``."""
        return local[start:stop]


@dataclass(frozen=True)
class NSOptions:
    """Newton-Schulz kernel settings shared by every owner batch of one optimizer."""

    hybrid_ns: bool = False
    gram_ns: bool = True
    gram_reset_steps: int = 2


class MuonParamGroup(ABC):
    """Parameters that share one Muon rule, and that rule's Newton-Schulz and write-back.

    Each member keeps its PyTorch parameter group (``ParamSpec.source_group``),
    whose live ``lr``, ``weight_decay`` and ``matched_adamw_rms`` are read at
    write-back. Class attributes declare grouping and planning policy:

    * ``PLAN_OPTIONS``: group options whose change rebuilds groups and the plan;
    * ``param_group_per_member``: ``prepare_param_groups`` gives each member its
      own PyTorch parameter group;
    * ``split_local_params``: in a bucket that communicates, parameters whose
      units all stay on their owners get their own local waves;
    * ``indexed_exchange``: waves move rows by planned device indices, which
      needs one column count per wave and a tensor from ``compute``;
    * ``hsdp_small_scatter_tail``: under HSDP this type allows the
      locals-first order whose smallest local wave covers the last scatter.
    """

    PLAN_OPTIONS: ClassVar[tuple[str, ...]] = ("momentum", "nesterov", "ns_steps")
    param_group_per_member: ClassVar[bool] = False
    split_local_params: ClassVar[bool] = False
    indexed_exchange: ClassVar[bool] = False
    hsdp_small_scatter_tail: ClassVar[bool] = True

    def __init__(self, specs: Sequence[ParamSpec], param_groups: Sequence[Mapping[str, Any]]) -> None:
        """``param_groups`` is the optimizer's live list, indexed by ``ParamSpec.source_group``."""
        self.specs = {spec.param_id: spec for spec in specs}
        self._param_groups = param_groups

    @property
    def members(self) -> tuple[nn.Parameter, ...]:
        return tuple(spec.param for spec in self.specs.values())

    def param(self, param_id: int) -> nn.Parameter:
        """The member with ``id(param) == param_id``."""
        return self.specs[param_id].param

    def options(self, param_id: int) -> Mapping[str, Any]:
        """The member's live PyTorch parameter group."""
        return self._param_groups[self.specs[param_id].source_group]

    @staticmethod
    def shard_of(spec: ParamSpec) -> tuple[dist.ProcessGroup | None, int]:
        """The group and matrix dimension the gradient is sharded on; ``(None, 0)`` when whole."""
        try:
            shard = matrix_shard(spec.param.grad)
        except ValueError as error:
            raise RuntimeError(f"Muon cannot exchange {spec.name}: {error}") from None
        return shard if shard is not None else (None, 0)

    @classmethod
    def discover(cls, model: nn.Module, params: Sequence[nn.Parameter], **model_options: Any) -> dict[int, Any]:
        """Layouts of the ``params`` this type recognizes in ``model``, by ``id``.

        Runs in ``Muon.prepare_param_groups`` before the optimizer exists; a
        discovered parameter reaches :meth:`match` with ``ParamSpec.claimed_by``
        set to this type and ``ParamSpec.layout`` to its layout, which may be
        ``None``. ``model_options`` are the model keywords of ``Muon.MODEL_OPTIONS``.
        """
        return {}

    @classmethod
    def match(cls, spec: ParamSpec, options: Mapping[str, Any]) -> bool:
        """Whether this type owns ``spec``'s parameter, given its PyTorch group ``options``.

        Types are tried in registration order. By default a type owns what it discovered.
        """
        return spec.claimed_by is cls

    @abstractmethod
    def describe(self, specs: Sequence[ParamSpec]) -> list[ParamUnit]:
        """The Newton-Schulz units of every active member in ``specs``, member by member in order."""

    @abstractmethod
    def compute(self, matrices: torch.Tensor, steps: int, options: NSOptions) -> Update:
        """Orthogonalize and scale ``[count, rows, cols]`` matrices.

        Returns the same shape, or a list with one matrix each when ``indexed_exchange`` is off.
        """

    @abstractmethod
    def effective_lr(self, param: nn.Parameter, options: Mapping[str, Any]) -> float:
        """The step size of an orthogonal update with ``options``' current coefficients."""

    def apply(self, region_updates: Sequence[RegionUpdate]) -> None:
        """Decay and update each region once with its parameter's live coefficients.

        Regions of one parameter never overlap across the plan, so a parameter
        split over several waves is still decayed exactly once per step.
        """
        coefficients: dict[int, tuple[float, float, float]] = {}
        entries = []
        for unit, start, stop, update in region_updates:
            pid = unit.param_id
            if pid not in coefficients:
                options = self.options(pid)
                coefficients[pid] = (
                    options["lr"],
                    options["weight_decay"],
                    self.effective_lr(self.param(pid), options),
                )
            target = unit.region(local_of(self.param(pid)), start, stop)
            entries.append((target, update, *coefficients[pid]))
        apply_param_updates_foreach(entries)
