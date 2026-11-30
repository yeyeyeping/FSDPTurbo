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

"""One owner-exchange wave: its static layout on this rank and the transfer that runs it.

Each rank holds the ``chunk_range`` row shard of every canonical matrix of
its process group, so the peer traffic of a wave follows from its
:class:`~..param_group.ParamUnit` s alone. A unit whose rows all live on its
owner needs no traffic; a wave of only such units is local.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.distributed as dist

from ..comm import CommManager, Pending, global_group_rank, rank_and_world

if TYPE_CHECKING:
    from ..param_group import MuonParamGroup, ParamUnit

# Packed P2P payload. Matches torchtitan communication_dtype.
NS_COMM_DTYPE = torch.bfloat16


def to_comm_dtype(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dtype == NS_COMM_DTYPE:
        return tensor
    return tensor.to(dtype=NS_COMM_DTYPE)


def copy_cast_(dest: torch.Tensor, src: torch.Tensor) -> None:
    if src.dtype != dest.dtype:
        src = src.to(dtype=dest.dtype)
    dest.copy_(src)


# A unit's rows on one rank: unit-relative [start, end) and the rank-local row.
Segment = tuple[int, int, int, int]  # (unit_index, start, end, local_start)
# Segments exchanged with one peer, and their element count.
PeerSegments = tuple[int, int, tuple[Segment, ...]]  # (peer, numel, segments)
# Rows [start, end) of ``count`` consecutive matrices of one owner batch,
# filled from consecutive segments; ``segment`` is the first one's position.
CopyRun = tuple[int, int, int, int, int, int]  # (batch, first, count, start, end, segment)
# What one wave touches of a parameter on this rank: ``ParamUnit.region``
# rows (experts for expert units) [start, stop) of the unit's local tensor.
Region = tuple[int, int, int]  # (unit_index, start, stop)


class NSBatch(NamedTuple):
    """Same-shape matrices one owner orthogonalizes together: ``[count, rows, cols]``."""

    matrices: torch.Tensor
    steps: int


class RegionUpdate(NamedTuple):
    """The update of ``unit.region(local, start, stop)`` on this rank."""

    unit: ParamUnit
    start: int
    stop: int
    update: torch.Tensor


@dataclass(frozen=True)
class IndexedLayout:
    """Device row indices that move a one-``cols`` wave with a few kernels.

    The ``regions`` concatenate into ``rows`` source rows. ``send`` lists
    the source rows sent to each owner of ``Wave.sends`` in order, ``recv``
    the NS rows each peer of ``Wave.recvs`` fills, and ``own_source`` /
    ``own_ns`` the rows this rank keeps. The scatter runs them in reverse,
    so updates come back in source-row order. ``own_identity`` marks a wave
    whose source rows already are its NS rows (no index is stored).
    """

    cols: int
    regions: tuple[Region, ...]
    shapes: tuple[tuple[int, ...], ...]  # ``ParamUnit.region`` shape of each region
    rows: int
    ns_rows: int
    send: torch.Tensor | None
    recv: torch.Tensor | None
    own_source: torch.Tensor | None
    own_ns: torch.Tensor | None
    own_identity: bool = False


@dataclass(frozen=True, eq=False)
class Wave:
    """One scheduled wave: units of one parameter group on one process group, and this rank's part in it.

    ``communicates`` is false when every unit's rows sit on its owner; such a
    wave posts no gather or scatter. A parameter split into several units may
    span several waves; ``first_use`` / ``last_use`` list the parameters whose
    momentum is updated here and whose input is released after here.
    ``nbytes`` counts the global bf16 bytes, identical on every rank.

    The remaining fields are this rank's static exchange layout, in a
    rank-consistent order. ``sends`` lists the segments this rank gathers to
    each owner (and the scatter brings back); ``recvs`` the segments each
    peer gathers to this rank as owner (and the scatter returns). ``batches``
    holds the owned unit indices per ``(rows, cols, steps)`` batch.
    ``recv_runs`` has one run list per ``recvs`` peer, in the same order.
    """

    wave_id: int
    group: MuonParamGroup
    units: tuple[ParamUnit, ...]
    process_group: dist.ProcessGroup | None
    communicates: bool
    first_use: tuple[int, ...]
    last_use: tuple[int, ...]
    nbytes: int
    own: tuple[Segment, ...]
    sends: tuple[PeerSegments, ...]
    recvs: tuple[PeerSegments, ...]
    global_ranks: tuple[tuple[int, int], ...]
    batches: tuple[tuple[int, ...], ...]
    own_runs: tuple[CopyRun, ...]
    recv_runs: tuple[tuple[CopyRun, ...], ...]
    indexed: IndexedLayout | None

    @cached_property
    def referenced_params(self) -> tuple[int, ...]:
        """Parameters with a unit in this wave, in unit order."""
        return tuple(dict.fromkeys(unit.param_id for unit in self.units))


def build_wave(
    wave_id: int,
    group: MuonParamGroup,
    units: Sequence[ParamUnit],
    process_group: dist.ProcessGroup | None,
    *,
    communicates: bool,
    first_use: tuple[int, ...] = (),
    last_use: tuple[int, ...] = (),
    nbytes: int = 0,
    indexed_device: torch.device | None = None,
) -> Wave:
    """Derive this rank's sends and receives without touching tensor values.

    Senders list an owner's units in unit order and owners list their units
    in unit order too, so packed buffers line up on both sides. With
    ``indexed_device`` the wave also gets an :class:`IndexedLayout` there.
    """
    rank, world = rank_and_world(process_group)
    own: list[Segment] = []
    to_owner: dict[int, list[Segment]] = {}
    from_peer: dict[int, list[Segment]] = {}
    for index, unit in enumerate(units):
        for peer, start, end, local_start in unit.segments(world):
            segment = (index, start, end, local_start)
            if unit.owner == rank:
                if peer == rank:
                    own.append(segment)
                else:
                    from_peer.setdefault(peer, []).append(segment)
            elif peer == rank:
                to_owner.setdefault(unit.owner, []).append(segment)

    def peer_segments(by_peer: dict[int, list[Segment]]) -> tuple[PeerSegments, ...]:
        return tuple(
            (peer, sum((end - start) * units[index].cols for index, start, end, _ in segments), tuple(segments))
            for peer, segments in sorted(by_peer.items())
        )

    batches: dict[tuple[int, int, int], list[int]] = {}
    for index, unit in enumerate(units):
        if unit.owner == rank:
            batches.setdefault((unit.rows, unit.cols, unit.steps), []).append(index)
    peers = sorted(set(to_owner) | set(from_peer))
    sends = [to_owner[peer] for peer in sorted(to_owner)]
    recvs = [from_peer[peer] for peer in sorted(from_peer)]
    return Wave(
        wave_id=wave_id,
        group=group,
        units=tuple(units),
        process_group=process_group,
        communicates=communicates,
        first_use=first_use,
        last_use=last_use,
        nbytes=nbytes,
        own=tuple(own),
        sends=peer_segments(to_owner),
        recvs=peer_segments(from_peer),
        global_ranks=tuple((peer, global_group_rank(process_group, peer)) for peer in peers),
        batches=tuple(tuple(members) for members in batches.values()),
        own_runs=_copy_runs(batches.values(), own, merge=False),
        recv_runs=tuple(_copy_runs(batches.values(), segments, merge=True) for segments in recvs),
        indexed=(
            None
            if indexed_device is None
            else _indexed_layout(units, own, sends, recvs, list(batches.values()), indexed_device)
        ),
    )


def _copy_runs(batches, segments: Sequence[Segment], *, merge: bool) -> tuple[CopyRun, ...]:
    """Place segments in owner batches; ``merge`` joins those filling the same rows of consecutive matrices."""
    slot = {index: (batch, row) for batch, members in enumerate(batches) for row, index in enumerate(members)}
    runs: list[CopyRun] = []
    for position, (index, start, end, _) in enumerate(segments):
        batch, row = slot[index]
        if merge and runs:
            b, first, count, s, e, head = runs[-1]
            if (b, first + count, s, e) == (batch, row, start, end):
                runs[-1] = (b, first, count + 1, s, e, head)
                continue
        runs.append((batch, row, 1, start, end, position))
    return tuple(runs)


def _indexed_layout(units, own, sends, recvs, batches, device: torch.device) -> IndexedLayout:
    """Row indices for a wave whose units share ``cols`` and, per parameter, form one region."""
    widths = {unit.cols for unit in units}
    if len(widths) != 1:
        raise ValueError(f"an indexed Muon wave needs one column count, got {sorted(widths)}")
    cols = widths.pop()

    def key(segment: Segment) -> tuple[int, int, int]:
        """(region coordinate, its source rows, row offset inside it) of a segment."""
        index, start, end, local_start = segment
        if units[index].index is not None:
            return units[index].index, end - start, local_start
        return local_start, 1, 0

    spans: dict[int, list[int]] = {}  # pid -> [first unit, lo, hi, covered, rows per coordinate]
    for segment in [*own, *(s for segments in sends for s in segments)]:
        index, start, end, _ = segment
        coord, scale, _ = key(segment)
        size = 1 if units[index].index is not None else end - start
        span = spans.setdefault(units[index].param_id, [index, coord, coord + size, 0, scale])
        span[0], span[1], span[2] = min(span[0], index), min(span[1], coord), max(span[2], coord + size)
        span[3] += size
    regions, shapes, offset, origin = [], [], 0, {}
    for pid, (index, lo, hi, covered, scale) in sorted(spans.items(), key=lambda item: item[1][0]):
        if covered != hi - lo:
            raise ValueError(f"Muon wave touches a non-contiguous part of parameter {pid}")
        regions.append((index, lo, hi))
        shapes.append((hi - lo, scale, cols) if units[index].index is not None else (hi - lo, cols))
        origin[pid] = (offset, lo, scale)
        offset += (hi - lo) * scale

    def source_rows(segment: Segment) -> range:
        index, start, end, _ = segment
        base, lo, scale = origin[units[index].param_id]
        coord, _, inner = key(segment)
        first = base + (coord - lo) * scale + inner
        return range(first, first + end - start)

    ns_row, ns_rows = {}, 0
    for members in batches:
        for index in members:
            ns_row[index] = ns_rows
            ns_rows += units[index].rows

    def ns_range(segment: Segment) -> range:
        index, start, end, _ = segment
        return range(ns_row[index] + start, ns_row[index] + end)

    def tensor(rows: list[int]) -> torch.Tensor | None:
        return torch.tensor(rows, dtype=torch.long, device=device) if rows else None

    own_source = [row for s in own for row in source_rows(s)]
    own_ns = [row for s in own for row in ns_range(s)]
    # Typical for local waves: every row is kept, in the same order.
    identity = own_source == own_ns == list(range(offset)) and offset == ns_rows
    return IndexedLayout(
        cols=cols,
        regions=tuple(regions),
        shapes=tuple(shapes),
        rows=offset,
        ns_rows=ns_rows,
        send=tensor([row for segments in sends for s in segments for row in source_rows(s)]),
        recv=tensor([row for segments in recvs for s in segments for row in ns_range(s)]),
        own_source=None if identity else tensor(own_source),
        own_ns=None if identity else tensor(own_ns),
        own_identity=identity and offset > 0,
    )


class ExchangeWave:
    """Moves one wave's unit rows to their owners and the updates back.

    Owners stack same-shape units into :class:`NSBatch` es. A wave that does
    not communicate only assembles its own rows and posts nothing. Every
    buffer handed to ``comm`` stays referenced until the matching wait.
    ``send_aliases`` may give, per owner, one contiguous comm-dtype run that
    already is the whole gather payload.
    """

    def __init__(
        self,
        wave: Wave,
        locals_by_param: dict[int, torch.Tensor],
        comm: CommManager,
        *,
        send_aliases: dict[int, torch.Tensor] | None = None,
    ) -> None:
        self.wave = wave
        self.units = wave.units
        self.locals = locals_by_param
        self._comm = comm
        self._send_aliases = send_aliases or {}
        self._global_ranks = dict(wave.global_ranks)
        device = next(iter(locals_by_param.values())).device
        self.comm_ref = torch.empty(0, dtype=NS_COMM_DTYPE, device=device)
        self._batches: list[torch.Tensor] | None = None
        self._outputs: list[torch.Tensor | list[torch.Tensor]] = []
        self._send: dict[int, torch.Tensor] = {}
        self._recv: dict[int, torch.Tensor] = {}
        self._pending: Pending[None] | None = None

    def _source(self, segment: Segment) -> torch.Tensor:
        index, start, end, local_start = segment
        unit = self.units[index]
        return unit.view(self.locals[unit.param_id])[local_start : local_start + end - start]

    def _assemble_own(self) -> None:
        """Allocate one batch per owned shape and copy this rank's own rows in."""
        self._batches = []
        for members in self.wave.batches:
            unit = self.units[members[0]]
            self._batches.append(self.comm_ref.new_empty((len(members), unit.rows, unit.cols)))
        for batch, first, _, start, end, head in self.wave.own_runs:
            copy_cast_(self._batches[batch][first, start:end], self._source(self.wave.own[head]))

    def _post(self) -> None:
        if self.wave.communicates:
            self._pending = self._comm.exchange(
                self._recv,
                self._send,
                self.wave.process_group,
                global_ranks=self._global_ranks,
                reference=self.comm_ref,
            )

    def _wait(self) -> None:
        if self._pending is not None:
            self._pending.wait()
            self._pending = None

    def post_gather(self) -> None:
        for owner, _, segments in self.wave.sends:
            alias = self._send_aliases.get(owner)
            if alias is None:
                alias = to_comm_dtype(torch.cat([self._source(s).reshape(-1) for s in segments])).contiguous()
            self._send[owner] = alias
        self._recv = {peer: self.comm_ref.new_empty(numel) for peer, numel, _ in self.wave.recvs}
        self._assemble_own()
        self._post()

    def wait_gather(self) -> None:
        self._wait()
        for (peer, _, _), runs in zip(self.wave.recvs, self.wave.recv_runs):
            packed, offset = self._recv[peer], 0
            for batch, first, count, start, end, _ in runs:
                target = self._batches[batch][first : first + count, start:end]
                numel = target.numel()
                target.copy_(packed[offset : offset + numel].view(target.shape))
                offset += numel
        self._send, self._recv = {}, {}

    def take_batches(self) -> list[NSBatch]:
        """Owner batches in plan order (a local wave assembles them here); the wave drops its references."""
        if self._batches is None:
            self._assemble_own()
        batches = [
            NSBatch(batch, self.units[members[0]].steps) for members, batch in zip(self.wave.batches, self._batches)
        ]
        self._batches = []
        return batches

    def post_scatter(self, outputs: list[torch.Tensor | list[torch.Tensor]]) -> None:
        """Send each batch's update rows back; an output may be a tensor or a list of matrices."""
        self._outputs = outputs
        for (peer, numel, _), runs in zip(self.wave.recvs, self.wave.recv_runs):
            packed, offset = self.comm_ref.new_empty(numel), 0
            for batch, first, count, start, end, _ in runs:
                out = outputs[batch]
                sources = (
                    [out[first : first + count, start:end]]
                    if torch.is_tensor(out)
                    else [matrix[start:end] for matrix in out[first : first + count]]
                )
                for source in sources:
                    size = source.numel()
                    copy_cast_(packed[offset : offset + size].view(source.shape), source)
                    offset += size
            self._send[peer] = packed
        self._recv = {peer: self.comm_ref.new_empty(numel) for peer, numel, _ in self.wave.sends}
        self._post()

    def wait_scatter(self) -> list[RegionUpdate]:
        self._wait()
        own = self.wave.own
        results = []
        for batch, first, _, start, end, head in self.wave.own_runs:
            results.append(self._result(own[head], self._outputs[batch][first][start:end]))
        for peer, _, segments in self.wave.sends:
            packed, offset = self._recv[peer], 0
            for segment in segments:
                index, start, end, _ = segment
                count = (end - start) * self.units[index].cols
                results.append(self._result(segment, packed[offset : offset + count].view(end - start, -1)))
                offset += count
        self._send, self._recv, self._outputs = {}, {}, []
        return results

    def _result(self, segment: Segment, update: torch.Tensor) -> RegionUpdate:
        """An expert segment is its expert's whole local band; any other is local rows."""
        index, start, end, local_start = segment
        unit = self.units[index]
        if unit.index is not None:
            return RegionUpdate(unit, unit.index, unit.index + 1, update.unsqueeze(0))
        return RegionUpdate(unit, local_start, local_start + end - start, update)


class IndexedExchangeWave(ExchangeWave):
    """An :class:`ExchangeWave` whose rows move by the wave's :class:`IndexedLayout`.

    Host work per step is one view per touched parameter and per peer plus a
    few gather/scatter kernels, however many heads or experts the wave holds.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.layout: IndexedLayout = self.wave.indexed
        self._ns_input: torch.Tensor | None = None
        self._source_rows: torch.Tensor | None = None
        self._result_rows: torch.Tensor | None = None
        self._received: torch.Tensor | None = None

    def _rows(self, rows: int) -> torch.Tensor:
        return self.comm_ref.new_empty((rows, self.layout.cols))

    @staticmethod
    def _split(rows: torch.Tensor, peers: Sequence[PeerSegments]) -> dict[int, torch.Tensor]:
        flat, offset, views = rows.view(-1), 0, {}
        for peer, numel, _ in peers:
            views[peer] = flat[offset : offset + numel]
            offset += numel
        return views

    def _assemble_own(self) -> None:
        layout = self.layout
        pieces = []
        for index, start, stop in layout.regions:
            unit = self.units[index]
            pieces.append(unit.region(self.locals[unit.param_id], start, stop).reshape(-1, layout.cols))
        # A rank may hold no rows of the wave (more ranks than rows).
        self._source_rows = to_comm_dtype(torch.cat(pieces)) if pieces else self._rows(0)
        if layout.own_identity:
            self._ns_input = self._source_rows
            return
        self._ns_input = self._rows(layout.ns_rows)
        if layout.own_source is not None:
            self._ns_input.index_copy_(0, layout.own_ns, self._source_rows.index_select(0, layout.own_source))

    def post_gather(self) -> None:
        self._assemble_own()
        if self.layout.send is not None:
            self._send = self._split(self._source_rows.index_select(0, self.layout.send), self.wave.sends)
        self._source_rows = None
        if self.layout.recv is not None:
            self._received = self._rows(self.layout.recv.numel())
            self._recv = self._split(self._received, self.wave.recvs)
        self._post()

    def wait_gather(self) -> None:
        self._wait()
        if self.layout.recv is not None:
            self._ns_input.index_copy_(0, self.layout.recv, self._received)
        self._send, self._recv, self._received = {}, {}, None

    def take_batches(self) -> list[NSBatch]:
        if self._ns_input is None:
            self._assemble_own()
            self._source_rows = None
        cols, offset, batches = self.layout.cols, 0, []
        for members in self.wave.batches:
            unit = self.units[members[0]]
            rows = len(members) * unit.rows
            batches.append(
                NSBatch(self._ns_input[offset : offset + rows].view(len(members), unit.rows, cols), unit.steps)
            )
            offset += rows
        self._ns_input = None
        return batches

    def post_scatter(self, outputs: list[torch.Tensor | list[torch.Tensor]]) -> None:
        rows = [output.reshape(-1, self.layout.cols) for output in outputs]
        self._result_rows = rows[0] if len(rows) == 1 else torch.cat(rows) if rows else None
        if self.layout.recv is not None:
            self._send = self._split(self._result_rows.index_select(0, self.layout.recv), self.wave.recvs)
        if self.layout.send is not None:
            self._received = self._rows(self.layout.send.numel())
            self._recv = self._split(self._received, self.wave.sends)
        self._post()

    def wait_scatter(self) -> list[RegionUpdate]:
        self._wait()
        layout = self.layout
        updates = self._result_rows if layout.own_identity else self._rows(layout.rows)
        if layout.send is not None:
            updates.index_copy_(0, layout.send, self._received)
        if layout.own_source is not None:
            updates.index_copy_(0, layout.own_source, self._result_rows.index_select(0, layout.own_ns))
        results, offset = [], 0
        for (index, start, stop), shape in zip(layout.regions, layout.shapes):
            rows = math.prod(shape[:-1])
            results.append(RegionUpdate(self.units[index], start, stop, updates[offset : offset + rows].view(shape)))
            offset += rows
        self._send, self._recv, self._received, self._result_rows = {}, {}, None, None
        return results
