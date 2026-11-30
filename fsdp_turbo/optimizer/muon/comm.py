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

"""Muon communication: owner exchange (P2P / AllToAll), control metadata
and async replicate broadcast, shared by one optimizer through :class:`CommManager`.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache
from typing import Any, Dict, Generic, List, Optional, Protocol, Sequence, Tuple, TypeVar

import torch
import torch.distributed as dist

from ..common.state_residency import local_of

# HSDP broadcast buffers are padded to this many bytes per slice.
BROADCAST_ALIGNMENT_BYTES = 512
MUON_COMM_P2P = "p2p"
MUON_COMM_ALLTOALL = "alltoall"
_MUON_COMM_MODES = (MUON_COMM_P2P, MUON_COMM_ALLTOALL)
# Ready training broadcasts launch as async collectives up to this many bytes;
# a lower cap left them queued until the step ended, after NS had finished.
_BROADCAST_LAUNCH_BYTES = 16 << 30

ResultT = TypeVar("ResultT")


class Waitable(Protocol):
    """A posted communication handle, such as ``dist.Work``."""

    def wait(self) -> object: ...


class Pending(Generic[ResultT]):
    """An asynchronous result: ``wait`` drains its works once, then returns the finished value.

    ``finish`` runs after the works complete and may read the buffers they filled.
    Every buffer a work touches must stay referenced until ``wait`` returns.
    """

    def __init__(self, works: Sequence[Waitable] = (), finish: Callable[[], ResultT] | None = None) -> None:
        self._works = list(works)
        self._finish = finish
        self._value: ResultT | None = None

    @classmethod
    def ready(cls, value: ResultT) -> Pending[ResultT]:
        """A result that is already available."""
        pending = cls()
        pending._value = value
        return pending

    def wait(self) -> ResultT:
        drain_works(self._works)
        if self._finish is not None:
            self._value, self._finish = self._finish(), None
        return self._value


def global_group_rank(group: dist.ProcessGroup, group_rank: int) -> int:
    if group is None or group is dist.group.WORLD:
        return group_rank
    return dist.get_global_rank(group, group_rank)


def rank_and_world(group: dist.ProcessGroup | None) -> tuple[int, int]:
    """This rank and the group size; a ``None`` group is this rank alone."""
    if group is None:
        return 0, 1
    return dist.get_rank(group), group.size()


def group_key(group: dist.ProcessGroup | None) -> tuple[int, ...] | None:
    """Global ranks of ``group``; identical on every member."""
    if group is None:
        return None
    return tuple(global_group_rank(group, rank) for rank in range(group.size()))


def _post_p2p(ops: List[dist.P2POp]) -> List[Any]:
    if not ops:
        return []
    if hasattr(dist, "batch_isend_irecv"):
        return list(dist.batch_isend_irecv(ops))
    works = []
    for op in ops:
        if op.op is dist.irecv or op.op == dist.irecv:
            works.append(dist.irecv(op.tensor, op.peer, group=op.group))
        else:
            works.append(dist.isend(op.tensor, op.peer, group=op.group))
    return [work for work in works if work is not None]


def wait_works(works: Sequence[Any]) -> None:
    for work in works:
        work.wait()


def drain_works(works: List[Any]) -> None:
    """Wait all works, then clear the list."""
    wait_works(works)
    works.clear()


def normalize_muon_comm(mode: str) -> str:
    """Return ``p2p`` or ``alltoall``."""
    value = str(mode).strip().lower()
    if value not in _MUON_COMM_MODES:
        raise ValueError(f"muon_comm must be one of {_MUON_COMM_MODES}, got {mode!r}")
    return value


class _AllToAllExchange:
    """One async AlltoAllV whose ``wait`` copies into the caller's recv buffers.

    The input buffer stays referenced until ``wait`` so the collective can
    read it after ``post_peer_exchange`` returns.
    """

    def __init__(
        self,
        work: Any,
        input_buffer: torch.Tensor,
        output_buffer: torch.Tensor,
        output_splits: Sequence[int],
        receive_buffers: Dict[int, torch.Tensor],
    ) -> None:
        self._work = work
        self._input_buffer = input_buffer
        self._output_buffer = output_buffer
        self._output_splits = list(output_splits)
        self._receive_buffers = receive_buffers
        self._done = False

    def wait(self) -> bool:
        if self._done:
            return True
        if self._work is not None:
            self._work.wait()
        offset = 0
        for peer, count in enumerate(self._output_splits):
            if not count:
                continue
            destination = self._receive_buffers[peer]
            destination.copy_(self._output_buffer[offset : offset + count].view_as(destination))
            offset += count
        self._input_buffer = None
        self._output_buffer = None
        self._done = True
        return True


def _exchange_reference(
    receive_buffers: Dict[int, torch.Tensor],
    send_buffers: Dict[int, torch.Tensor],
    reference: Optional[torch.Tensor],
) -> torch.Tensor:
    for peer in sorted(receive_buffers):
        return receive_buffers[peer]
    for peer in sorted(send_buffers):
        return send_buffers[peer]
    if reference is None:
        raise RuntimeError(
            "alltoall owner exchange needs a reference tensor when this rank has no send or receive payload"
        )
    return reference


def _post_alltoall(
    receive_buffers: Dict[int, torch.Tensor],
    send_buffers: Dict[int, torch.Tensor],
    group: dist.ProcessGroup,
    reference: Optional[torch.Tensor],
) -> List[Any]:
    """Pack peer payloads in group-rank order and launch ``all_to_all_single``.

    Missing peers are zero splits. Every member of ``group`` enters the
    collective, including a rank with no local traffic.
    """
    world_size = dist.get_world_size(group)
    for peer in set(receive_buffers) | set(send_buffers):
        if not 0 <= int(peer) < world_size:
            raise ValueError(f"peer {peer} outside group world size {world_size}")
    template = _exchange_reference(receive_buffers, send_buffers, reference)
    input_splits = [int(send_buffers[peer].numel()) if peer in send_buffers else 0 for peer in range(world_size)]
    output_splits = [int(receive_buffers[peer].numel()) if peer in receive_buffers else 0 for peer in range(world_size)]
    pieces = []
    for peer in range(world_size):
        if peer not in send_buffers:
            continue
        piece = send_buffers[peer].reshape(-1)
        if piece.dtype != template.dtype:
            piece = piece.to(dtype=template.dtype)
        pieces.append(piece.contiguous())
    input_buffer = torch.cat(pieces).contiguous() if pieces else template.new_empty(0)
    output_buffer = template.new_empty(sum(output_splits))
    work = dist.all_to_all_single(
        output_buffer,
        input_buffer,
        output_split_sizes=output_splits,
        input_split_sizes=input_splits,
        group=group,
        async_op=True,
    )
    return [
        _AllToAllExchange(
            work,
            input_buffer,
            output_buffer,
            output_splits,
            receive_buffers,
        )
    ]


def post_peer_exchange(
    receive_buffers: Dict[int, torch.Tensor],
    send_buffers: Dict[int, torch.Tensor],
    group: dist.ProcessGroup,
    global_ranks: Optional[Dict[int, int]] = None,
    reference: Optional[torch.Tensor] = None,
    mode: str = MUON_COMM_P2P,
) -> List[Any]:
    """Launch at most one packed tensor per peer; caller must wait.

    ``mode="alltoall"`` uses one ``all_to_all_single`` (HCCL AlltoAllV).
    The default ``p2p`` path posts ``batch_isend_irecv``. ``reference`` supplies
    dtype and device when this rank's alltoall payload is empty.
    """
    if mode == MUON_COMM_ALLTOALL:
        return _post_alltoall(receive_buffers, send_buffers, group, reference)
    ops: List[dist.P2POp] = []
    for peer in sorted(set(receive_buffers) | set(send_buffers)):
        if global_ranks is not None and peer in global_ranks:
            global_peer = global_ranks[peer]
        else:
            global_peer = global_group_rank(group, peer)
        if peer in receive_buffers:
            ops.append(
                dist.P2POp(
                    dist.irecv,
                    receive_buffers[peer],
                    global_peer,
                    group,
                )
            )
        if peer in send_buffers:
            ops.append(
                dist.P2POp(
                    dist.isend,
                    send_buffers[peer],
                    global_peer,
                    group,
                )
            )
    return _post_p2p(ops)


def _control_device() -> torch.device:
    device = torch.accelerator.current_device()
    if isinstance(device, int):
        return torch.device(torch.accelerator.current_accelerator().type, device)
    return torch.device(device)


def _all_gather_rows(local, gathered, group):
    dist.all_gather(list(gathered.unbind(0)), local, group=group)
    return gathered


@dataclass
class _ControlMetadataBuffers:
    host_input: torch.Tensor
    device_input: torch.Tensor
    device_output: torch.Tensor
    host_output: torch.Tensor


class _ControlMetadataChannel:
    """Reuse one stream and bounded buffers for serial host-metadata exchanges.

    Inputs contain only Python integers, so this stream must not wait on the
    compute stream. Each exchange waits for its own D2H event before returning
    CPU values or reusing storage. No process groups or metadata results are cached.
    """

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.module = torch.get_device_module(device.type)
        self.stream = self.module.Stream(device=device)
        self.done = self.module.Event()
        self.buffers: dict[tuple[int, int], _ControlMetadataBuffers] = {}

    def exchange(self, words, group, rows):
        key = (len(words), rows)
        with self.module.stream(self.stream):
            if key not in self.buffers:
                self.buffers[key] = _ControlMetadataBuffers(
                    host_input=torch.empty(len(words), dtype=torch.int64, device="cpu", pin_memory=True),
                    device_input=torch.empty(len(words), dtype=torch.int64, device=self.device),
                    device_output=torch.empty((rows, len(words)), dtype=torch.int64, device=self.device),
                    host_output=torch.empty(
                        (rows, len(words)),
                        dtype=torch.int64,
                        device="cpu",
                        pin_memory=True,
                    ),
                )
            buffers = self.buffers[key]
            buffers.host_input.copy_(torch.tensor(words, dtype=torch.int64, device="cpu"))
            buffers.device_input.copy_(buffers.host_input, non_blocking=True)
            result = _all_gather_rows(buffers.device_input, buffers.device_output, group)
            buffers.host_output.copy_(result, non_blocking=True)
            self.done.record(self.stream)
        self.done.synchronize()
        return [tuple(row) for row in buffers.host_output.tolist()]


@cache
def _control_metadata_channel(device: torch.device) -> _ControlMetadataChannel:
    return _ControlMetadataChannel(device)


def gather_control_metadata(words: Sequence[int], group: dist.ProcessGroup) -> list[tuple[int, ...]]:
    """All-gather host integers on an independent stream and return CPU tuples.

    All group members must call in the same order. Device execution may wait
    for earlier operations on that process group, but never for unrelated
    compute-stream work merely to upload or inspect the control payload.
    """
    device = _control_device()
    rows = dist.get_world_size(group)
    if device.type != "cpu":
        return _control_metadata_channel(device).exchange(words, group, rows)
    local = torch.tensor(words, dtype=torch.int64, device="cpu")
    gathered = torch.empty((rows, len(words)), dtype=torch.int64, device="cpu")
    return [tuple(row) for row in _all_gather_rows(local, gathered, group).tolist()]


# --------------------------------------------------------------------------
# Async replica-group broadcast.
#
# Packs local shards into an aligned buffer, broadcasts it asynchronously on
# the replica PG, and unpacks after wait. The default keeps one old batch in
# flight; callers with an external ordered coordinator may disable backpressure
# while compute is active and settle all queued buffers at the end.
# --------------------------------------------------------------------------


_BatchSlice = Tuple[torch.Tensor, int, int, int, int]
# (slices, padded total elements, source rank in the replica group, dtype)
_BatchDescriptor = Tuple[List[_BatchSlice], int, int, torch.dtype]


def _compute_broadcast_batches(
    tensors: List[torch.Tensor],
    alignment_elements: int,
    max_broadcast_elements: int,
) -> List[Tuple[List[_BatchSlice], int]]:
    """Split tensors into aligned batches, including tensors over the cap.

    Slice fields are ``(tensor, tensor_offset, batch_offset, actual, padded)``.
    Padding is local to each slice so every returned batch is independently
    packable and never exceeds ``max_broadcast_elements``.
    """
    batches = []
    current_batch: List[_BatchSlice] = []
    current_total_size = 0
    for tensor in tensors:
        tensor_offset = 0
        remaining = int(tensor.numel())
        while remaining:
            available = max_broadcast_elements - current_total_size
            if available <= 0:
                batches.append((current_batch, current_total_size))
                current_batch = []
                current_total_size = 0
                available = max_broadcast_elements
            actual_numel = min(remaining, available)
            padded_numel = ((actual_numel + alignment_elements - 1) // alignment_elements) * alignment_elements
            if padded_numel > available:
                if current_batch:
                    batches.append((current_batch, current_total_size))
                    current_batch = []
                    current_total_size = 0
                    continue
                actual_numel = min(remaining, max_broadcast_elements)
                padded_numel = max_broadcast_elements
            current_batch.append(
                (
                    tensor,
                    tensor_offset,
                    current_total_size,
                    actual_numel,
                    padded_numel,
                )
            )
            current_total_size += padded_numel
            tensor_offset += actual_numel
            remaining -= actual_numel
            if current_total_size == max_broadcast_elements:
                batches.append((current_batch, current_total_size))
                current_batch = []
                current_total_size = 0
    if current_batch:
        batches.append((current_batch, current_total_size))
    return batches


class AsyncReplicateBroadcaster:
    """Incremental async broadcast over one replica group; flush after each HSDP slot.

    Sources are ranks within ``group``. ``max_batch_bytes`` caps one broadcast
    buffer; every replica must use the same value so they issue identical
    collectives.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        *,
        max_batch_bytes: int,
        max_inflight_batches: Optional[int] = 1,
    ) -> None:
        self._group = group
        self._local_rank = dist.get_rank(group=group)
        self._max_batch_bytes = int(max_batch_bytes)
        self._inflight: List[Tuple[torch.Tensor, List[_BatchSlice], dist.Work]] = []
        self._pending: List[_BatchDescriptor] = []
        self._inflight_nbytes = 0
        self._max_inflight_batches = max_inflight_batches

    def flush_params(self, params: Sequence[torch.Tensor], *, src: int) -> None:
        for descriptor in self._describe_params(params, src):
            self._enqueue_batch(*descriptor)
            if self._max_inflight_batches is not None:
                while len(self._inflight) > self._max_inflight_batches:
                    self._wait_and_release_oldest()

    def queue_params(self, params: Sequence[torch.Tensor], *, src: int) -> None:
        """Queue batch descriptors without allocating device buffers."""
        self._pending.extend(self._describe_params(params, src))

    def _describe_params(self, params: Sequence[torch.Tensor], src: int) -> List[_BatchDescriptor]:
        if not params:
            return []
        max_batch_bytes = self._max_batch_bytes
        grouped: Dict[torch.dtype, List[torch.Tensor]] = defaultdict(list)
        for param in params:
            local = local_of(param.data if hasattr(param, "data") else param)
            grouped[local.dtype].append(local)
        descriptors: List[_BatchDescriptor] = []
        for dtype, tensors in grouped.items():
            element_size = tensors[0].element_size()
            alignment_elements = max(1, BROADCAST_ALIGNMENT_BYTES // element_size)
            max_elements = max(
                alignment_elements,
                (max_batch_bytes // element_size // alignment_elements) * alignment_elements,
            )
            for offsets, total_size in _compute_broadcast_batches(tensors, alignment_elements, max_elements):
                descriptors.append((offsets, total_size, src, dtype))
        return descriptors

    def pump_queued(self, *, max_inflight_bytes: int) -> None:
        """Admit queued batches without exceeding the resident byte budget."""
        self.reap_completed()
        while self._pending:
            _, total_size, _, dtype = self._pending[0]
            next_nbytes = total_size * dtype.itemsize
            if next_nbytes > max_inflight_bytes:
                raise ValueError(
                    f"queued HSDP broadcast batch exceeds inflight budget: {next_nbytes} > {max_inflight_bytes}"
                )
            if self._inflight_nbytes + next_nbytes > max_inflight_bytes:
                return
            self._enqueue_batch(*self._pending.pop(0))

    def _enqueue_batch(
        self,
        batch_tensor_offsets: List[_BatchSlice],
        batch_total_size: int,
        src: int,
        dtype: torch.dtype,
    ) -> None:
        device = batch_tensor_offsets[0][0].device
        batch_buffer = torch.empty(batch_total_size, dtype=dtype, device=device)
        if self._local_rank == src:
            for (
                tensor,
                tensor_offset,
                batch_offset,
                actual_numel,
                padded_numel,
            ) in batch_tensor_offsets:
                batch_buffer[batch_offset : batch_offset + actual_numel].copy_(
                    tensor.reshape(-1).narrow(0, tensor_offset, actual_numel)
                )
                if padded_numel > actual_numel:
                    batch_buffer[batch_offset + actual_numel : batch_offset + padded_numel].zero_()
        global_src = dist.get_global_rank(self._group, src)
        handle = dist.broadcast(batch_buffer, src=global_src, group=self._group, async_op=True)
        self._inflight.append((batch_buffer, batch_tensor_offsets, handle))
        self._inflight_nbytes += batch_buffer.numel() * batch_buffer.element_size()

    def _wait_and_release_oldest(self) -> None:
        batch_buffer, batch_tensor_offsets, handle = self._inflight.pop(0)
        handle.wait()
        for (
            tensor,
            tensor_offset,
            batch_offset,
            actual_numel,
            _,
        ) in batch_tensor_offsets:
            tensor.reshape(-1).narrow(0, tensor_offset, actual_numel).copy_(
                batch_buffer[batch_offset : batch_offset + actual_numel]
            )
        self._inflight_nbytes -= batch_buffer.numel() * batch_buffer.element_size()
        batch_buffer.untyped_storage().resize_(0)

    def reap_completed(self) -> int:
        """Release completed batches without waiting for future sources."""
        reaped = 0
        while self._inflight:
            if not self._inflight[0][2].is_completed():
                break
            self._wait_and_release_oldest()
            reaped += 1
        return reaped

    def wait_all(self) -> None:
        while self._inflight:
            self._wait_and_release_oldest()

    def wait_all_queued(self, *, max_inflight_bytes: int) -> None:
        """Drain queued descriptors with bounded device-buffer residency."""
        while self._pending or self._inflight:
            self.pump_queued(max_inflight_bytes=max_inflight_bytes)
            if self._inflight:
                self._wait_and_release_oldest()


class CommManager:
    """Owner exchange and HSDP replica broadcast shared by one Muon optimizer.

    ``mode`` selects the exchange transport (``p2p`` or ``alltoall``) for every
    wave. Training broadcasts are queued in the caller's rank-stable order and
    launched without blocking compute; :meth:`wait_all` settles them. Every
    replica splits broadcast batches by the same byte caps, so all of them
    issue identical collectives. Broadcasts need ``replica_group``; without
    it only exchange is available.
    """

    def __init__(
        self,
        mode: str,
        *,
        replica_group: dist.ProcessGroup | None = None,
        broadcast_batch_bytes: int = 512 << 20,
        state_batch_bytes: int = 512 << 20,
    ) -> None:
        self.mode = normalize_muon_comm(mode)
        self.broadcast_batch_bytes = broadcast_batch_bytes
        self._replica_group = replica_group
        self._state_batch_bytes = state_batch_bytes
        # Blocking backpressure while a wave is running could stall the source
        # of an earlier foreign broadcast, so training batches only queue here.
        self._broadcaster = (
            AsyncReplicateBroadcaster(replica_group, max_batch_bytes=broadcast_batch_bytes, max_inflight_batches=None)
            if replica_group is not None
            else None
        )

    def exchange(
        self,
        receive: Dict[int, torch.Tensor],
        send: Dict[int, torch.Tensor],
        group: dist.ProcessGroup,
        *,
        global_ranks: Optional[Dict[int, int]] = None,
        reference: Optional[torch.Tensor] = None,
    ) -> Pending[None]:
        """Post one packed buffer per peer; ``wait`` fills ``receive``.

        Under AllToAll every member of ``group`` must call this in the same
        order, including ranks with nothing to send or receive.
        """
        return Pending(post_peer_exchange(receive, send, group, global_ranks, reference, self.mode))

    def broadcast(self, coord: int, tensors: Sequence[torch.Tensor]) -> None:
        """Queue replica ``coord``'s rank-local ``tensors`` to the other replicas and launch what fits."""
        self._broadcaster.queue_params(tensors, src=coord)
        self.pump()

    def pump(self) -> None:
        """Release finished broadcasts and launch queued ones within the in-flight budget."""
        if self._broadcaster is not None:
            self._broadcaster.pump_queued(max_inflight_bytes=_BROADCAST_LAUNCH_BYTES)

    def wait_all(self) -> None:
        """Launch and wait for every queued training broadcast."""
        if self._broadcaster is not None:
            self._broadcaster.wait_all_queued(max_inflight_bytes=_BROADCAST_LAUNCH_BYTES)

    def broadcast_now(self, tensors_by_coord: Mapping[int, Sequence[torch.Tensor]]) -> None:
        """Broadcast each source coordinate's tensors in mapping order and wait; one batch stays in flight."""
        broadcaster = AsyncReplicateBroadcaster(self._replica_group, max_batch_bytes=self._state_batch_bytes)
        for coord, tensors in tensors_by_coord.items():
            broadcaster.flush_params(tensors, src=coord)
        broadcaster.wait_all()
