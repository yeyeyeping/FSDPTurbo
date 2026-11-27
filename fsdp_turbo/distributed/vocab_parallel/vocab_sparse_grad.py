# Copyright 2026 Huawei Technologies Co., Ltd.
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

"""Owner-local sparse gradients for host-resident vocabulary parameters."""

import torch
from torch import distributed as dist


class VocabRowGrad:
    """Accumulate row updates across microbatches until clipping or the optimizer consumes them.

    With a replica group, every replica must call ``pending`` in the same order:
    materializing the gradient sums newly accumulated rows across replicas.
    """

    def __init__(
        self,
        shape: torch.Size,
        group: dist.ProcessGroup | None,
        device_merge: bool,
        async_offload: bool,
        replica_group: dist.ProcessGroup | None = None,
        device_sort: bool = False,
    ) -> None:
        self.shape = shape
        self.group = group
        self.replica_group = replica_group
        self.device_sort = device_sort
        self._device_parts = []
        self.device_merge = device_merge
        self.async_offload = async_offload
        self._stream = None
        self._event = None
        self._parts = []
        self._pending = None

    def add(self, ids: torch.Tensor, values: torch.Tensor) -> None:
        """Append the gradient rows routed to this vocabulary owner."""
        index_dtype = torch.int32 if self.shape[0] <= 2**31 else torch.int64
        ids = ids.detach().reshape(-1).to(index_dtype)
        values = values.detach().reshape(-1, self.shape[1]).float()
        if self.device_merge:
            self._device_parts.append((ids, values))
            return
        if self.device_sort and ids.numel() > 1:
            order = ids.argsort()
            ids, values = ids[order], values.index_select(0, order)
        self._offload(ids, values)

    def _offload(self, ids, values):
        if not self.async_offload or ids.device.type == "cpu":
            self._parts.append((ids.cpu(), values.cpu()))
            return
        if self._stream is None:
            self._stream = torch.accelerator.Stream()
        stream = self._stream
        stream.wait_stream(torch.accelerator.current_stream())
        with torch.accelerator.stream(stream):
            host_ids = torch.empty_like(ids, device="cpu", pin_memory=True)
            host_values = torch.empty_like(values, device="cpu", pin_memory=True)
            host_ids.copy_(ids, non_blocking=True)
            host_values.copy_(values, non_blocking=True)
            ids.record_stream(stream)
            values.record_stream(stream)
            self._event = stream.record_event()
        self._parts.append((host_ids, host_values))

    def pending(self) -> torch.Tensor | None:
        """Return one coalesced CPU gradient, including any previously materialized rows."""
        if self._device_parts:
            ids, values = zip(*self._device_parts)
            rows = torch.cat(ids)
            values = torch.cat(values)
            order = rows.argsort()
            rows, values = rows[order], values.index_select(0, order)
            keep = torch.ones_like(rows, dtype=torch.bool)
            keep[1:] = rows[1:] != rows[:-1]
            if bool(keep.all()):
                self._offload(rows, values)
            else:
                inverse = keep.long().cumsum(0) - 1
                merged = values.new_zeros((int(inverse[-1]) + 1, self.shape[1]))
                merged.index_add_(0, inverse, values)
                self._offload(rows[keep], merged)
            self._device_parts.clear()
        previous = self._pending
        delta = None
        if self._parts:
            if self._event is not None:
                self._event.synchronize()
                self._event = None
            ids, values = zip(*self._parts)
            rows = torch.cat(ids)
            sorted_unique = rows.numel() <= 1 or bool((rows[1:] > rows[:-1]).all())
            gradient = torch.sparse_coo_tensor(
                rows.long()[None],
                torch.cat(values),
                self.shape,
                is_coalesced=sorted_unique,
            )
            delta = gradient.coalesce()
            self._parts.clear()
        if self.replica_group is not None:
            delta = self._sum_replicas(delta)
        if delta is not None:
            self._pending = delta if previous is None else (previous + delta).coalesce()
        return self._pending

    def _sum_replicas(self, delta):
        group = self.replica_group
        counts = torch.zeros(dist.get_world_size(group), dtype=torch.long)
        counts[dist.get_rank(group)] = 0 if delta is None else delta._nnz() + 1
        dist.all_reduce(counts, group=group)
        if not counts.any():
            return None
        counts = (counts - 1).clamp_min_(0)
        capacity = int(counts.max())
        if not capacity:
            return torch.sparse_coo_tensor(
                torch.empty((1, 0), dtype=torch.long), torch.empty((0, self.shape[1])), self.shape
            ).coalesce()
        ids = torch.zeros(capacity, dtype=torch.long)
        values = torch.zeros((capacity, self.shape[1]), dtype=torch.float32)
        if delta is not None:
            ids[: delta._nnz()].copy_(delta.indices()[0])
            values[: delta._nnz()].copy_(delta.values())
        all_ids = [torch.empty_like(ids) for _ in counts]
        all_values = [torch.empty_like(values) for _ in counts]
        dist.all_gather(all_ids, ids, group=group)
        dist.all_gather(all_values, values, group=group)
        sizes = counts.tolist()
        ids = torch.cat([part[:n] for part, n in zip(all_ids, sizes)])
        values = torch.cat([part[:n] for part, n in zip(all_values, sizes)])
        return torch.sparse_coo_tensor(ids[None], values, self.shape).coalesce()

    def clear(self) -> None:
        """Discard all gradients at the zero_grad boundary."""
        self._parts.clear()
        self._device_parts.clear()
        self._pending = None


class _HostLookup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, anchor, weight, ids, ledger):
        ctx.ledger = ledger
        ctx.save_for_backward(ids)
        cpu_ids = ids.cpu()
        if ids.device.type == "cpu":
            return weight.index_select(0, cpu_ids)
        staging = torch.empty((ids.numel(), weight.shape[1]), dtype=weight.dtype, pin_memory=True)
        torch.index_select(weight, 0, cpu_ids, out=staging)
        return staging.to(ids.device, non_blocking=True)

    @staticmethod
    def backward(ctx, gradient):
        (ids,) = ctx.saved_tensors
        ctx.ledger.add(ids, gradient)
        return None, None, None, None


def host_row_lookup(weight: torch.Tensor, ids: torch.Tensor, ledger: VocabRowGrad) -> torch.Tensor:
    """Gather CPU rows without connecting the complete DTensor weight to autograd."""
    anchor = torch.empty((), device=ids.device, requires_grad=True)
    return _HostLookup.apply(anchor, weight.detach(), ids, ledger)
