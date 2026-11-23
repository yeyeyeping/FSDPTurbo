"""Owner-local sparse gradients for host-resident vocabulary parameters."""

import torch
from torch import distributed as dist


class VocabRowGrad:
    """Accumulate row updates across microbatches until clipping or the optimizer consumes them."""

    def __init__(
        self, shape: torch.Size, group: dist.ProcessGroup, replica_group: dist.ProcessGroup | None = None
    ) -> None:
        self.shape = shape
        self.group = group
        self.replica_group = replica_group
        self._parts = []
        self._pending = None

    def add(self, ids: torch.Tensor, values: torch.Tensor) -> None:
        """Append the gradient rows routed to this vocabulary owner."""
        self._parts.append(
            (ids.detach().reshape(-1).cpu().long(), values.detach().reshape(-1, self.shape[1]).float().cpu())
        )

    def pending(self) -> torch.Tensor | None:
        """Return one coalesced CPU gradient, including any previously materialized rows."""
        previous = self._pending
        delta = None
        if self._parts:
            ids, values = zip(*self._parts)
            gradient = torch.sparse_coo_tensor(torch.cat(ids)[None], torch.cat(values), self.shape)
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
        return staging.to(ids.device)

    @staticmethod
    def backward(ctx, gradient):
        (ids,) = ctx.saved_tensors
        ctx.ledger.add(ids, gradient)
        return None, None, None, None


def host_row_lookup(weight: torch.Tensor, ids: torch.Tensor, ledger: VocabRowGrad) -> torch.Tensor:
    """Gather CPU rows without connecting the complete DTensor weight to autograd."""
    anchor = torch.empty((), device=ids.device, requires_grad=True)
    return _HostLookup.apply(anchor, weight.detach(), ids, ledger)
