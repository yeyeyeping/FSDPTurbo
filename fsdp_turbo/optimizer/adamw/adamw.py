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

"""``torch.optim.AdamW`` with optional pinned-CPU state swapping.

Resident execution is the parent class unchanged. Swapping keeps each moment's
canonical copy on pinned CPU memory and runs the same functional update in
byte-bounded batches, with at most two batches device-resident at a time. A
batch's moments share one pinned buffer, so each batch moves in a single H2D
and a single D2H copy.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from functools import partial

import torch
from torch.distributed.tensor import DTensor
from torch.optim.adamw import adamw as functional_adamw
from torch.optim.optimizer import _get_scalar_dtype

from ..common.state_residency import StateResidency, detached_state_dict, local_of
from .swap_batch import SwapBatch

MOMENT_KEYS = ("exp_avg", "exp_avg_sq")


def _split_tensor_kinds(params) -> list[dict]:
    """Keep DTensors and plain tensors in separate groups for foreach/fused kernels."""
    params = list(params)
    groups = params if params and isinstance(params[0], dict) else [{"params": params}]
    split = []
    for group in groups:
        members = group["params"]
        members = [members] if isinstance(members, torch.Tensor) else list(members)
        for is_dtensor in (True, False):
            selected = [param for param in members if isinstance(param, DTensor) == is_dtensor]
            if selected:
                split.append({**group, "params": selected})
    return split or [{"params": []}]


class AdamW(torch.optim.AdamW):
    """AdamW whose resident step is torch's; ``swap=True`` moves moments to pinned CPU."""

    def __init__(
        self,
        params: Iterable[torch.Tensor | dict],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        *,
        swap: bool = False,
        swap_batch_bytes: int = 64 << 20,
        mem_fraction_static: float = 0.8,
        **kwargs,
    ) -> None:
        super().__init__(_split_tensor_kinds(params), lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, **kwargs)
        if not isinstance(swap, bool):
            raise TypeError("swap must be a bool")
        if isinstance(swap_batch_bytes, bool) or not isinstance(swap_batch_bytes, int) or swap_batch_bytes <= 0:
            raise ValueError("swap_batch_bytes must be a positive integer")
        if not 0 < mem_fraction_static <= 1:
            raise ValueError(f"mem_fraction_static must be in (0, 1], got {mem_fraction_static}")
        if swap and any(group["amsgrad"] or group["differentiable"] for group in self.param_groups):
            raise ValueError("swapped AdamW supports neither amsgrad nor differentiable")
        self.swap = swap
        self.swap_batch_bytes = swap_batch_bytes
        self.mem_fraction_static = float(mem_fraction_static)
        self._swap_manager = StateResidency(self.state) if swap else None
        self._flat_signature: tuple | None = None
        self._flat_batches: list[SwapBatch] = []

    def step(self, closure: Callable[[], torch.Tensor | float] | None = None) -> torch.Tensor | float | None:
        if self._swap_manager is None:
            return super().step(closure)
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.step_with_swap()
        return loss

    @torch.no_grad()
    def step_with_swap(self) -> None:
        """Update flat batches; the next batch loads while the current one computes.

        The previous batch is released only after the current update is
        enqueued, so the host never waits on a D2H before submitting compute.
        """
        if self._swap_manager.is_materialized:
            # The flat update reads the CPU canonical copy, not resident entries.
            raise RuntimeError("swapped AdamW cannot step while its state is materialized for checkpoint I/O")
        batches = self._swap_batches()
        if not batches:
            return
        manager = self._swap_manager
        batches[0].prefetch(manager)
        try:
            for index, batch in enumerate(batches):
                self._update(batch)
                if index:
                    batches[index - 1].release()
                if index + 1 < len(batches):
                    batches[index + 1].prefetch(manager)
        finally:
            for batch in batches:
                batch.release()

    def _init_step_state(self, group: dict, param: torch.Tensor) -> None:
        state = self.state[param]
        if "step" not in state:
            on_device = group["fused"] or group["capturable"]
            state["step"] = (
                torch.zeros((), dtype=_get_scalar_dtype(is_fused=group["fused"]), device=local_of(param).device)
                if on_device
                else torch.tensor(0.0, dtype=_get_scalar_dtype())
            )

    def _swap_batches(self) -> list[SwapBatch]:
        """Active parameters' flat batches, rebuilt only when the active entries change."""
        active = []
        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is None:
                    continue
                if param.grad.is_sparse:
                    raise RuntimeError("AdamW does not support sparse gradients")
                self._init_step_state(group, param)
                entries = tuple(self._swap_manager.ensure_state(param, key) for key in MOMENT_KEYS)
                if entries[0].local_tensor.numel() == 0:
                    # Empty FSDP shards keep matching state keys but skip kernels.
                    self.state[param]["step"] += 1
                    continue
                active.append((group, param, entries))
        # Entry ids change when load_state_dict replaces the swap manager.
        signature = tuple((id(group), id(param), *map(id, entries)) for group, param, entries in active)
        if signature != self._flat_signature:
            self._flat_batches = self._build_flat_batches(active)
            self._flat_signature = signature
        return self._flat_batches

    def _build_flat_batches(self, active: list) -> list[SwapBatch]:
        """Cut by group, device, dtype and the byte budget; one pinned buffer per batch."""
        chunks: list[list] = []
        budgets: dict[torch.device, int] = {}
        key, chunk_bytes = None, 0
        for group, param, entries in active:
            local = entries[0].local_tensor
            if local.device not in budgets:
                budgets[local.device] = self._batch_budget(local.device)
            size = sum(entry.nbytes for entry in entries)
            chunk_key = (id(group), local.device, local.dtype)
            if not chunks or chunk_key != key or chunk_bytes + size > budgets[local.device]:
                chunks.append([])
                key, chunk_bytes = chunk_key, 0
            chunks[-1].append((group, param, entries))
            chunk_bytes += size
        return [
            SwapBatch.build(
                self._swap_manager,
                chunk[0][0],
                [param for _, param, _ in chunk],
                [entries for _, _, entries in chunk],
            )
            for chunk in chunks
        ]

    def _batch_budget(self, device: torch.device) -> int:
        module = torch.get_device_module(device.type)
        free = max(0, module.get_device_properties(device).total_memory - module.memory_allocated(device))
        # Two batches of moments are resident at once.
        return max(1, min(self.swap_batch_bytes, int(free * self.mem_fraction_static / 2)))

    def _update(self, batch: SwapBatch) -> None:
        manager = self._swap_manager
        batch.wait_ready(manager)
        group, params = batch.group, batch.params
        beta1, beta2 = group["betas"]
        functional_adamw(
            [local_of(param) for param in params],
            [local_of(param.grad) for param in params],
            batch.exp_avgs,
            batch.exp_avg_sqs,
            [],
            [self.state[param]["step"] for param in params],
            foreach=group["foreach"],
            capturable=group["capturable"],
            differentiable=False,
            fused=group["fused"],
            amsgrad=False,
            beta1=beta1,
            beta2=beta2,
            lr=group["lr"],
            weight_decay=group["weight_decay"],
            eps=group["eps"],
            maximize=group["maximize"],
        )
        batch.offload(manager)

    @torch.no_grad()
    def prepare_checkpoint_state(self) -> None:
        """Declare every parameter's state so checkpoint I/O never runs a dummy step."""
        for group in self.param_groups:
            for param in group["params"]:
                self._init_step_state(group, param)
                for key in MOMENT_KEYS:
                    if self._swap_manager is not None:
                        self._swap_manager.ensure_state(param, key, init=partial(torch.zeros_like, param))
                    elif key not in self.state[param]:
                        self.state[param][key] = torch.zeros_like(param, memory_format=torch.preserve_format)

    @contextmanager
    def materialized_optimizer_state(self) -> Iterator[None]:
        """Make state device-resident for checkpoint I/O; nested contexts evict once."""
        self.prepare_checkpoint_state()
        if self._swap_manager is None:
            yield
            return
        self._swap_manager.materialize_all()
        try:
            yield
        finally:
            self._swap_manager.evict_all()

    def state_dict(self) -> dict[str, object]:
        if self._swap_manager is None or self._swap_manager.is_materialized:
            return super().state_dict()
        with self.materialized_optimizer_state():
            # Leaving the context releases the device storage behind live shells.
            return detached_state_dict(super().state_dict())

    def load_state_dict(self, state_dict: dict[str, object]) -> None:
        old_manager = self._swap_manager
        super().load_state_dict(state_dict)
        if old_manager is None:
            return
        self._swap_manager = StateResidency(self.state)
        self._flat_signature, self._flat_batches = None, []
        if old_manager.is_materialized:
            self.prepare_checkpoint_state()
            self._swap_manager.resume_materialization(old_manager)
