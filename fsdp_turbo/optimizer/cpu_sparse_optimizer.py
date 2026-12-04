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

"""SparseAdam updates on the owner-local rows of vocabulary DTensors."""

from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING

import torch
from torch.optim import _functional as optim_functional
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict, set_state_dict
from torch.distributed.tensor import DTensor

if TYPE_CHECKING:
    from fsdp_turbo.distributed.vocab_parallel.vocab_sparse_grad import VocabRowGrad


class VocabSparseAdam(torch.optim.Optimizer):
    """Update coalesced vocabulary rows with moments matching the weight's dtype and mesh."""

    def __init__(
        self,
        params: Iterable[DTensor | dict[str, object]],
        *,
        row_grads: Mapping[torch.nn.Parameter, "VocabRowGrad"],
        lr: float,
        betas: tuple[float, float],
        eps: float,
    ) -> None:
        """Build parameter groups with separate module-owned row accumulators."""
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps))
        self._row_grads = row_grads

        # DCP probes an empty optimizer by allocating dense gradients and taking a dummy step.
        # Expose the scalar step immediately and allocate the two moment shards on demand.
        for group in self.param_groups:
            for param in group["params"]:
                self.state[param]["step"] = 0

    def _moments(self, param):
        state = self.state[param]
        if "exp_avg" not in state:
            state.update(exp_avg=torch.zeros_like(param), exp_avg_sq=torch.zeros_like(param))
        return state

    @torch.no_grad()
    def step(self, closure: Callable | None = None) -> torch.Tensor | None:
        """Apply one bias-corrected Adam update to each active owner-local row."""
        with torch.enable_grad():
            loss = closure() if closure is not None else None
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for param in group["params"]:
                grad = self._row_grads[param].pending()
                if grad is None:
                    continue
                state = self._moments(param)
                state["step"] += 1
                optim_functional.sparse_adam(
                    [param.to_local()],
                    [grad],
                    [state["exp_avg"].to_local()],
                    [state["exp_avg_sq"].to_local()],
                    [state["step"]],
                    lr=group["lr"],
                    beta1=beta1,
                    beta2=beta2,
                    eps=group["eps"],
                    maximize=False,
                )
        return loss

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear pending rows across all microbatches."""
        super().zero_grad(set_to_none=set_to_none)
        for group in self.param_groups:
            for param in group["params"]:
                self._row_grads[param].clear()

    def prepare_checkpoint(self) -> None:
        """Materialize sharded moments so DCP can restore a fresh optimizer."""
        for group in self.param_groups:
            for param in group["params"]:
                self._moments(param)

    def dcp_state_dict(self, model: torch.nn.Module) -> dict:
        """Export model and optimizer shards for vocabulary-only training."""
        self.prepare_checkpoint()
        model_state, optim_state = get_state_dict(model, self)
        return {"model": model_state, "optim": optim_state}

    def load_dcp_state_dict(self, state_dict: dict, model: torch.nn.Module, *, strict: bool) -> None:
        """Restore distributed state into a vocabulary-only optimizer."""
        self.prepare_checkpoint()
        set_state_dict(
            model,
            self,
            model_state_dict=state_dict["model"],
            optim_state_dict=state_dict["optim"],
            options=StateDictOptions(strict=strict),
        )

    def state_dict(self) -> dict:
        """Provide moment shards even when DCP requests a fresh restore template."""
        self.prepare_checkpoint()
        return super().state_dict()

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore moments and defaults omitted by distributed optimizer checkpoints."""
        super().load_state_dict(state_dict)
        for current in self.param_groups:
            for name, default in self.defaults.items():
                current.setdefault(name, default)
