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

"""VP-local optimizer composition until a shared MultiOptimizer is available."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict, set_state_dict

if TYPE_CHECKING:
    from fsdp_turbo.optimizer.cpu_sparse_optimizer import VocabSparseAdam


class VocabOptimizer(torch.optim.Optimizer):
    """Expose both optimizers' groups to schedulers and their parameter FQNs to DCP."""

    def __init__(self, dense: torch.optim.Optimizer, sparse: VocabSparseAdam) -> None:
        self.dense, self.sparse = dense, sparse
        super().__init__(dense.param_groups + sparse.param_groups, {})

    @property
    def dense_optimizer(self) -> torch.optim.Optimizer:
        """Return the optimizer consuming ordinary dense gradients."""
        return self.dense

    def step(self, closure: Callable | None = None) -> torch.Tensor | None:
        """Run the dense update followed by the active vocabulary rows."""
        loss = self.dense.step(closure) if closure is not None else self.dense.step()
        self.sparse.step()
        return loss

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear dense gradients and the vocabulary row ledger."""
        self.dense.zero_grad(set_to_none=set_to_none)
        self.sparse.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict:
        """Return both members' state for ordinary checkpoints."""
        return {"dense": self.dense.state_dict(), "vocab": self.sparse.state_dict()}

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore both members and refresh the scheduler's group references."""
        self.dense.load_state_dict(state_dict["dense"])
        self.sparse.load_state_dict(state_dict["vocab"])
        self.param_groups = self.dense.param_groups + self.sparse.param_groups

    def dcp_state_dict(self, model: torch.nn.Module) -> dict:
        """Export standard DCP model and optimizer state keyed by parameter name."""
        self.sparse.prepare_checkpoint()
        model_state, optim_state = get_state_dict(model, (self.dense, self.sparse))
        return {"model": model_state, "optim": optim_state}

    def load_dcp_state_dict(self, state_dict: dict, model: torch.nn.Module, *, strict: bool) -> None:
        """Restore sharded moments through the regular PyTorch state-dict API."""
        self.sparse.prepare_checkpoint()
        set_state_dict(
            model,
            (self.dense, self.sparse),
            model_state_dict=state_dict["model"],
            optim_state_dict=state_dict["optim"],
            options=StateDictOptions(strict=strict),
        )
        self.param_groups = self.dense.param_groups + self.sparse.param_groups
