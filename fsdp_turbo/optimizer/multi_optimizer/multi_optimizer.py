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

"""Compose disjoint optimizer domains and algorithms with one public interface."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, MutableMapping, Sequence
from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.distributed.checkpoint.state_dict import (
    DictValueType,
    StateDictOptions,
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.checkpoint.stateful import Stateful
from torch.optim.optimizer import Optimizer

from .construction import _build_children

if TYPE_CHECKING:
    from .construction import OptimizerSpec

_MISSING = object()


class _ParameterStateView(MutableMapping):
    """Route state operations to the parameter's owning optimizer."""

    def __init__(self, owners: dict[int, Optimizer]):
        self._owners = owners

    def _state_for(self, parameter):
        try:
            return self._owners[id(parameter)].state
        except KeyError:
            raise KeyError(parameter) from None

    def __getitem__(self, parameter):
        return self._state_for(parameter)[parameter]

    def __setitem__(self, parameter, value):
        self._state_for(parameter)[parameter] = value

    def __delitem__(self, parameter):
        del self._state_for(parameter)[parameter]

    def __contains__(self, parameter):
        owner = self._owners.get(id(parameter))
        return owner is not None and parameter in owner.state

    def get(self, key, default=None):
        owner = self._owners.get(id(key))
        return default if owner is None else owner.state.get(key, default)

    def pop(self, key, default=_MISSING):
        owner = self._owners.get(id(key))
        state = {} if owner is None else owner.state
        if default is _MISSING:
            return state.pop(key)
        return state.pop(key, default)

    def __iter__(self) -> Iterator[nn.Parameter]:
        for owner in dict.fromkeys(self._owners.values()):
            yield from owner.state

    def __len__(self) -> int:
        return sum(1 for _ in self)


class MultiOptimizer(Optimizer, Stateful):
    """Compose fixed, disjoint children with standard step/checkpoint hooks.

    Group dictionaries and parameter state remain owned by the children. Their
    membership is fixed at construction; schedulers may mutate the live groups.
    Checkpoints use flattened parameter names rather than native integer IDs.
    """

    def __init__(
        self,
        root_model: nn.Module,
        optimizers: dict[str, Optimizer],
        key_names: list[str],
        *,
        routing_manifest: str | None = None,
    ) -> None:
        """Initialize child state and optional checkpoint routing identity.

        ``routing_manifest`` is opaque app metadata, never optimizer state.
        """
        self.model = root_model
        self.routing_manifest = routing_manifest
        self.optimizers_dict = optimizers
        self._is_multi_optimizer: bool = True
        self.key_names = list(key_names)
        if len(self.key_names) != len(optimizers) or set(self.key_names) != set(optimizers):
            raise ValueError("key_names must name every optimizer child exactly once")
        self._validate_parameter_ownership()
        params = list(dict.fromkeys(param for group in self._child_param_groups() for param in group["params"]))
        # Base initialization installs hooks and the standard step profiler. Its
        # temporary group list is discarded; actual groups stay with the children.
        self._initializing = True
        super().__init__(params, {"differentiable": False})
        self.state = _ParameterStateView(self._parameter_owners)
        self._initializing = False
        del self._initial_param_groups

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        specs: Mapping[str, OptimizerSpec],
        routes: Sequence[Mapping] = (),
        *,
        weight_decay: float,
        ep_enabled: bool = False,
        exclude_param_ids: Sequence[int] = (),
    ) -> Optimizer:
        """Build disjoint children from resolved specs and normalized routes.

        Exclude frozen/external parameters, resolve ownership, prepare decay
        groups and split EP domains before constructing children. EP detection
        from framework configuration belongs to the caller; this module only
        inspects parameter meshes. Each constructor retains its own selection
        and preparation hooks. A single child without routes is returned directly;
        otherwise return a composite with a checkpoint routing manifest.

        Raises:
            RuntimeError: No eligible trainable parameters exist.
            ValueError: Routes conflict, match nothing, or leave parameters unowned.
            TypeError: A constructor violates the leaf optimizer contract.
        """
        children, manifest = _build_children(
            model,
            specs,
            routes,
            weight_decay=weight_decay,
            ep_enabled=ep_enabled,
            exclude_param_ids=exclude_param_ids,
        )
        if len(children) == 1 and not routes:
            return next(iter(children.values()))
        return cls(model, children, key_names=list(children), routing_manifest=manifest)

    def _validate_parameter_ownership(self) -> None:
        seen: dict[int, str] = {}
        self._parameter_owners: dict[int, Optimizer] = {}
        for name in self.key_names:
            optimizer = self.optimizers_dict[name]
            for group in optimizer.param_groups:
                for param in group["params"]:
                    previous = seen.setdefault(id(param), name)
                    if previous != name:
                        raise ValueError(f"MultiOptimizer child parameter sets overlap: {previous!r} and {name!r}")
                    self._parameter_owners[id(param)] = optimizer

    def _child_param_groups(self) -> list[dict]:
        all_groups = []
        for name in self.key_names:
            opt = self.optimizers_dict[name]
            all_groups.extend(opt.param_groups)
        return all_groups

    @property
    def param_groups(self) -> list[dict]:
        """Expose live child groups, including groups replaced by checkpoint load."""
        if self._initializing:
            return self._initial_param_groups
        return self._child_param_groups()

    @param_groups.setter
    def param_groups(self, groups: list[dict]) -> None:
        if not self._initializing:
            raise AttributeError("MultiOptimizer groups are owned by its children")
        self._initial_param_groups = groups

    def add_param_group(self, param_group: dict) -> None:
        """Reject membership changes after the child ownership map is established."""
        if not self._initializing:
            raise NotImplementedError("Construct all child parameter groups before composing MultiOptimizer")
        super().add_param_group(param_group)

    def step(
        self,
        closure: Callable[[], torch.Tensor | float | None] | None = None,
    ) -> torch.Tensor | float | None:
        """Evaluate closure once and step each child in the declared order."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for name in self.key_names:
            opt = self.optimizers_dict[name]
            opt.step()
        return loss

    def zero_grad(self, set_to_none: bool = True) -> None:
        for name in self.key_names:
            opt = self.optimizers_dict[name]
            opt.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> DictValueType:
        """Export flattened child state, honoring the outer optimizer's hooks."""
        for hook in self._optimizer_state_dict_pre_hooks.values():
            hook(self)
        merged: DictValueType = {}
        for name in self.key_names:
            opt = self.optimizers_dict.get(name)
            # Swapped children expose materialized_optimizer_state() so DCP
            # never sees released device storage (spec §35).
            context = getattr(opt, "materialized_optimizer_state", None)
            if context is None:
                sd = self._get_child_state_dict(opt)
            else:
                with context():
                    sd = self._get_child_state_dict(opt)
            overlap = set(merged.keys()) & set(sd.keys())
            if overlap:
                raise KeyError(
                    f"Key clash while merging MultiOptimizer state dict for '{name}': {', '.join(sorted(overlap))}"
                )
            merged.update(sd)
        for hook in self._optimizer_state_dict_post_hooks.values():
            result = hook(self, merged)
            if result is not None:
                merged = result
        return merged

    def _get_child_state_dict(self, opt: Optimizer) -> DictValueType:
        self._prepare_child_checkpoint_state(opt)
        return get_optimizer_state_dict(
            self.model,
            opt,
            options=StateDictOptions(flatten_optimizer_state_dict=True),
        )

    def load_state_dict(self, state_dict: DictValueType) -> None:
        """Restore flattened child state with standard pre/post load hooks."""
        state_dict = state_dict.copy()
        for hook in self._optimizer_load_state_dict_pre_hooks.values():
            result = hook(self, state_dict)
            if result is not None:
                state_dict = result
        if "state" in state_dict and "param_groups" in state_dict:
            raise ValueError(
                "MultiOptimizer requires flattened parameter-name state; "
                "a legacy single/mixed optimizer checkpoint needs explicit conversion"
            )
        for name in self.key_names:
            opt = self.optimizers_dict.get(name)
            context = getattr(opt, "materialized_optimizer_state", None)
            if context is None:
                self._load_child_state_dict(opt, state_dict)
            else:
                # load device state -> sync CPU canonical copy -> evict (§35)
                with context():
                    self._load_child_state_dict(opt, state_dict)
        for hook in self._optimizer_load_state_dict_post_hooks.values():
            hook(self)

    def _load_child_state_dict(self, opt: Optimizer, state_dict: DictValueType) -> None:
        self._prepare_child_checkpoint_state(opt)
        set_optimizer_state_dict(
            self.model,
            opt,
            optim_state_dict=state_dict,
            options=StateDictOptions(flatten_optimizer_state_dict=True),
        )

    @staticmethod
    def _prepare_child_checkpoint_state(opt: Optimizer) -> None:
        prepare = getattr(opt, "prepare_checkpoint_state", None)
        if prepare is not None:
            prepare()

    @contextmanager
    def materialized_optimizer_state(self) -> Iterator[None]:
        """Combined materialization across all children that support it.

        Lets a caller (e.g. the trainer) keep every swapped child's state
        device-resident for the whole duration of a ``dcp.save``/``dcp.load``
        call, which reads/writes the tensors after ``state_dict()`` returns.
        Nesting with the per-child contexts in ``state_dict`` /
        ``load_state_dict`` is safe: each child's swap manager only evicts
        when its own nesting depth returns to zero.
        """
        with ExitStack() as stack:
            for name in self.key_names:
                context = getattr(self.optimizers_dict.get(name), "materialized_optimizer_state", None)
                if context is not None:
                    stack.enter_context(context())
            yield

    def __len__(self) -> int:
        return len(self.optimizers_dict)

    def __repr__(self) -> str:
        return self.optimizers_dict.__repr__()
