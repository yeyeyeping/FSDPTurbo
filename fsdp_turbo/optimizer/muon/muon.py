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

"""Muon optimizer entry point, state residency and checkpoint integration.

Parameters are held by :class:`~.param_group.MuonParamGroup` types; each step
the planner returns a plan and :class:`~.plan.MuonExecution` runs it. Both
state modes share that pipeline. ``swap=True`` only changes where momentum
lives: pinned CPU memory with H2D/D2H around each wave, instead of each
parameter's device ``muon_buffer``.
"""

from __future__ import annotations

import fnmatch
import logging
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn

from fsdp_turbo.utils.log import print_rank

from ..common.state_residency import detached_state_dict
from .comm import CommManager, normalize_muon_comm, rank_and_world
from .param_group import MuonParamGroup, NSOptions, ParamSpec
from .param_group.expert import find_per_expert_params
from .param_group.registry import (
    build_param_groups,
    match_param_group,
    plan_options_signature,
    registered_param_group_types,
)
from .plan import MuonBudgets, MuonExecution, MuonPlanner, assign_replica_coords, find_replica_group
from .state import MuonState, ResidentMuonState, SwapMuonState
from .state.base import STATE_KEY

logger = logging.getLogger(__name__)


def muon_params(param_groups: Sequence[Mapping[str, Any]]) -> list[nn.Parameter]:
    """Every parameter of ``param_groups``, in group order."""
    return [param for group in param_groups for param in group["params"]]


class Muon(torch.optim.Optimizer):
    """Distributed Muon for 2D matrices, per-head QKV and 3D expert weights.

    Further parameter types plug in through
    :func:`~.param_group.register_muon_param_group`.
    """

    MODEL_OPTIONS = ("ignore_params", "num_attention_heads", "num_key_value_heads", "head_dim", "hidden_size")

    def __init__(
        self,
        params: Iterable[torch.Tensor | dict[str, object]],
        lr: float = 2e-2,
        weight_decay: float = 0.1,
        matched_adamw_rms: float = 0.2,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        hybrid_ns: bool = False,
        gram_ns: bool = True,
        gram_ns_reset_steps: int = 2,
        comm: str = "p2p",
        swap: bool = False,
        mem_fraction_static: float = 0.8,
        p2p_wave_bytes: int = 1 << 30,
        local_wave_peak_bytes: int | None = None,
        hsdp_bc_bytes: int = 512 << 20,
        hsdp_bc_inflight_bytes: int | None = None,
        enable_hsdp: bool = True,
        hsdp_replica_count: int | None = None,
        discovered_by_parameter: dict[int, tuple[type[MuonParamGroup], Any]] | None = None,
        param_name_by_id: dict[int, str] | None = None,
    ) -> None:
        _validate_options(matched_adamw_rms, momentum, ns_steps, hybrid_ns, swap, mem_fraction_static)
        if not isinstance(gram_ns, bool):
            raise TypeError("gram_ns must be a bool")
        if (
            isinstance(gram_ns_reset_steps, bool)
            or not isinstance(gram_ns_reset_steps, int)
            or gram_ns_reset_steps <= 0
        ):
            raise ValueError("gram_ns_reset_steps must be a positive integer")
        super().__init__(
            params,
            {
                "lr": lr,
                "weight_decay": weight_decay,
                "matched_adamw_rms": matched_adamw_rms,
                "momentum": momentum,
                "nesterov": nesterov,
                "ns_steps": ns_steps,
                "hybrid_ns": hybrid_ns,
                "use_muon": True,
            },
        )
        for group in self.param_groups:
            if not group["use_muon"]:
                raise ValueError("Muon accepts only Muon parameter groups; use create_optimizer for mixed algorithms")
        comm_mode = normalize_muon_comm(comm)
        self.budgets = MuonBudgets(
            p2p_wave_bytes,
            local_wave_peak_bytes,
            hsdp_bc_bytes,
            hsdp_bc_inflight_bytes,
            float(mem_fraction_static),
        )
        params = muon_params(self.param_groups)
        # Unnamed parameters are named by position, so owner tie-breaks agree on every rank.
        names = dict(param_name_by_id or {})
        for index, param in enumerate(params):
            names.setdefault(id(param), f"param[{index}]")
        self.replica_group = find_replica_group(params, enable_hsdp=enable_hsdp, hsdp_replica_count=hsdp_replica_count)
        coords = assign_replica_coords(
            params,
            self.replica_group,
            names=names,
            ns_steps=max((int(group["ns_steps"]) for group in self.param_groups), default=5),
        )
        discovered = discovered_by_parameter or {}
        self.param_specs: dict[int, ParamSpec] = {}
        for index, group in enumerate(self.param_groups):
            for param in group["params"]:
                pid = id(param)
                claimed_by, layout = discovered.get(pid, (None, None))
                self.param_specs[pid] = ParamSpec(param, names[pid], index, claimed_by, layout, coords.get(pid, 0))
        self.ns_options = NSOptions(bool(hybrid_ns), bool(gram_ns), int(gram_ns_reset_steps))
        self.swap = swap
        self._materialize_depth = 0
        self._group_types = registered_param_group_types()
        self._comm = CommManager(
            comm_mode,
            replica_group=self.replica_group,
            broadcast_batch_bytes=self.budgets.swap_bc_batch_bytes,
            state_batch_bytes=self.budgets.hsdp_bc_bytes,
        )
        self._bind_state(self._new_state())
        # Match parameter types now so unsupported weights fail at construction.
        self._execution_groups()

    @property
    def hsdp_active(self) -> bool:
        return self.replica_group is not None

    def owns_momentum(self, param: nn.Parameter) -> bool:
        """Whether this HSDP replica keeps ``param``'s momentum; always true without HSDP."""
        return self._replica_coord(param) == rank_and_world(self.replica_group)[0]

    def _replica_coord(self, param: nn.Parameter) -> int:
        spec = self.param_specs.get(id(param))
        return spec.replica_coord if spec is not None else 0

    @staticmethod
    def select_parameters(
        model: nn.Module,
        params: Sequence[nn.Parameter],
        ignore_params: Sequence[str] | None = (),
        **_: object,
    ) -> list[nn.Parameter]:
        """Default Muon selection: expert weights and eligible matrices not ignored by name."""
        names = {id(p): n for n, p in model.named_parameters()}
        patterns = _normalize_ignore_params(ignore_params)
        experts = find_per_expert_params(model)
        selected, ignored = [], 0
        for param in params:
            name = names.get(id(param), "")
            if _matches_ignore_param(name, patterns):
                ignored += 1
            elif param in experts or _is_muon_eligible(name, param):
                selected.append(param)
        if patterns:
            print_rank(logger.info, f"[muon] ignore_params matched {ignored} parameter(s): {patterns}")
        return selected

    @staticmethod
    def prepare_param_groups(
        model: nn.Module,
        groups: Sequence[dict[str, object]],
        **model_options: Any,
    ) -> tuple[list[dict[str, object]], dict[str, object]]:
        """Split each group by parameter type, in registration order, and return constructor metadata.

        Every type discovers its parameters in ``model``; the first type that
        discovers a parameter claims it with its layout. A parameter no type
        matches is a configuration error rather than a silent switch to another
        algorithm. ``ignore_params`` affects default selection only, not
        explicitly routed groups.
        """
        model_options.pop("ignore_params", None)
        group_types = registered_param_group_types()
        names = {id(param): name for name, param in model.named_parameters()}
        params = [param for group in groups for param in group["params"]]
        discovered: dict[int, tuple[type[MuonParamGroup], Any]] = {}
        for group_type in group_types if params else ():
            for pid, layout in group_type.discover(model, params, **model_options).items():
                discovered.setdefault(pid, (group_type, layout))
        out: list[dict[str, object]] = []
        for index, group in enumerate(groups):
            base = {key: value for key, value in group.items() if key != "params"}
            members: dict[type[MuonParamGroup], list[nn.Parameter]] = {group_type: [] for group_type in group_types}
            for param in group["params"]:
                claimed_by, layout = discovered.get(id(param), (None, None))
                spec = ParamSpec(param, names.get(id(param), ""), index, claimed_by, layout)
                group_type = match_param_group(spec, group, group_types)
                if group_type is None:
                    raise ValueError(f"Muon does not support the layout of {spec.name or id(param)!r}")
                members[group_type].append(param)
            for group_type, typed in members.items():
                chunks = [[param] for param in typed] if group_type.param_group_per_member else [typed] if typed else []
                out.extend({**base, "params": chunk, "use_muon": True} for chunk in chunks)
        return out, {"discovered_by_parameter": discovered, "param_name_by_id": names}

    def _new_state(self) -> MuonState:
        return SwapMuonState(self.state) if self.swap else ResidentMuonState(self.state)

    def _bind_state(self, state: MuonState) -> None:
        """Use ``state`` from now on: groups, planner and execution are rebuilt around it."""
        self._state = state
        self._planner = MuonPlanner(self.budgets, self.replica_group)
        self._execution = MuonExecution(state, self._comm, self.ns_options, self.replica_group)
        self._groups: list[MuonParamGroup] = []
        self._groups_signature: tuple | None = None

    def _execution_groups(self) -> list[MuonParamGroup]:
        """Parameter-type groups, rebuilt when the group list, membership or a plan option changes."""
        signature = (id(self.param_groups), plan_options_signature(self.param_groups, self._group_types))
        if signature != self._groups_signature:
            self._groups = build_param_groups(self.param_groups, self._group_types, self.param_specs)
            self._groups_signature = signature
        return self._groups

    @torch.no_grad()
    def step(
        self,
        closure: Callable[[], torch.Tensor | float] | None = None,
    ) -> torch.Tensor | float | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        plan = self._planner.get_plan(self._execution_groups(), muon_params(self.param_groups))
        self._execution.execute(plan)
        return loss

    @torch.no_grad()
    def prepare_checkpoint_state(self) -> None:
        """Declare momentum for every parameter so checkpoint I/O needs no dummy step."""
        for param in muon_params(self.param_groups):
            self._state.declare(param)

    @contextmanager
    def materialized_optimizer_state(self) -> Iterator[None]:
        """Make momentum complete and device-resident for checkpoint I/O; nestable.

        HSDP stores momentum only on each parameter's replica owner; the owner
        broadcasts it for the checkpoint, and the copies are dropped afterwards.
        """
        self._materialize_depth += 1
        try:
            if self._materialize_depth == 1:
                self.prepare_checkpoint_state()
                self._state.materialize()
                self._broadcast_replica_momentum()
            yield
        finally:
            self._materialize_depth -= 1
            if self._materialize_depth == 0:
                self._state.evict()
                self._drop_replica_momentum()

    def _broadcast_replica_momentum(self) -> None:
        if self.hsdp_active:
            self._execution.broadcast_momentum(
                [(self._replica_coord(param), self.state[param][STATE_KEY]) for param in muon_params(self.param_groups)]
            )

    def _drop_replica_momentum(self) -> None:
        if not self.hsdp_active:
            return
        for param in muon_params(self.param_groups):
            if not self.owns_momentum(param):
                self._state.drop(param)

    def state_dict(self) -> dict[str, object]:
        if self._materialize_depth:
            return super().state_dict()
        with self.materialized_optimizer_state():
            checkpoint = super().state_dict()
            if not self.swap:
                return checkpoint
            # Leaving the context releases the device storage behind live shells.
            return detached_state_dict(checkpoint)

    def load_state_dict(self, state_dict: dict[str, object]) -> None:
        """Load, then rebind state, groups, planner and execution: loading replaces ``state`` and ``param_groups``."""
        old = self._state
        materialized = old.is_materialized
        if not materialized:
            old.flush()
        super().load_state_dict(state_dict)
        self._bind_state(self._new_state())
        if materialized:
            self.prepare_checkpoint_state()
            self._state.resume_from(old)


def _validate_options(matched_adamw_rms, momentum, ns_steps, hybrid_ns, swap, mem_fraction_static) -> None:
    if isinstance(matched_adamw_rms, bool) or not isinstance(matched_adamw_rms, (int, float)) or matched_adamw_rms <= 0:
        raise ValueError("matched_adamw_rms must be positive")
    if isinstance(momentum, bool) or not isinstance(momentum, (int, float)) or not 0 <= momentum < 1:
        raise ValueError("momentum must be in the range [0, 1)")
    if isinstance(ns_steps, bool) or not isinstance(ns_steps, int) or ns_steps <= 0:
        raise ValueError("ns_steps must be a positive integer")
    if not isinstance(swap, bool):
        raise TypeError("swap must be a bool")
    if not 0 < mem_fraction_static <= 1:
        raise ValueError(f"mem_fraction_static must be in (0, 1], got {mem_fraction_static}")
    if hybrid_ns and ns_steps <= 8:
        print_rank(
            logger.warning,
            f"hybrid_ns is true but ns_steps={ns_steps} <= 8; secondary Newton-Schulz coefficients will not run",
        )


def _normalize_ignore_params(ignore_params: Sequence[str] | None) -> tuple[str, ...]:
    """Drop empty entries; keep original order for matching."""
    if not ignore_params:
        return ()
    normalized = []
    for raw in ignore_params:
        if not isinstance(raw, str):
            raise TypeError(f"muon_ignore_params entries must be strings, got {type(raw).__name__}")
        pattern = raw.strip()
        if pattern:
            normalized.append(pattern)
    return tuple(normalized)


def _matches_ignore_param(name: str, ignore_params: Sequence[str]) -> bool:
    """True when ``name`` hits a config ignore token or glob."""
    if not name or not ignore_params:
        return False
    lowered = name.lower()
    for pattern in ignore_params:
        lowered_pattern = pattern.lower()
        if any(char in pattern for char in "*?["):
            if fnmatch.fnmatch(lowered, lowered_pattern):
                return True
        elif lowered_pattern in lowered:
            return True
    return False


def _is_muon_eligible(name: str, param: nn.Parameter) -> bool:
    """Keep embedding and output tables outside default Muon selection."""
    if len(param.shape) != 2 or name.endswith(".bias"):
        return False
    lowered = name.lower()
    exclude_tokens = (
        "embedding",
        "embed_tokens",
        "tok_embeddings",
        "word_embeddings",
        "lm_head",
        "output_layer",
    )
    if any(token in lowered for token in exclude_tokens):
        return False
    # Catch other *embed* tables without matching unrelated names.
    if re.search(r"(?:^|[._])embed(?:ding)?s?(?:[._]|$)", lowered):
        return False
    return True
