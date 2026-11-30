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

"""Internal parameter routing and child construction for MultiOptimizer."""

from __future__ import annotations

import inspect
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from fnmatch import fnmatchcase

from torch import nn
from torch.distributed.tensor import DTensor
from torch.optim import Optimizer

from fsdp_turbo.utils.log import print_rank

logger = logging.getLogger(__name__)


@dataclass
class OptimizerSpec:
    """One configured optimizer: its constructor and validated options."""

    name: str
    type: str | Callable[..., Optimizer]
    constructor: Callable[..., Optimizer]
    options: dict
    model_options: dict = field(default_factory=dict)
    # Constructor option names; ``None`` when ``**kwargs`` accepts anything.
    accepted: frozenset | None = None

    def accepts(self, key: str) -> bool:
        """Return whether the constructor accepts the named option."""
        return self.accepted is None or key in self.accepted


@dataclass(frozen=True)
class _ParameterRecord:
    """One trainable parameter and every name exposing the same object."""

    parameter: nn.Parameter
    names: tuple[str, ...]


def _collect_parameters(model: nn.Module, exclude_param_ids: Sequence[int] = ()) -> dict[int, _ParameterRecord]:
    """Collect final-model aliases after frozen/external parameters are excluded."""
    excluded = set(exclude_param_ids)
    parameters: dict[int, nn.Parameter] = {}
    names: dict[int, list[str]] = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        if not param.requires_grad or id(param) in excluded:
            continue
        parameters[id(param)] = param
        names.setdefault(id(param), []).append(name)
    return {pid: _ParameterRecord(param, tuple(names[pid])) for pid, param in parameters.items()}


def _resolve_parameter_routes(inventory: Mapping[int, _ParameterRecord], routes: Sequence[Mapping]) -> dict[int, str]:
    """Resolve ``{optimizer, names, patterns}`` routes; reject unmatched rules and conflicts."""
    owners: dict[int, str] = {}
    for index, route in enumerate(routes):
        target, names, patterns = route["optimizer"], route.get("names", ()), route.get("patterns", ())
        matched = [
            pid
            for pid, record in inventory.items()
            if any(name in names or any(fnmatchcase(name, pattern) for pattern in patterns) for name in record.names)
        ]
        if not matched:
            raise ValueError(f"optimizer.routes[{index}] for {target!r} matched no eligible parameters")
        for pid in matched:
            previous = owners.setdefault(pid, target)
            if previous != target:
                raise ValueError(f"Optimizer routes overlap for {inventory[pid].names}: {previous!r} and {target!r}")
    return owners


def _assign_parameters(
    model: nn.Module,
    inventory: Mapping[int, _ParameterRecord],
    specs: Mapping[str, OptimizerSpec],
    routes: Sequence[Mapping],
) -> dict[int, str]:
    """Assign routes first, then the first selector, then the first optimizer without a selector."""
    owners = _resolve_parameter_routes(inventory, routes)
    unrouted = [record.parameter for pid, record in inventory.items() if pid not in owners]
    selection_owner = None
    fallback = None
    for name, spec in specs.items():
        select = getattr(spec.constructor, "select_parameters", None)
        if select is None:
            if fallback is None:
                fallback = name
        elif selection_owner is None:
            selection_owner = name
            selected = select(model, unrouted, **spec.model_options)
            owners.update((id(param), name) for param in selected)
    leftover = [param for param in unrouted if id(param) not in owners]
    if leftover and fallback is None:
        names = [inventory[id(param)].names[0] for param in leftover]
        raise ValueError(f"No optimizer takes unrouted parameters {names}; add a route or a default optimizer")
    if fallback is not None:
        owners.update((id(param), fallback) for param in leftover)
    return owners


def _decay_groups(params: Sequence[nn.Parameter], names: Mapping[int, str], weight_decay: float) -> list[dict]:
    """Split parameters into decay and no-decay (1D or bias) groups."""
    decay = [p for p in params if p.ndim >= 2 and not names[id(p)].endswith(".bias")]
    decay_ids = {id(p) for p in decay}
    no_decay = [p for p in params if id(p) not in decay_ids]
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def _filter_param_groups(param_groups: Sequence[dict], params: Sequence[nn.Parameter]) -> list[dict]:
    """Filter parameter groups to a domain while preserving group settings."""
    allowed = {id(param) for param in params}
    filtered_groups = []
    for group in param_groups:
        kept = [param for param in group.get("params", ()) if id(param) in allowed]
        if kept:
            filtered_groups.append({**group, "params": kept})
    return filtered_groups


def _split_ep_non_ep_params(params: Sequence[nn.Parameter]) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Split trainable parameters by unflattened or flattened expert FSDP mesh dimensions."""
    ep_params: list[nn.Parameter] = []
    non_ep_params: list[nn.Parameter] = []
    for param in params:
        if not param.requires_grad:
            continue
        mesh = getattr(param, "device_mesh", None) if isinstance(param, DTensor) else None
        names = getattr(mesh, "mesh_dim_names", None) or ()
        (ep_params if "efsdp" in names or "edp_efsdp" in names else non_ep_params).append(param)
    return ep_params, non_ep_params


def _validate_optimizer_parameters(optimizer: Optimizer, expected: Sequence[nn.Parameter], instance_id: str) -> None:
    """Require a leaf optimizer owning exactly its assigned objects, once each."""
    if not isinstance(optimizer, Optimizer) or getattr(optimizer, "_is_multi_optimizer", False):
        raise TypeError(f"Optimizer instance {instance_id!r} must return a leaf torch.optim.Optimizer")
    actual = [id(param) for group in optimizer.param_groups for param in group["params"]]
    if len(actual) != len(set(actual)) or set(actual) != {id(param) for param in expected}:
        raise ValueError(
            f"Optimizer instance {instance_id!r} changed its assigned parameter set or duplicated parameters"
        )
    try:
        inspect.signature(optimizer.step).bind()
        inspect.signature(optimizer.zero_grad).bind(set_to_none=True)
    except (TypeError, ValueError) as error:
        raise TypeError(
            f"Optimizer instance {instance_id!r} must support step() without closure and zero_grad(set_to_none=True)"
        ) from error


def _make_routing_manifest(
    inventory: Mapping[int, _ParameterRecord],
    owners: Mapping[int, str],
    children: Mapping[str, Optimizer],
    sources: Mapping[str, str],
) -> str:
    """Serialize stable names, implementation identity and actual group order.

    Object identities are used only to join runtime records, never persisted.
    Constructor options are not a checkpoint-schema compatibility guarantee.
    """
    if set(owners) != set(inventory):
        raise ValueError("Optimizer routing did not cover every eligible parameter exactly once")
    actual = [id(param) for child in children.values() for group in child.param_groups for param in group["params"]]
    if len(actual) != len(inventory) or set(actual) != set(inventory):
        raise ValueError("Optimizer children do not cover every eligible parameter exactly once")
    manifest = {
        "version": 1,
        "instances": {name: sources[name] for name in sorted(set(owners.values()))},
        "parameters": [
            {"name": record.names[0], "aliases": sorted(record.names), "optimizer": owners[pid]}
            for pid, record in inventory.items()
        ],
        "children": [
            {
                "key": name,
                "implementation": f"{type(optimizer).__module__}.{type(optimizer).__qualname__}",
                "groups": [
                    [inventory[id(param)].names[0] for param in group["params"]] for group in optimizer.param_groups
                ],
            }
            # Sorted so reordering config entries without changing ownership keeps the manifest.
            for name, optimizer in sorted(children.items())
        ],
    }
    return json.dumps(manifest, sort_keys=True, separators=(",", ":"))


def _build_children(
    model: nn.Module,
    specs: Mapping[str, OptimizerSpec],
    routes: Sequence[Mapping],
    *,
    weight_decay: float,
    ep_enabled: bool,
    exclude_param_ids: Sequence[int],
) -> tuple[dict[str, Optimizer], str | None]:
    inventory = _collect_parameters(model, exclude_param_ids)
    if not inventory:
        raise RuntimeError("Optimizer construction found no trainable parameters")
    owners = _assign_parameters(model, inventory, specs, routes)
    names = {pid: record.names[0] for pid, record in inventory.items()}

    groups: dict[str, list[dict]] = {}
    extras: dict[str, dict] = {}
    for name, spec in specs.items():
        params = [record.parameter for pid, record in inventory.items() if owners[pid] == name]
        if spec.accepts("weight_decay"):
            groups[name] = _decay_groups(params, names, spec.options.get("weight_decay", weight_decay))
        else:
            groups[name] = [{"params": params}] if params else []
        prepare = getattr(spec.constructor, "prepare_param_groups", None)
        if prepare is not None:
            groups[name], extras[name] = prepare(model, groups[name], **spec.model_options)

    params = [record.parameter for record in inventory.values()]
    domains = zip(("ep", "non_ep"), _split_ep_non_ep_params(params)) if ep_enabled else (("non_ep", params),)
    children: dict[str, Optimizer] = {}
    for domain, domain_params in domains:
        for name, spec in specs.items():
            selected = _filter_param_groups(groups[name], domain_params)
            if not selected:
                continue
            expected = [param for group in selected for param in group["params"]]
            try:
                # Each child owns its options, so nested config is never shared across children.
                child = spec.constructor(selected, **deepcopy(spec.options), **extras.get(name, {}))
            except TypeError as error:
                raise TypeError(f"Cannot construct optimizer {name!r}: {error}") from error
            _validate_optimizer_parameters(child, expected, name)
            children[f"{domain}_{name}"] = child
    print_rank(logger.info, f"Built optimizer children: {tuple(children)}")
    if len(children) == 1 and not routes:
        return children, None

    types = {name: _type_label(spec.type) for name, spec in specs.items()}
    manifest = _make_routing_manifest(inventory, owners, children, types)
    return children, manifest


def _type_label(kind) -> str:
    if isinstance(kind, str):
        return kind
    return f"{getattr(kind, '__module__', '')}.{getattr(kind, '__qualname__', repr(kind))}"
