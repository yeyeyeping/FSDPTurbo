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

"""Construct legacy optimizers and compose named optimizers by parameter ownership."""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, is_dataclass
from importlib import import_module
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.distributed.tensor import DTensor
from torch.optim import Optimizer

from fsdp_turbo.optimizer.multi_optimizer import MultiOptimizer, OptimizerSpec
from fsdp_turbo.utils.log import print_rank

if TYPE_CHECKING:
    from fsdp_turbo.fsdp_turbo_config import OptimizerConfig
    from fsdp_turbo.memory.memfabric_adapter.config import DramPoolConfig

logger = logging.getLogger(__name__)

_registry: dict[str, Callable[..., torch.optim.Optimizer]] = {}
_INHERITED = ("lr", "weight_decay")

__all__ = ["OptimizerFactory", "create_optimizer", "normalize_optimizer_config"]


class OptimizerFactory:
    """Create optimizers from torch.optim or user-registered sources.

    Priority: custom_fn > registered > torch.optim.

    Usage:
        # torch.optim (default)
        optimizer = OptimizerFactory.create("AdamW", model.parameters(), lr=1e-4)

        # Register a custom creator
        OptimizerFactory.register("my_opt", my_optimizer_fn)
        optimizer = OptimizerFactory.create("my_opt", model.parameters())

        # Pass custom_fn directly
        optimizer = OptimizerFactory.create("my_opt", model.parameters(), custom_fn=my_optimizer_fn)
    """

    @staticmethod
    def register(name: str, custom_fn: Callable[..., torch.optim.Optimizer]) -> None:
        """Register a custom optimizer creator.

        Args:
            name: Identifier for the custom creator.
            custom_fn: Callable that returns an optimizer, receives **kwargs.
        """
        _registry[name] = custom_fn
        print_rank(logger.info, f"Registered custom optimizer creator: {name}")

    @staticmethod
    def resolve(source: str) -> Callable[..., torch.optim.Optimizer]:
        """Resolve a constructor without reserving any of its keyword arguments."""
        if source in _registry:
            return _registry[source]
        opt_cls = getattr(torch.optim, source, None)
        if opt_cls is None:
            available = [key for key in dir(torch.optim) if key[0].isupper()]
            raise KeyError(f"Optimizer '{source}' not found in torch.optim. Available: {available}")
        return opt_cls

    @staticmethod
    def create(
        source: str,
        *args: object,
        custom_fn: Callable[..., torch.optim.Optimizer] | None = None,
        **kwargs: object,
    ) -> torch.optim.Optimizer:
        """Create an optimizer.

        Priority: custom_fn > registered > torch.optim.

        Args:
            source: Optimizer name in torch.optim (e.g. "AdamW", "SGD") or registered name.
            *args: Positional args forwarded to the optimizer constructor (e.g. model.parameters()).
            custom_fn: Optional callable that returns an optimizer, receives *args, **kwargs.
            **kwargs: Keyword args forwarded to the optimizer constructor (e.g. lr, weight_decay).
        """
        if custom_fn is not None:
            print_rank(logger.info, f"Creating optimizer from custom_fn: {source}")
            return custom_fn(*args, **kwargs)

        constructor = OptimizerFactory.resolve(source)
        origin = "registered source" if source in _registry else "torch.optim"
        print_rank(logger.info, f"Creating optimizer from {origin}: {source}")
        return constructor(*args, **kwargs)


def resolve_optimizer_type(kind: str | Callable[..., Optimizer]) -> Callable[..., Optimizer]:
    """Resolve a direct callable, built-in named optimizer, dotted path, or registry name."""
    if callable(kind):
        return kind
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError(f"optimizer type must be a non-empty string or callable, got {kind!r}")
    builtin = kind.strip().lower()
    if builtin == "muon":
        from fsdp_turbo.optimizer.muon import Muon

        return Muon
    if builtin == "adamw":
        from fsdp_turbo.optimizer.adamw import AdamW

        return AdamW
    if "." in kind:
        if ":" in kind:
            raise ValueError(f"Use dotted callable paths, not colon paths: {kind!r}.")
        module_path, _, name = kind.rpartition(".")
        constructor = getattr(import_module(module_path), name, None)
        if not callable(constructor):
            raise TypeError(f"Resolved object {kind!r} is not callable.")
        return constructor
    return OptimizerFactory.resolve(kind)


def _constructor_parameters(constructor: Callable) -> dict[str, inspect.Parameter] | None:
    """Named options after the parameter argument; ``None`` when ``**kwargs`` accepts anything.

    A class forwarding ``**kwargs`` to its base contributes the base's options too.
    """
    targets = (
        [vars(cls)["__init__"] for cls in constructor.__mro__ if "__init__" in vars(cls)]
        if isinstance(constructor, type)
        else [constructor]
    )
    options: dict[str, inspect.Parameter] = {}
    for target in targets:
        parameters = [p for p in inspect.signature(target).parameters.values() if p.name != "self"]
        options.update(
            (p.name, p)
            for p in parameters[1:]
            if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY) and p.name not in options
        )
        if not any(p.kind is p.VAR_KEYWORD for p in parameters):
            return options
    return None


def _coerce(value, default):
    """YAML reads ``1e-8`` and CLI overrides as strings; follow the numeric default's type."""
    if not isinstance(value, str) or isinstance(default, bool) or not isinstance(default, (int, float)):
        return value
    number = float(value)
    return int(number) if isinstance(default, int) and number.is_integer() else number


def _entry_mapping(spec):
    """A typed built-in entry as options; ``None`` lr / weight_decay inherit the defaults."""
    if not is_dataclass(spec) or isinstance(spec, type):
        return spec
    return {key: value for key, value in asdict(spec).items() if value is not None or key not in _INHERITED}


def resolve_optimizer(name: str, spec: Mapping, defaults: Mapping) -> OptimizerSpec:
    """Validate one ``optimizers`` entry against its constructor signature."""
    spec = _entry_mapping(spec)
    if not isinstance(spec, Mapping) or "type" not in spec:
        raise ValueError(f"optimizer.optimizers.{name} must be a mapping with a 'type'")
    constructor = resolve_optimizer_type(spec["type"])
    options = {key: value for key, value in spec.items() if key != "type"}
    model_options = {key: options.pop(key) for key in getattr(constructor, "MODEL_OPTIONS", ()) if key in options}
    accepted = _constructor_parameters(constructor)
    if accepted is not None:
        unknown = sorted(set(options) - set(accepted))
        if unknown:
            raise ValueError(f"optimizer.optimizers.{name}: unknown option(s) {unknown} for type {spec['type']!r}")
        options = {key: _coerce(value, accepted[key].default) for key, value in options.items()}
    for key, value in defaults.items():
        if key not in options and (accepted is None or key in accepted):
            options[key] = value
    return OptimizerSpec(
        name, spec["type"], constructor, options, model_options, None if accepted is None else frozenset(accepted)
    )


def normalize_optimizer_config(
    optimizers: Mapping[str, Mapping],
    routes: Sequence[Mapping],
    defaults: Mapping,
) -> tuple[dict[str, dict], list[dict]]:
    """Validate configured optimizers and routes; return them with coerced option values."""
    if not isinstance(optimizers, Mapping):
        raise ValueError("optimizer.optimizers must be a mapping of name to options")  # noqa: TRY004
    specs = {}
    for name, spec in optimizers.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("optimizer.optimizers names must be non-empty strings")
        resolved = resolve_optimizer(name, spec, defaults)
        specs[name] = {"type": resolved.type, **resolved.model_options, **resolved.options}
    return specs, normalize_routes(routes, specs)


def normalize_routes(routes: Sequence[Mapping], targets: Mapping) -> list[dict]:
    """Validate ``{optimizer, names, patterns}`` routes against configured optimizer names."""
    if not isinstance(routes, (list, tuple)):
        raise ValueError("optimizer.routes must be a list")  # noqa: TRY004
    normalized = []
    for index, route in enumerate(routes):
        if not isinstance(route, Mapping) or set(route) - {"optimizer", "names", "patterns"}:
            raise ValueError(f"optimizer.routes[{index}] must contain only optimizer, names and patterns")
        if route.get("optimizer") not in targets:
            raise ValueError(f"optimizer.routes[{index}] targets unknown optimizer {route.get('optimizer')!r}")
        selectors = {key: list(route.get(key) or []) for key in ("names", "patterns")}
        if any(not isinstance(item, str) or not item.strip() for items in selectors.values() for item in items):
            raise ValueError(f"optimizer.routes[{index}] names/patterns must be non-empty strings")
        if not selectors["names"] and not selectors["patterns"]:
            raise ValueError(f"optimizer.routes[{index}] needs at least one name or pattern")
        normalized.append({"optimizer": route["optimizer"], **selectors})
    return normalized


def is_ep_enabled(model: nn.Module) -> bool:
    """Detect EP from the model's configuration without global parallel state."""
    cfg = getattr(model, "config", None)
    distributed_config = getattr(cfg, "distributed", None)
    if distributed_config is not None:
        return int(getattr(distributed_config, "expert_parallel_size", 1)) > 1
    # MindSpeed ParallelEngineConfig stores EP size on the wrapper config itself.
    expert_parallel_size = getattr(cfg, "expert_parallel_size", None)
    return expert_parallel_size is not None and int(expert_parallel_size) > 1


def _create_legacy_optimizer(
    parameters: Sequence[nn.Parameter],
    config: OptimizerConfig,
    *,
    bigmemory: bool = False,
) -> Optimizer:
    kwargs = {
        "lr": config.lr,
        "weight_decay": config.weight_decay,
        "betas": (config.adam_beta1, config.adam_beta2),
        "eps": config.adam_epsilon,
    }
    if config.optimizer_type == "AdamWSwap":
        # None leaves the legacy implementation's defaults intact.
        swap_kwargs = {
            "mem_fraction_static": config.mem_fraction_static,
            "state_keys": config.state_keys,
            "param_prefetch": config.param_prefetch,
            "chunk_numel": config.swap_chunk_numel,
            "resident_states_ratio": config.resident_states_ratio,
            "prefetch_budget_ratio": config.swap_prefetch_budget_ratio,
            "prefetch_batches": config.swap_prefetch_batches,
        }
        kwargs.update((key, value) for key, value in swap_kwargs.items() if value is not None)
        if bigmemory:
            kwargs["_bigmemory"] = True

    # Keep foreach buckets homogeneous without changing legacy group hyperparameters.
    dtensor_params, plain_params = [], []
    for param in parameters:
        # pylint: disable-next=unidiomatic-typecheck
        (dtensor_params if type(param) is DTensor else plain_params).append(param)
    groups = [{"params": params} for params in (dtensor_params, plain_params) if params]
    return OptimizerFactory.create(config.optimizer_type, groups, **kwargs)


def _uses_bigmemory(config: OptimizerConfig, dram_pool: DramPoolConfig | None) -> bool:
    return (
        dram_pool is not None
        and config.backend == "bigmemory"
        and dram_pool.enabled
        and dram_pool.backend == "bigmemory"
    )


def _create_from_config(
    model: nn.Module,
    config: OptimizerConfig,
    ep_size: int | None,
    dram_pool: DramPoolConfig | None,
    configure_legacy_optimizer: Callable[[Optimizer], None] | None,
) -> Optimizer:
    """Compose the configured optimizers and attach hooks to the legacy optimizer."""
    from fsdp_turbo.distributed.vocab_parallel import host_vocab_row_grads

    bigmemory = _uses_bigmemory(config, dram_pool)
    # Host vocabulary rows keep their ledger on the embedding module, not the parameter.
    row_grads = host_vocab_row_grads(model)
    if config.optimizers:
        if bigmemory:
            raise ValueError("The bigmemory optimizer backend supports only the legacy AdamWSwap optimizer_type")
        if row_grads:
            # VocabOptimizer would hide the named optimizers' checkpoint hooks
            # (routing manifest, state materialization) from Checkpointer.
            raise NotImplementedError("Vocabulary-parallel parameters do not support named optimizers yet")
        return create_optimizer(
            model, config.optimizers, config.routes, lr=config.lr, weight_decay=config.weight_decay, ep_size=ep_size
        )
    dense_parameters = [parameter for parameter in model.parameters() if parameter not in row_grads]
    sparse = None
    if row_grads:
        from fsdp_turbo.optimizer.cpu_sparse_optimizer import VocabSparseAdam

        sparse = VocabSparseAdam(
            row_grads,
            row_grads=row_grads,
            lr=config.lr,
            betas=(config.adam_beta1, config.adam_beta2),
            eps=config.adam_epsilon,
        )
        if not dense_parameters:
            return sparse

    dense = _create_legacy_optimizer(dense_parameters, config, bigmemory=bigmemory)
    optimizer = dense
    if sparse is not None:
        from fsdp_turbo.distributed.vocab_parallel.vocab_optimizer import VocabOptimizer

        optimizer = VocabOptimizer(dense, sparse)
    if configure_legacy_optimizer is not None and dense_parameters:
        configure_legacy_optimizer(dense)
    return optimizer


def create_optimizer(
    model: nn.Module,
    optimizers: Mapping[str, Mapping] | None = None,
    routes: Sequence[Mapping] = (),
    *,
    lr: float | None = None,
    weight_decay: float | None = None,
    ep_size: int | None = None,
    exclude_param_ids: Sequence[int] = (),
    config: OptimizerConfig | None = None,
    dram_pool: DramPoolConfig | None = None,
    configure_legacy_optimizer: Callable[[Optimizer], None] | None = None,
) -> Optimizer:
    """Build the trainer's optimizer from ``config`` or compose explicit named optimizers.

    With ``config`` (optionally with ``dram_pool``), a config with no named optimizers
    uses every model parameter and bypasses routing, EP splitting and decay groups;
    the bigmemory backend reaches only a legacy AdamWSwap, and vocabulary-parallel
    parameters go to a sparse Adam wrapped with the dense optimizer in a
    ``VocabOptimizer``. Otherwise pass ``optimizers`` with the defaults ``lr`` and
    ``weight_decay``: one child without routes is returned directly, and several
    children are composed into a ``MultiOptimizer`` with a checkpoint routing manifest.

    With ``config``, ``configure_legacy_optimizer`` runs once on the legacy optimizer
    when it owns parameters, including the dense member of a ``VocabOptimizer``.
    Named optimizers and vocabulary-only optimizers do not call it.
    """
    if config is not None:
        if optimizers is not None or routes or lr is not None or weight_decay is not None or exclude_param_ids:
            raise TypeError("create_optimizer accepts either config or explicit named optimizer options")
        return _create_from_config(model, config, ep_size, dram_pool, configure_legacy_optimizer)
    if configure_legacy_optimizer is not None:
        raise TypeError("configure_legacy_optimizer requires config")
    if dram_pool is not None:
        raise TypeError("dram_pool requires config")
    if not isinstance(model, nn.Module):
        raise TypeError("Optimizer construction expects the full model module")
    if not optimizers:
        raise ValueError("create_optimizer needs at least one configured optimizer")
    if lr is None or weight_decay is None:
        raise TypeError("create_optimizer needs lr and weight_decay defaults for named optimizers")
    specs = {
        name: resolve_optimizer(name, spec, {"lr": lr, "weight_decay": weight_decay})
        for name, spec in optimizers.items()
    }
    routes = normalize_routes(routes, specs)
    ep_enabled = is_ep_enabled(model) if ep_size is None else int(ep_size) > 1
    return MultiOptimizer.from_model(
        model,
        specs,
        routes,
        weight_decay=weight_decay,
        ep_enabled=ep_enabled,
        exclude_param_ids=exclude_param_ids,
    )
