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

"""Implementation-backend dispatch, with an isolated legacy device registry."""

from collections.abc import Callable, Mapping
from functools import partial
from itertools import chain
import logging
from typing import Literal, TypeVar, TYPE_CHECKING

import torch

from fsdp_turbo.ops import legacy_registry
from fsdp_turbo.ops.legacy_registry import _OPERATOR_REGISTRY, get_device_ops_module
from fsdp_turbo.utils.log import log_warning_once, print_rank

if TYPE_CHECKING:
    from fsdp_turbo.ops.config import OpsConfig

Backend = Literal["ascendc", "tilelang", "tilekernels", "pypto", "triton", "deepgemm", "transformer_engine", "eager"]
BACKEND_PRIORITY: tuple[Backend, ...] = (
    "ascendc",
    "tilelang",
    "tilekernels",
    "pypto",
    "triton",
    "deepgemm",
    "transformer_engine",
    "eager",
)
# _BACKEND_REGISTRY Structure: op_name -> backend -> device_type -> callable.
# Example: {op_name: {backend: {device_type: impl_func, "*": portable_func}}}.
# "*" denotes a device-independent implementation.
_BACKEND_REGISTRY: dict[str, dict[str, dict[str, Callable]]] = {}
_OPS_BACKEND_CONFIG: "OpsConfig | None" = None
# Cache callables only, never tensors or autograd results.
_CALLABLE_CACHE: dict[str, dict[str, Callable]] = {}
_Function = TypeVar("_Function", bound=Callable)
_logger = logging.getLogger(__name__)


def register_op(
    op_name: str, backend: str, *, devices: tuple[str, ...] | None = None
) -> Callable[[_Function], _Function]:
    """Decorator for registering operator implementations for specific backends.

    Args:
        op_name: Name of the operator (e.g., 'my_op').
        backend: Implementation backend: 'ascendc', 'tilelang', 'tilekernels',
            'pypto', 'triton', 'deepgemm', 'transformer_engine' or 'eager'.
            Legacy 'cpu', 'npu' and 'cuda' registrations
            are forwarded to the separate device registry.
        devices: Supported device types (e.g., ('npu',) or ('cuda',)).
            If None, the implementation is device-independent. Device types
            limit applicability without changing backend priority.

    Returns:
        Decorator function that registers and returns the implementation.

    Example:
        @register_op('my_op', 'eager')
        def my_op_eager(x):
            return x + 1

        @register_op('my_op', 'triton', devices=('npu',))
        def my_op_triton_npu(x):
            # NPU-specific Triton implementation
            ...
    """
    if backend in ("cpu", "npu", "cuda"):
        return legacy_registry.register_op(op_name, backend)
    if backend not in BACKEND_PRIORITY:
        raise ValueError(f"Unknown backend {backend!r}; expected one of {BACKEND_PRIORITY}")

    def decorator(func: _Function) -> _Function:
        implementations = _BACKEND_REGISTRY.setdefault(op_name, {}).setdefault(backend, {})
        for device in devices if devices is not None else ("*",):
            implementations[device] = func
        _CALLABLE_CACHE.clear()
        return func

    return decorator


def _current_device() -> str:
    accelerator = torch.accelerator.current_accelerator()
    return accelerator.type if accelerator is not None else "cpu"


def _resolve_impl_func(
    device_impls: Mapping[str, Callable],
    args: tuple[object, ...],
    kwargs: dict[str, object],
    device: str | None = None,
) -> tuple[Callable | None, str | None]:
    """Resolve an implementation and reuse device metadata within one call.

    device_impls maps device types to callables, e.g. {device_type: impl_func}
    or {"*": portable_func}. A sole "*" needs no device lookup.
    """
    if not device_impls:
        return None, device
    if len(device_impls) == 1 and "*" in device_impls:
        return device_impls["*"], device
    if device is None:
        tensor = (
            args[0]
            if args and isinstance(args[0], torch.Tensor)
            else next((value for value in chain(args, kwargs.values()) if isinstance(value, torch.Tensor)), None)
        )
        device = tensor.device.type if tensor is not None else _current_device()
    return device_impls.get(device, device_impls.get("*")), device


def set_ops_backend_config(ops: "OpsConfig | dict[str, Backend | None | dict[str, list[str]]]") -> None:
    """Apply args.ops as process-wide backend selections.

    Apply validated selections; missing or None entries use BACKEND_PRIORITY.
    Unconfigured operators fall back automatically; configured operators require
    config.enable_fallback to try other backends.
    Each call replaces the previous configuration, without retaining old keys.
    Call during model initialization, not between forward, backward or replay.
    Models in the same process share this configuration; the last call wins.
    Each call also clears resolved implementations, even for unchanged ops.
    """
    from fsdp_turbo.ops.config import OpsConfig, OpsPolicyConfig

    if isinstance(ops, dict):
        ops = OpsConfig(**ops)
    if isinstance(ops.config, dict):
        ops.config = OpsPolicyConfig(**ops.config)
    global _OPS_BACKEND_CONFIG
    _OPS_BACKEND_CONFIG = ops
    _CALLABLE_CACHE.clear()


def get_op(op_name: str, device_type: str | None = None) -> Callable:
    """Get an operator callable using backend or legacy device dispatch.

    Args:
        op_name: Name of the registered operator (e.g., 'my_op').
        device_type: Device type for unmigrated operators ('cpu', 'npu' or
            'cuda'). If None, legacy dispatch uses the current accelerator
            type, or 'cpu' when no accelerator is available. Must be None for
            migrated operators; select their backend via set_ops_backend_config.

    Returns:
        Callable accepting the operator's arguments. For migrated operators,
        backend selection and fallback occur on invocation through dispatch_op,
        using the current backend configuration and actual input device.
        For unmigrated operators, returns the resolved implementation function.

    """
    if op_name not in _BACKEND_REGISTRY:
        return legacy_registry.get_op(op_name, device_type)
    if device_type is not None:
        raise TypeError(f"{op_name} uses set_ops_backend_config(), not device_type=.")
    return partial(dispatch_op, op_name)


def _dispatch_with_fallback(
    op_name: str,
    args: tuple[object, ...],
    kwargs: dict[str, object],
    device: str | None,
    failed_func: Callable | None = None,
    failed_error: ModuleNotFoundError | None = None,
) -> object:
    selected = getattr(_OPS_BACKEND_CONFIG, op_name, None)
    candidates = (
        BACKEND_PRIORITY
        if selected is None
        else (selected, *(backend for backend in BACKEND_PRIORITY if backend != selected))
    )
    implementations = _BACKEND_REGISTRY[op_name]
    last_error = None
    for backend in candidates:
        device_impls = implementations.get(backend, {})
        try:
            func, device = _resolve_impl_func(device_impls, args, kwargs, device)
            if func is None:
                device_detail = f" for device {device!r}" if device_impls else ""
                last_error = ModuleNotFoundError(
                    f"Operator {op_name!r} has no {backend!r} implementation{device_detail}."
                )
            elif func is failed_func:
                last_error = failed_error
            else:
                result = func(*args, **kwargs)
                _CALLABLE_CACHE.setdefault(op_name, {})[device or "*"] = func
                return result
        except ModuleNotFoundError as error:
            last_error = error
        if selected is not None and op_name not in _OPS_BACKEND_CONFIG.config.enable_fallback:
            raise RuntimeError(
                f"Operator {op_name!r} cannot use preferred backend {backend!r}: {last_error} Fallback is disabled."
            ) from last_error
        if backend == selected:
            print_rank(
                partial(log_warning_once, _logger),
                f"Configured ops.{op_name}={selected!r} is unavailable: {last_error} "
                f"Falling back in priority order {BACKEND_PRIORITY}.",
            )
    raise ModuleNotFoundError(f"Operator {op_name!r} has no available backend; attempted {candidates}.") from last_error


def dispatch_op(
    op_name: str,
    *args: object,
    device_type: str | None = None,
    **kwargs: object,
) -> object:
    """Dispatch an operator call to an available implementation.

    Migrated operators try the configured backend first, then BACKEND_PRIORITY.
    Successful implementations are cached per operator and input device.
    ModuleNotFoundError invalidates a cached choice and triggers fallback;
    input-specific rejection leaves fallback choices uncached. Other errors propagate.
    Only unavailable configured backends warn. Configuration and registration changes clear the cache.
    Unconfigured operators fall back automatically in priority order. Configured
    operators require ops.config.enable_fallback to try other backends;
    otherwise, an unavailable configured backend raises RuntimeError.

    Args:
        op_name: Name of the registered operator (e.g., 'my_op').
        *args: Positional arguments passed to the operator implementation.
        device_type: Device type for unmigrated operators ('cpu', 'npu' or
            'cuda'). If None, legacy dispatch uses the current accelerator
            type, or 'cpu' when no accelerator is available. Must be None for
            migrated operators, which infer the device from the first tensor
            in args or kwargs, falling back to the current accelerator or CPU.
        **kwargs: Keyword arguments passed to the operator implementation.

    Returns:
        Result of the operator call, as returned by the selected implementation.

    """
    if op_name not in _BACKEND_REGISTRY:
        return legacy_registry.dispatch_op(op_name, *args, device_type=device_type, **kwargs)
    if device_type is not None:
        raise TypeError(f"{op_name} uses set_ops_backend_config(), not device_type=.")
    func, device = _resolve_impl_func(_CALLABLE_CACHE.get(op_name, {}), args, kwargs)
    if func is None:
        # Resolve on the first call per op/device or after cache invalidation;
        # subsequent calls reuse the cached callable below.
        return _dispatch_with_fallback(op_name, args, kwargs, device)
    try:
        return func(*args, **kwargs)
    except ModuleNotFoundError as error:
        _CALLABLE_CACHE.pop(op_name, None)
        return _dispatch_with_fallback(op_name, args, kwargs, device, func, error)


__all__ = [
    "Backend",
    "BACKEND_PRIORITY",
    "register_op",
    "get_op",
    "dispatch_op",
    "set_ops_backend_config",
    "get_device_ops_module",
    "_OPERATOR_REGISTRY",
]
