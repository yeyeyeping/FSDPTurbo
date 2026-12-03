# Copyright 2025 Huawei Technologies Co., Ltd.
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
# Copyright 2025 Bytedance Ltd. and or its affiliates
import sys
import types

import torch


IS_FLA_NPU_AVAILABLE = False
try:
    import fla_npu  # noqa: F401

    IS_FLA_NPU_AVAILABLE = True
except Exception:
    IS_FLA_NPU_AVAILABLE = False


IS_TRITON_AVAILABLE = False
try:
    import triton  # noqa: F401

    IS_TRITON_AVAILABLE = True
except Exception:
    IS_TRITON_AVAILABLE = False


IS_TRITON_ASCEND_KERNELS_AVAILABLE = False
if IS_TRITON_AVAILABLE:
    try:
        import triton_ascend_kernels  # noqa: F401

        IS_TRITON_ASCEND_KERNELS_AVAILABLE = True
    except Exception:
        IS_TRITON_ASCEND_KERNELS_AVAILABLE = False


IS_MINDSPEED_OPS_AVAILABLE = False
try:
    import mindspeed_ops  # noqa: F401

    IS_MINDSPEED_OPS_AVAILABLE = True
except Exception:
    IS_MINDSPEED_OPS_AVAILABLE = False


def accelerator_getattr(module, fallback_module):
    def __getattr__(name):
        if hasattr(fallback_module, name):
            attr = getattr(fallback_module, name)
            setattr(module, name, attr)
            return attr
        else:
            raise AttributeError(f'module {module} and {fallback_module} has no attribute {name}.')

    return __getattr__


# Backend installed by the last call; later calls without one reuse it.
_installed: tuple[types.ModuleType, str] | None = None


def _detect_backend() -> tuple[types.ModuleType, str]:
    """Detect the backend automatically, keeping the legacy NPU CUDA migration.

    Returns:
        tuple[types.ModuleType, str]: device module and process group backend.

    Raises:
        RuntimeError: If no supported accelerator is found.
    """
    try:
        import torch_npu  # noqa: F401

        # Bootstrap probes the backend before installing the accelerator proxy.
        npu_available = torch.npu.is_available()
    except ImportError:
        npu_available = False

    if npu_available:
        from torch_npu.contrib import transfer_to_npu  # noqa: F401

        return torch.npu, "hccl"
    if torch.cuda.is_available():
        return torch.cuda, "nccl"
    raise RuntimeError("No available accelerator (NPU/CUDA).")


def _explicit_backend(module: types.ModuleType) -> str:
    """Return the process group backend for an explicitly supplied device module.

    Args:
        module: torch.npu or torch.cuda.

    Returns:
        str: "hccl" for torch.npu, "nccl" for torch.cuda.

    Raises:
        ValueError: If the module is neither torch.npu nor torch.cuda.
    """
    if module is getattr(torch, "npu", None):
        return "hccl"
    if module is torch.cuda:
        return "nccl"
    raise ValueError("fallback_module must be torch.npu or torch.cuda")


def set_accelerator_compatible(fallback_module: types.ModuleType | None = None) -> str:
    """Set up ``torch.accelerator`` to delegate to the detected device backend.

    The first call without a backend detects NPU/CUDA and keeps the NPU
    CUDA-migration setup. Later bare calls reuse the installed backend.
    Passing an existing backend installs only the accelerator proxy and does
    not import transfer_to_npu.

    Args:
        fallback_module: torch.npu or torch.cuda for native backend
            integration; None reuses the installed backend or detects one
            for the first setup.

    This replaces torch.accelerator process-wide, does not update earlier
    imported aliases, and does not undo migration installed elsewhere.
    Call before the first component consumes the accelerator proxy. The backend
    installed by one call is reused by later calls without a backend argument,
    so Turbo's own Trainer and ParallelState keep an explicit choice instead of
    re-running automatic detection.

    Returns:
        str: The distributed backend name ("hccl" for NPU, "nccl" for CUDA).

    Raises:
        ValueError: If the explicit backend is not torch.npu or torch.cuda.
        RuntimeError: If automatic detection finds no supported accelerator.
    """
    global _installed
    if fallback_module is None:
        fallback_module, backend = _installed or _detect_backend()
    else:
        backend = _explicit_backend(fallback_module)

    accelerator_module = types.ModuleType('torch.accelerator')
    accelerator_module.__doc__ = f'Fallback accelerator module that delegates to {fallback_module}'
    # Keep stream/event operations on one backend and use its allocator APIs.
    # Generic accelerator C bindings can bypass torch_npu implementations.
    for attr in dir(torch.accelerator):
        if attr.startswith('__'):
            continue
        if hasattr(fallback_module, attr):
            setattr(accelerator_module, attr, getattr(fallback_module, attr))
        else:
            setattr(accelerator_module, attr, getattr(torch.accelerator, attr))

    # torch_npu uses its own allocator rather than PyTorch's DeviceAllocator.
    # Existing generic memory functions therefore also need backend delegation.
    if backend == "hccl":
        for name in (
            "empty_cache",
            "memory_allocated",
            "memory_reserved",
            "max_memory_allocated",
            "max_memory_reserved",
            "memory_stats",
            "reset_peak_memory_stats",
            "reset_accumulated_memory_stats",
        ):
            if hasattr(fallback_module, name):
                setattr(accelerator_module, name, getattr(fallback_module, name))

    accelerator_module.__getattr__ = accelerator_getattr(accelerator_module, fallback_module)
    torch.accelerator = accelerator_module
    sys.modules['torch.accelerator'] = accelerator_module
    _installed = (fallback_module, backend)

    return backend


def get_accelerator_name() -> str:
    """Return the installed accelerator name, or detect one before setup.

    After setup, keep the selected backend without probing availability again.
    Before setup, detect an accelerator by attempting to import ``torch_npu``:
    - If ``torch_npu`` is importable and ``torch.npu.is_available()``, returns ``"npu"``.
    - Otherwise, returns ``"cuda"`` when CUDA is available.

    Returns:
        str: ``"npu"`` for Huawei Ascend (via torch_npu), or ``"cuda"`` for NVIDIA GPU.
    """
    if _installed is not None:
        return "npu" if _installed[1] == "hccl" else "cuda"
    try:
        import torch_npu  # noqa: F401

        # Bootstrap exception: see set_accelerator_compatible.
        if torch.npu.is_available():
            return "npu"
    except ImportError:
        pass
    if torch.cuda.is_available():
        return "cuda"
    raise RuntimeError("No available accelerator (NPU/CUDA).")
