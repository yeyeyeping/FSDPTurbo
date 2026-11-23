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


IS_CANN_OPS_TRANSFORMER_AVAILABLE = False
try:
    from cann_ops_transformer import ops as _cann_ops

    IS_CANN_OPS_TRANSFORMER_AVAILABLE = hasattr(_cann_ops, "inplace_partial_rotary_mul")
except Exception:
    IS_CANN_OPS_TRANSFORMER_AVAILABLE = False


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


def set_accelerator_compatible() -> str:
    """Set up ``torch.accelerator`` to delegate to the detected device backend.

    Automatically detects the available accelerator in the following order:
    1. NPU (Huawei Ascend) — if ``torch_npu`` is importable and reports a device
    2. CUDA (NVIDIA GPU) — if ``torch.cuda.is_available()``

    Returns:
        str: The distributed backend name (``"hccl"`` for NPU, ``"nccl"`` for CUDA).

    Raises:
        RuntimeError: If no supported accelerator is found.
    """
    try:
        import torch_npu  # noqa: F401

        # Bootstrap exception: torch.accelerator is installed by this function,
        # so the backend availability must be probed directly here.
        npu_available = torch.npu.is_available()
    except ImportError:
        npu_available = False

    if npu_available:
        from torch_npu.contrib import transfer_to_npu  # noqa: F401

        fallback_module = torch.npu
        backend = "hccl"
    elif torch.cuda.is_available():
        fallback_module = torch.cuda
        backend = "nccl"
    else:
        raise RuntimeError("No available accelerator (NPU/CUDA).")

    accelerator_module = types.ModuleType('torch.accelerator')
    accelerator_module.__doc__ = f'Fallback accelerator module that delegates to {fallback_module}'
    # Bind fallback (torch.npu / torch.cuda) implementations first; torch.accelerator
    # attributes are only used when the fallback lacks them (e.g. current_accelerator).
    # Why: torch 2.9+ native torch.accelerator goes through torch._C._accelerator_*
    # C bindings that transfer_to_npu cannot patch; under torch_npu those paths
    # crash Event.record, silently no-op wait_event (unread data -> NaN) and trip
    # memory_allocated(). Pre-binding the fallback makes every call a direct
    # torch.npu call with zero overhead.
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

    return backend


def get_accelerator_name():
    """Return the name of the detected accelerator backend.

    Detects the available accelerator by attempting to import ``torch_npu``:
    - If ``torch_npu`` is importable and ``torch.npu.is_available()``, returns ``"npu"``.
    - Otherwise, returns ``"cuda"`` when CUDA is available.

    Returns:
        str: ``"npu"`` for Huawei Ascend (via torch_npu), or ``"cuda"`` for NVIDIA GPU.
    """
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
