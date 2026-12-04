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
"""Centralized environment access used by distributed startup and feature flags."""

import os

import torch.distributed as dist

_TRUE = frozenset({"1", "true", "yes", "on"})

SKIP_MOE_PAD_TOKENS = os.environ.get("SKIP_MOE_PAD_TOKENS", "0") == "1"


def get_local_rank() -> int:
    """Return torchrun's local rank, or -1 outside a distributed launcher."""
    return int(os.environ.get("LOCAL_RANK", "-1"))


def get_world_size() -> int:
    """Return the default group's size or the launcher's WORLD_SIZE (default one) before initialization."""
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size()
    return int(os.environ.get("WORLD_SIZE", "1"))


def sparse_flash_mla_validation_enabled() -> bool:
    """Enable expensive sparse-attention mask/index checks only when explicitly set to 1."""
    return os.environ.get("FSDP_TURBO_VALIDATE_SPARSE_FLASH_MLA", "0") == "1"


def env_flag(name: str, default: bool = False) -> bool:
    """Read a boolean flag; ``1``/``true``/``yes``/``on`` (any case) are true.

    Unset variables keep ``default``. Any other value is false, which lets a
    caller disable a switch without deleting it from a launch script.
    """
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in _TRUE


__all__ = ["env_flag", "get_local_rank", "get_world_size", "sparse_flash_mla_validation_enabled"]
