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
"""Shared single-pool remote DRAM window owner; slices per-business sub-windows."""

from __future__ import annotations

import logging
import os
import threading

from dataclasses import replace

from fsdp_turbo.memory.memfabric_adapter.remote_store import RemoteStore

logger = logging.getLogger(__name__)

_owner = None
_owner_lock = threading.Lock()


def _local_world_size() -> int:
    try:
        return int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    except ValueError:
        return 1


def _resolve_device_id(dram_pool_cfg):
    """Bind the singleton pool to the process-local NPU id (LOCAL_RANK)."""
    if dram_pool_cfg.device_id != 0:
        return dram_pool_cfg
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if local_rank == 0:
        return dram_pool_cfg
    return replace(dram_pool_cfg, device_id=local_rank)


class DramWindowPool:
    """Single-pool remote window; slices per business on demand."""

    def __init__(self, dram_pool_cfg, local_world_size: int):
        cfg = _resolve_device_id(dram_pool_cfg)
        local_world_size = int(local_world_size)
        self._regions = cfg.region_offsets(local_world_size)
        # Per-rank extend must not exceed the per-contributor capacity.
        self._window_size = cfg.total_alloc_size // local_world_size
        if cfg.max_dram_size > 0 and self._window_size > cfg.max_dram_size:
            raise ValueError(
                f"per-rank extend {self._window_size}B (= total_alloc_size "
                f"{cfg.total_alloc_size}B // local_world_size {local_world_size}) "
                f"exceeds max_dram_size {cfg.max_dram_size}B (per-contributor capacity)."
            )
        self._register_buffers = cfg.register_buffers
        self._batch_copy = cfg.batch_copy
        self._async_copy = cfg.async_copy
        self._pool = cfg.make_pool(pool_id=0)
        self._window_base = self._pool.allocate(self._window_size)
        logger.info(
            "bigmemory: rank window reserved base=0x%x size=%dB (%d inner regions); used_by_regions=%dB spare=%dB.",
            self._window_base,
            self._window_size,
            len(self._regions),
            sum(sz for _, sz in self._regions.values()),
            self._window_size - sum(sz for _, sz in self._regions.values()),
        )
        self._stores: dict = {}

    def get_region_store(self, name: str) -> RemoteStore:
        """Return a sub-window :class:`RemoteStore` for a business region."""
        if name not in self._regions:
            raise KeyError(f"dram_pool.region.{name!r} is not configured; add it to enable this business' sub-window.")
        if name in self._stores:
            return self._stores[name]
        offset, per_rank = self._regions[name]
        store = RemoteStore(
            self._pool,
            register_buffers=self._register_buffers,
            batch_copy=self._batch_copy,
            async_copy=self._async_copy,
            owns_pool=False,
        )
        store.set_window(self._window_base + offset, per_rank)
        self._stores[name] = store
        return store

    def close(self) -> None:
        """Release all sub-stores and the shared pool exactly once."""
        for store in self._stores.values():
            store.close()
        self._stores.clear()
        self._pool.release()


def init_window_owner(dram_pool_cfg) -> "DramWindowPool":
    """Create (or fetch) the module-level singleton window owner, or None if disabled."""
    global _owner
    if dram_pool_cfg is None or not dram_pool_cfg.enabled or dram_pool_cfg.backend != "bigmemory":
        return None
    with _owner_lock:
        if _owner is None:
            _owner = DramWindowPool(dram_pool_cfg, _local_world_size())
        return _owner


def get_window_owner() -> "DramWindowPool":
    """Return the singleton owner, or ``None`` if not yet initialized."""
    return _owner
