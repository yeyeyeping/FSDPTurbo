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
"""memfabric ralloc remote memory pool SDK (alloc/copy/release wrapper)."""

from __future__ import annotations

import logging
import threading
import time

from fsdp_turbo.memory.memfabric_adapter.offload import (
    ActivationBackend,
    OptimizerStateBackend,
    get_activation_backend,
    get_optimizer_backend,
)
from fsdp_turbo.memory.memfabric_adapter.window_owner import (
    DramWindowPool,
    init_window_owner,
    get_window_owner,
)

logger = logging.getLogger(__name__)

# All allocation sizes must be 2M aligned (smem_ralloc_def.h::SMEM_RALLOC_SIZE_ALIGNMENT)
RALLOC_SIZE_ALIGNMENT = 2 * 1024 * 1024

# Process-level ralloc environment (initialize must happen once globally)
_memfabric = None
_env_lock = threading.Lock()
_env_refcount = 0


def _import_memfabric():
    global _memfabric
    if _memfabric is None:
        try:
            from memfabric_hybrid import ralloc

            _memfabric = ralloc
        except ImportError:
            raise ImportError("memfabric_hybrid is not installed; cannot use the bigmemory backend.") from None
    return _memfabric


def _align2m(size: int) -> int:
    """Round up to the 2M boundary (ralloc alignment requirement)."""
    size = int(size)
    return (size + RALLOC_SIZE_ALIGNMENT - 1) // RALLOC_SIZE_ALIGNMENT * RALLOC_SIZE_ALIGNMENT


class RallocPool:
    """Remote memory pool handle (ralloc create / extend / copy / register)."""

    def __init__(
        self,
        store_url: str,
        world_size: int,
        device_id: int,
        data_op_type: str = "HOST_RDMA",
        nic: str = "",
        rpc_port_base: int = 11100,
        max_dram_size: int = 0,
        max_hbm_size: int = 0,
        enable_56bits_gva: bool = False,
        pool_id: int = 0,
        extend_timeout: float = 300.0,
        extend_retry: float = 5.0,
        register_buffers: bool = True,
        batch_copy: bool = True,
        async_copy: bool = True,
    ):
        self._store_url = store_url
        self._world_size = int(world_size)
        self._device_id = int(device_id)
        self._data_op_type = data_op_type
        self._nic = nic
        self._rpc_port_base = int(rpc_port_base)
        self._max_dram_size = _align2m(max_dram_size)
        self._max_hbm_size = _align2m(max_hbm_size)
        self._enable_56bits_gva = enable_56bits_gva
        self._pool_id = int(pool_id)
        self._extend_timeout = float(extend_timeout)
        self._extend_retry = float(extend_retry)
        self._register_buffers = bool(register_buffers)
        self._batch_copy = bool(batch_copy)
        self._async_copy = bool(async_copy)

        self._ralloc = _import_memfabric()
        self._handle = None
        self._closed = False
        # MR table is per-pool and keyed by HBM address, so refcount it here.
        from fsdp_turbo.memory.memfabric_adapter.remote_store import _MrRegistry

        self._mr_registry = _MrRegistry()

        self._ensure_env()
        self._create()

    def _ensure_env(self):
        global _env_refcount
        ralloc = self._ralloc
        with _env_lock:
            if _env_refcount > 0:
                _env_refcount += 1
                return
            import memfabric_hybrid as mf

            if mf.initialize() != 0:
                raise RuntimeError("mf.initialize failed (top-level smem init).")
            cfg = ralloc.RallocConfig()
            cfg.auto_ranking = True
            cfg.role = ralloc.RallocRole.NEAR
            cfg.start_store = False
            cfg.dynamic_world_size = True
            cfg.rpc_port_base = self._rpc_port_base
            if self._data_op_type == "DEVICE_RDMA" and self._nic:
                cfg.set_nic(self._nic)
            if ralloc.initialize(self._store_url, self._world_size, self._device_id, cfg) != 0:
                raise RuntimeError("ralloc.initialize failed; check store_url/world_size/rank consistency.")
            _env_refcount = 1

    def _release_env(self):
        global _env_refcount
        with _env_lock:
            _env_refcount = max(0, _env_refcount - 1)
            if _env_refcount > 0:
                return
            try:
                self._ralloc.uninitialize(0)
            except Exception as exc:  # pragma: no cover - teardown guard
                logger.warning("ralloc.uninitialize failed: %s", exc)
            import memfabric_hybrid as mf

            try:
                mf.uninitialize()
            except Exception as exc:  # pragma: no cover
                logger.warning("mf.uninitialize failed: %s", exc)

    def _create(self):
        ralloc = self._ralloc
        op = self._data_op_type
        try:
            data_op = ralloc.RallocDataOpType[op]
        except Exception:
            data_op = getattr(ralloc.RallocDataOpType, op)
        # async device_copy* needs a pool created with DEVICE_RDMA | DEVICE_SCHEDULE.
        if self._async_copy and data_op == ralloc.RallocDataOpType.DEVICE_RDMA:
            data_op = data_op | ralloc.RallocDataOpType.DEVICE_SCHEDULE
        self._handle = ralloc.create(
            id=self._pool_id,
            max_dram_size=self._max_dram_size,
            max_hbm_size=self._max_hbm_size,
            data_op_type=data_op,
            enable_56bits_gva=self._enable_56bits_gva,
        )

    def allocate(self, size: int) -> int:
        """Allocate a 2M-rounded remote block, returning its gva."""
        if self._handle is None:
            raise RuntimeError("RallocPool is closed; cannot allocate.")
        if size <= 0:
            raise ValueError(f"allocate: size must be > 0, got {size}.")
        sized = _align2m(size)
        deadline = time.time() + self._extend_timeout
        while True:
            ret, info = self._handle.extend_remote_mem(self._ralloc.RallocMemType.HOST, sized)
            gva = info.get("gva") if info else None
            if ret == 0 and gva:
                return int(gva)

            if time.time() > deadline:
                raise RuntimeError(
                    f"no FAR candidate within {self._extend_timeout}s for {sized}B: ret={ret} "
                    f"info={info} ({self._last_err()})."
                )
            time.sleep(self._extend_retry)

    def copy(self, src, dst, size: int):
        """Copy ``size`` bytes; direction is inferred from the addresses."""
        if self._handle is None:
            raise RuntimeError("RallocPool is closed; cannot copy.")
        src_ptr = self._as_addr(src)
        dst_ptr = self._as_addr(dst)
        ret = self._handle.copy_data(src_ptr, dst_ptr, int(size), 0)
        if ret != 0:
            raise RuntimeError(f"copy_data failed ret={ret} ({self._last_err()}) size={size}.")

    def copy_batch(self, src_addrs, dst_addrs, sizes):
        """Batch copy aggregating multiple copies in one call."""
        if self._handle is None:
            raise RuntimeError("RallocPool is closed; cannot copy_batch.")
        ret = self._handle.copy_data_batch(
            [self._as_addr(a) for a in src_addrs],
            [self._as_addr(a) for a in dst_addrs],
            [int(s) for s in sizes],
            len(sizes),
            0,
        )
        if ret != 0:
            raise RuntimeError(
                f"copy_data_batch failed ret={ret} ({self._last_err()}) count={len(sizes)} sizes={list(sizes)}."
            )

    def device_copy(self, src, dst, size: int, stream=0):
        """Async device-scheduled single-block copy; enqueued on ``stream``, not synchronized."""
        if self._handle is None:
            raise RuntimeError("RallocPool is closed; cannot device_copy.")
        src_ptr = self._as_addr(src)
        dst_ptr = self._as_addr(dst)
        ret = self._handle.device_copy(src_ptr, dst_ptr, int(size), int(stream))
        if ret != 0:
            raise RuntimeError(f"device_copy failed ret={ret} ({self._last_err()}) size={size}.")
        return ret

    def device_copy_batch(self, src_addrs, dst_addrs, sizes, stream=0):
        """Async device-scheduled batch copy; enqueued on ``stream``, not synchronized."""
        if self._handle is None:
            raise RuntimeError("RallocPool is closed; cannot device_copy_batch.")
        ret = self._handle.device_copy_batch(
            [self._as_addr(a) for a in src_addrs],
            [self._as_addr(a) for a in dst_addrs],
            [int(s) for s in sizes],
            int(stream),
        )
        if ret != 0:
            raise RuntimeError(
                f"device_copy_batch failed ret={ret} ({self._last_err()}) count={len(sizes)} sizes={list(sizes)}."
            )
        return ret

    def mr_acquire(self, addr, gva, nbytes, direction: str):
        """Acquire one refcounted HBM-endpoint registration."""
        return self._mr_registry.acquire(self, addr, gva, nbytes, direction)

    def mr_release(self, token) -> None:
        """Release one registration token; unregisters at refcount zero."""
        self._mr_registry.release(self, token)

    def register(self, addr, size: int):
        """Register local memory as a copy source/target (required for zero-copy RDMA)."""
        if self._handle is None:
            raise RuntimeError("RallocPool is closed; cannot register.")
        ret = self._handle.register(self._as_addr(addr), int(size))
        if ret != 0:
            raise RuntimeError(f"register failed ret={ret} ({self._last_err()}) size={size}.")
        return ret

    def wait(self):
        """Wait for all submitted async copies to finish."""
        if self._handle is None:
            return
        self._handle.wait()

    def unregister(self, addr):
        """Unregister registered local memory."""
        if self._handle is None:
            return None
        ret = self._handle.unregister(self._as_addr(addr))
        if ret != 0:
            raise RuntimeError(f"unregister failed ret={ret} ({self._last_err()}).")
        return ret

    def release(self):
        """Release the whole remote pool and return all remote blocks."""
        if self._closed:
            return
        self._closed = True
        registry = getattr(self, "_mr_registry", None)
        if registry is not None and len(registry):
            logger.warning(
                "RallocPool.release: %d HBM address(es) still hold live MR tokens",
                len(registry),
            )
        try:
            if self._handle is not None:
                try:
                    self._handle.destroy()
                finally:
                    self._handle = None
        finally:
            self._release_env()

    def _last_err(self) -> str:
        """Query and clear the underlying smem last-error message."""
        # Accessor lives on the top-level memfabric_hybrid module, not ralloc.
        for mod in (__import__("memfabric_hybrid", fromlist=["x"]), self._ralloc):
            getter = getattr(mod, "get_and_clear_last_err_msg", None)
            if getter is not None:
                try:
                    return str(getter())
                except Exception as exc:  # pragma: no cover
                    logger.debug("get_and_clear_last_err_msg failed: %s", exc)
        return ""

    def _as_addr(self, obj):
        if isinstance(obj, int):
            return obj
        if hasattr(obj, "data_ptr"):
            return int(obj.data_ptr())
        raise TypeError(f"cannot interpret {type(obj)} as an address.")


__all__ = [
    "RallocPool",
    "RALLOC_SIZE_ALIGNMENT",
    "DramWindowPool",
    "init_window_owner",
    "get_window_owner",
    "ActivationBackend",
    "OptimizerStateBackend",
    "get_activation_backend",
    "get_optimizer_backend",
]
