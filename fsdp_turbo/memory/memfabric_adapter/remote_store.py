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
"""Fixed-window remote DRAM offload/load wrapper: alloc / copy / destroy."""

from __future__ import annotations

import itertools
import logging
import threading
from dataclasses import dataclass

import torch

logger = logging.getLogger(__name__)


@dataclass
class RemoteBlock:
    """Metadata for one block on remote DRAM (raw address + size)."""

    gva: int
    nbytes: int
    store: "RemoteStore" = None


@dataclass
class RegToken:
    """One logical HBM-endpoint registration; ``seq`` disambiguates repeated (addr, gva) pairs."""

    addr: int
    gva: int
    nbytes: int
    direction: str
    seq: int


class _MrRegistry:
    """Pool-wide refcounted user-MR registry; unregister only when the last token is gone."""

    def __init__(self):
        self._lock = threading.RLock()
        self._by_addr: dict = {}
        self._seq = itertools.count()

    def acquire(self, pool, addr, gva, nbytes, direction: str) -> RegToken:
        addr = int(addr)
        gva = int(gva)
        nbytes = int(nbytes)
        if nbytes <= 0:
            raise ValueError(f"MR registry: nbytes must be > 0, got {nbytes}.")
        with self._lock:
            ent = self._by_addr.get(addr)
            if ent is None:
                pool.register(addr, nbytes)
                ent = {"registered": nbytes, "tokens": {}}
                self._by_addr[addr] = ent
            elif nbytes > ent["registered"]:
                # Larger copy reuses this block; previous copies have drained,
                # so growing the MR cannot strand a live copy.
                pool.unregister(addr)
                try:
                    pool.register(addr, nbytes)
                except Exception:
                    del self._by_addr[addr]
                    raise
                ent["registered"] = nbytes
            token = RegToken(addr, gva, nbytes, direction, next(self._seq))
            ent["tokens"][token.seq] = nbytes
            return token

    def release(self, pool, token: RegToken) -> None:
        with self._lock:
            ent = self._by_addr.get(token.addr)
            if ent is None or token.seq not in ent["tokens"]:
                raise RuntimeError(
                    "MR registry: release of unknown/stale token "
                    f"(addr=0x{token.addr:x}, gva=0x{token.gva:x}, seq={token.seq}); "
                    "double release or cross-store mix-up."
                )
            del ent["tokens"][token.seq]
            if ent["tokens"]:
                return
            del self._by_addr[token.addr]
            try:
                pool.unregister(token.addr)
            except Exception as exc:
                logger.warning("MR registry: unregister(0x%x) failed: %s", token.addr, exc)

    def __len__(self) -> int:
        with self._lock:
            return len(self._by_addr)


class RemoteStore:
    """Remote DRAM store: alloc / copy / destroy in fixed-window mode."""

    def __init__(
        self,
        pool,
        register_buffers: bool = True,
        batch_copy: bool = True,
        async_copy: bool = False,
        owns_pool: bool = True,
    ):
        self._pool = pool
        self._register_buffers = bool(register_buffers)
        self._batch_copy = bool(batch_copy)
        self._is_async = bool(async_copy)
        # Async copies are only enqueued, so endpoints stay registered (and their
        # storage alive) until the caller confirms the stream has drained.
        self._d2h_stream = None
        self._h2d_stream = None
        self._d2h_registered = {}
        self._h2d_registered = {}
        self._owns_pool = bool(owns_pool)
        self._window_base: int = 0
        self._window_size: int = 0
        self._window_cursor: int = 0

    def destroy(self, block: RemoteBlock) -> None:
        if block.store is not self:
            return
        block.store = None

    def close(self) -> None:
        """Release this store's window (and the pool, if owned)."""
        self._window_base = 0
        self._window_size = 0
        self._window_cursor = 0
        if self._is_async and (self._d2h_registered or self._h2d_registered):
            # Final teardown release of any endpoints still registered.
            self._release_tokens(self._d2h_registered)
            self._release_tokens(self._h2d_registered)
        if self._owns_pool:
            self._pool.release()

    @property
    def pool(self):
        """Underlying RallocPool handle."""
        return self._pool

    def copy(self, src, dst, size: int):
        """Single-block copy (direction inferred from addresses)."""
        return self._pool.copy(src, dst, size)

    def copy_batch(self, src_addrs, dst_addrs, sizes):
        """Batch copy aggregating multiple blocks in one call."""
        return self._pool.copy_batch(src_addrs, dst_addrs, sizes)

    def register(self, addr, size: int):
        """Raw passthrough; use the refcounted paths, or another business' endpoint may be stranded."""
        return self._pool.register(addr, size)

    def unregister(self, addr):
        """Raw passthrough; see :meth:`register`."""
        return self._pool.unregister(addr)

    @staticmethod
    def _make_block(gva: int, nbytes: int, store=None) -> "RemoteBlock":
        return RemoteBlock(gva=gva, nbytes=nbytes, store=store)

    def init_window(self, nbytes: int) -> None:
        """Reserve a contiguous remote window and switch to bump allocation."""
        if nbytes <= 0:
            raise ValueError("init_window: nbytes must be > 0")
        if self._window_size > 0:
            raise RuntimeError("init_window called twice; a pre-reserved window is already active.")
        self._window_base = self._pool.allocate(nbytes)
        self._window_size = nbytes
        self._window_cursor = 0

    def set_window(self, base: int, nbytes: int) -> None:
        """Point this store at an already-reserved sub-window and enable bump allocation."""
        if nbytes < 0:
            raise ValueError("set_window: nbytes must be >= 0")
        if self._window_size > 0:
            raise RuntimeError("set_window called twice; a pre-reserved window is already active.")
        self._window_base = int(base)
        self._window_size = int(nbytes)
        self._window_cursor = 0

    @property
    def windowed(self) -> bool:
        return self._window_size > 0

    def _alloc_from_window(self, nbytes: int) -> int:
        # Only the window allocate is 2M aligned; sub-blocks are packed tightly.
        offset = self._window_cursor
        if offset + nbytes > self._window_size:
            raise RuntimeError(
                f"RemoteStore window exhausted: need {nbytes}B at offset {offset} "
                f"of {self._window_size}B. Increase dram_pool.region.<name>.size "
                f"or reduce the business' footprint."
            )
        self._window_cursor = offset + nbytes
        return self._window_base + offset

    def alloc_block(self, nbytes: int) -> RemoteBlock:
        """Reserve a remote block of ``nbytes``, reusable across offload/load passes."""
        if nbytes <= 0:
            raise ValueError("alloc_block: nbytes must be > 0")
        if not self.windowed:
            raise RuntimeError("RemoteStore is windowed-only: call init_window() before alloc_block().")
        gva = self._alloc_from_window(nbytes)
        return self._make_block(gva, nbytes, store=self)

    def offload_into(self, block: RemoteBlock, tensor, contiguous: bool = False) -> None:
        """Copy ``tensor`` (device/HBM) into ``block``'s remote GVA (D2G)."""
        nbytes = tensor.numel() * tensor.element_size()
        if nbytes > block.nbytes:
            raise ValueError(f"offload_into: tensor {nbytes}B exceeds block capacity {block.nbytes}B.")
        if contiguous:
            tensor = tensor.contiguous()
        if self._is_async:
            self.submit_async_offload([tensor.data_ptr()], [block.gva], [nbytes])
        else:
            self._put(tensor, block.gva, nbytes)

    def load_into(self, block: RemoteBlock, tensor, contiguous: bool = False) -> None:
        """Copy ``block``'s remote GVA into the existing ``tensor`` (G2D)."""
        elem_size = tensor.element_size()
        if tensor.numel() * elem_size < block.nbytes:
            raise ValueError(f"load_into: tensor {tensor.numel() * elem_size}B is smaller than block {block.nbytes}B.")
        if contiguous:
            buf = torch.empty(block.nbytes // elem_size, dtype=tensor.dtype, device=tensor.device)
            self._get(block.gva, buf, block.nbytes)
            tensor.copy_(buf.reshape(tensor.shape))
        elif self._is_async:
            self.submit_async_load([block.gva], [tensor.data_ptr()], [block.nbytes])
        else:
            self._get(block.gva, tensor, block.nbytes)

    def offload_batch_into(self, blocks, tensors) -> None:
        """Batch copy ``tensors`` into their corresponding blocks (aggregated D2G)."""
        blocks = list(blocks)
        tensors = list(tensors)
        gva_list = []
        nbytes_list = []
        for b, t in zip(blocks, tensors):
            n = t.numel() * t.element_size()
            if n > b.nbytes:
                raise ValueError(f"offload_batch_into: tensor {n}B exceeds block capacity {b.nbytes}B.")
            gva_list.append(b.gva)
            nbytes_list.append(n)
        if self._is_async:
            self.submit_async_offload([t.data_ptr() for t in tensors], gva_list, nbytes_list)
        else:
            self._put_batch(tensors, gva_list, nbytes_list)

    def load_batch_into(self, blocks, tensors) -> None:
        """Batch copy blocks into the corresponding tensors (aggregated G2D)."""
        blocks = list(blocks)
        tensors = list(tensors)
        gva_list = []
        nbytes_list = []
        for b, t in zip(blocks, tensors):
            n = t.numel() * t.element_size()
            if n < b.nbytes:
                raise ValueError(f"load_batch_into: tensor {n}B is smaller than block {b.nbytes}B.")
            gva_list.append(b.gva)
            nbytes_list.append(b.nbytes)
        if self._is_async:
            self.submit_async_load(gva_list, [t.data_ptr() for t in tensors], nbytes_list)
        else:
            self._get_batch(gva_list, tensors, nbytes_list)

    @property
    def is_async(self) -> bool:
        """True when the backing pool was created for async device_copy* (async_copy=True)."""
        return self._is_async

    def set_streams(self, d2h_stream, h2d_stream) -> None:
        """Bind the streams async copies run on (async mode only)."""
        self._d2h_stream = d2h_stream
        self._h2d_stream = h2d_stream

    def _register(self, addr, gva, nbytes, direction: str) -> RegToken:
        """Register ``addr`` for one copy; reuse the MR only if it covers ``nbytes``."""
        own = self._d2h_registered if direction == "d2h" else self._h2d_registered
        other = self._h2d_registered if direction == "d2h" else self._d2h_registered

        token = own.get(addr)
        if token is not None:
            if nbytes <= token.nbytes:
                return token
            # Larger copy at same address: release so mr_acquire re-registers a bigger MR.
            del own[addr]
            self._pool.mr_release(token)
        else:
            token = other.pop(addr, None)
            if token is not None:
                if nbytes <= token.nbytes:
                    token.direction = direction
                    token.gva = int(gva)
                    own[addr] = token
                    return token
                # Direction change to a larger copy: the MR is too small.
                self._pool.mr_release(token)
        token = self._pool.mr_acquire(addr, gva, nbytes, direction)
        own[addr] = token
        return token

    def release_d2h_endpoints(self) -> None:
        """Release every D2G offload-source token (async path)."""
        self._release_tokens(self._d2h_registered)

    def release_h2d_endpoints(self) -> None:
        """Release every G2D load-destination token (async path)."""
        self._release_tokens(self._h2d_registered)

    def _release_tokens(self, regs) -> None:
        for token in regs.values():
            self._pool.mr_release(token)
        regs.clear()

    def submit_async_offload(self, device_addrs, gva_addrs, nbytes_list) -> None:
        """Enqueue an async D2G (offload) batch on the D2H stream."""
        # Source state was produced on the compute stream; avoid reading stale data.
        self._d2h_stream.wait_stream(torch.accelerator.current_stream())
        for addr, gva, n in zip(device_addrs, gva_addrs, nbytes_list):
            self._register(addr, gva, n, "d2h")
        self._pool.device_copy_batch(device_addrs, gva_addrs, nbytes_list, self._d2h_stream.npu_stream)

    def submit_async_load(self, gva_addrs, device_addrs, nbytes_list) -> None:
        """Enqueue an async G2D (load) batch on the H2D stream."""
        for gva, addr, n in zip(gva_addrs, device_addrs, nbytes_list):
            self._register(addr, gva, n, "h2d")
        self._pool.device_copy_batch(gva_addrs, device_addrs, nbytes_list, self._h2d_stream.npu_stream)

    def _put(self, tensor, gva: int, nbytes: int):
        token = None
        if self._register_buffers:
            token = self._pool.mr_acquire(int(tensor.data_ptr()), gva, nbytes, "d2h")
        try:
            self._pool.copy(tensor, gva, nbytes)
        finally:
            if token is not None:
                self._pool.mr_release(token)

    def _put_batch(self, tensors, gva_list, nbytes_list):
        if self._batch_copy:
            tokens = []
            if self._register_buffers:
                for t, g, n in zip(tensors, gva_list, nbytes_list):
                    tokens.append(self._pool.mr_acquire(int(t.data_ptr()), g, n, "d2h"))
            try:
                self._pool.copy_batch(tensors, gva_list, nbytes_list)
            finally:
                for token in tokens:
                    self._pool.mr_release(token)
        else:
            for t, g, n in zip(tensors, gva_list, nbytes_list):
                self._put(t, g, n)

    def _get(self, gva: int, out, nbytes: int):
        token = None
        if self._register_buffers:
            token = self._pool.mr_acquire(int(out.data_ptr()), gva, nbytes, "h2d")
        try:
            self._pool.copy(gva, out, nbytes)
        finally:
            if token is not None:
                self._pool.mr_release(token)

    def _get_batch(self, gva_list, outs, nbytes_list):
        if self._batch_copy:
            tokens = []
            if self._register_buffers:
                for o, g, n in zip(outs, gva_list, nbytes_list):
                    tokens.append(self._pool.mr_acquire(int(o.data_ptr()), g, n, "h2d"))
            try:
                self._pool.copy_batch(gva_list, outs, nbytes_list)
            finally:
                for token in tokens:
                    self._pool.mr_release(token)
        else:
            for g, o, n in zip(gva_list, outs, nbytes_list):
                self._get(g, o, n)
