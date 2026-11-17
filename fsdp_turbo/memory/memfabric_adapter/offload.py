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
"""High-level remote-offload backends used by feature code.

The backends own every remote-memory detail: persistent block allocation, async
copies, stream ordering, HBM endpoint registration (MR) and source-storage
lifetime. Feature code only schedules *when* data moves and *when* it is safe
to reclaim; it never touches GVAs, blocks, streams or MR tokens directly.
"""

from __future__ import annotations

from dataclasses import replace

import torch


class ActivationBackend:
    """Remote swap backend for saved activation tensors."""

    def __init__(self, store):
        self._store = store
        self._async = bool(store.is_async)
        self._d2h_stream = None
        self._h2d_stream = None
        self._blocks = {}
        self._storage_sizes = {}
        # Contiguous staging copies created for non-contiguous sources; kept
        # alive until the D2H copy drains.
        self._pending_sources = []

    def set_streams(self, d2h_stream, h2d_stream) -> None:
        self._d2h_stream = d2h_stream
        self._h2d_stream = h2d_stream
        if self._async:
            self._store.set_streams(d2h_stream, h2d_stream)

    def _block_for(self, key, nbytes: int):
        block = self._blocks.get(key)
        if block is None:
            block = self._store.alloc_block(nbytes)
            self._blocks[key] = block
        if nbytes > block.nbytes:
            raise RuntimeError(
                f"Activation swap block for key {key} was allocated with "
                f"{block.nbytes}B but the tensor now needs {nbytes}B; activation "
                "shapes must not grow between iterations."
            )
        if nbytes == block.nbytes:
            return block
        return replace(block, nbytes=nbytes)

    def offload(self, key, tensor) -> None:
        """Copy ``tensor`` into its persistent remote block (D2G)."""
        nbytes = tensor.numel() * tensor.element_size()
        block = self._block_for(key, nbytes)
        self._storage_sizes[key] = tensor.storage().size()
        if self._async:
            src = tensor
            if not src.is_contiguous():
                src = src.contiguous()
                self._pending_sources.append(src)
            self._store.submit_async_offload([src.data_ptr()], [block.gva], [nbytes])
        else:
            src = tensor if tensor.is_contiguous() else tensor.contiguous()
            stream = torch.accelerator.current_stream()
            stream.synchronize()
            self._store.offload_into(block, src, contiguous=False)
            stream.synchronize()

    def _reload_target(self, key, tensor, resize_storage: bool):
        nbytes = tensor.numel() * tensor.element_size()
        block = self._block_for(key, nbytes)
        if self._async and not tensor.is_contiguous():
            staging = torch.empty(tensor.numel(), dtype=tensor.dtype, device=tensor.device)
            return block, staging, staging.reshape(tensor.size())
        if resize_storage:
            storage_size = self._storage_sizes.get(key, tensor.numel())
            tensor.storage().resize_(storage_size)
        return block, tensor, tensor

    def _reload_sync(self, key, tensor, resize_storage: bool):
        stream = torch.accelerator.current_stream()
        stream.synchronize()
        block, target, result = self._reload_target(key, tensor, resize_storage)
        self._store.load_into(block, target, contiguous=True)
        stream.synchronize()
        return result

    def reload(self, key, tensor, resize_storage: bool = True):
        """Load ``key``'s remote block back into ``tensor`` (G2D).

        Returns the tensor autograd should use: ``tensor`` itself, or a
        contiguous staging tensor for non-contiguous views.
        """
        if not self._async:
            return self._reload_sync(key, tensor, resize_storage)
        block, target, result = self._reload_target(key, tensor, resize_storage)
        compute_stream = torch.accelerator.current_stream()
        backward_event = torch.accelerator.Event()
        backward_event.record()
        self._h2d_stream.wait_event(backward_event)
        self._store.load_into(block, target)
        compute_stream.wait_stream(self._h2d_stream)
        if target is not tensor:
            target.record_stream(self._h2d_stream)
        return result

    def prefetch_reload(self, key, tensor, resize_storage: bool = True):
        """Reload for a prefetch: does not block the compute stream."""
        if not self._async:
            return self._reload_sync(key, tensor, resize_storage)
        block, target, result = self._reload_target(key, tensor, resize_storage)
        self._d2h_stream.wait_stream(self._h2d_stream)
        backward_event = torch.accelerator.Event()
        backward_event.record()
        self._h2d_stream.wait_event(backward_event)
        self._store.load_into(block, target)
        target.record_stream(self._h2d_stream)
        return result

    def wait_loads_ready(self) -> None:
        """Order the current (compute) stream after every enqueued G2D load.

        A prefetched tensor is already ``DEVICE`` when its consumer runs, so no
        reload is issued then; this barrier is what makes the async G2D visible
        to the backward kernels.
        """
        if not self._async:
            return
        torch.accelerator.current_stream().wait_stream(self._h2d_stream)

    def drain_offloads(self) -> None:
        """Wait for in-flight offloads, release their endpoints and staging."""
        if not self._async:
            return
        if self._d2h_stream is not None:
            self._d2h_stream.synchronize()
        self._store.release_d2h_endpoints()
        self._pending_sources.clear()

    def drain_loads(self) -> None:
        """Wait for in-flight reloads and release their endpoints."""
        if not self._async:
            return
        if self._h2d_stream is not None:
            self._h2d_stream.synchronize()
        self._store.release_h2d_endpoints()

    def close(self) -> None:
        self._store.close()


class OptimizerStateBackend:
    """Remote swap backend for optimizer states."""

    def __init__(self, store):
        self._store = store
        self._async = bool(store.is_async)
        self._h2d_stream = None
        self._d2h_stream = None
        self._blocks = {}
        self._pending_sources = []
        # Set when source storage was freed early, so the next drain must still
        # release the in-flight endpoints.
        self._endpoints_pending = False

    def set_streams(self, h2d_stream, d2h_stream) -> None:
        self._h2d_stream = h2d_stream
        self._d2h_stream = d2h_stream
        if self._async:
            self._store.set_streams(d2h_stream, h2d_stream)

    def _block_for(self, param, key, nbytes: int):
        ident = (param, key)
        block = self._blocks.get(ident)
        if block is None:
            block = self._store.alloc_block(nbytes)
            self._blocks[ident] = block
        if nbytes > block.nbytes:
            raise RuntimeError(
                f"Optimizer state block for key {key!r} was allocated with "
                f"{block.nbytes}B but the tensor now needs {nbytes}B."
            )
        if nbytes == block.nbytes:
            return block
        return replace(block, nbytes=nbytes)

    def offload_states(self, pairs) -> None:
        """Offload ``[(param, key, tensor)]`` states to remote memory (D2G)."""
        blocks, tensors = [], []
        for param, key, tensor in pairs:
            nbytes = tensor.numel() * tensor.element_size()
            blocks.append(self._block_for(param, key, nbytes))
            tensors.append(tensor)
        if not blocks:
            return
        self._store.offload_batch_into(blocks, tensors)
        if self._async:
            self._pending_sources.extend(tensors)
        else:
            for tensor in tensors:
                tensor.storage().resize_(0)

    def load_states(self, pairs) -> int:
        """Load ``[(param, key, tensor)]`` from remote memory (G2D).

        The device storage is restored before the batch copy is submitted.
        Returns the number of states enqueued.
        """
        blocks, tensors = [], []
        for param, key, tensor in pairs:
            block = self._blocks.get((param, key))
            if block is None:
                raise RuntimeError(f"Swap optimizer: no remote block for state {key!r} of a swapped param.")
            nbytes = tensor.numel() * tensor.element_size()
            if nbytes > block.nbytes:
                raise RuntimeError(
                    f"Optimizer state block for key {key!r} was allocated with "
                    f"{block.nbytes}B but the tensor now needs {nbytes}B."
                )
            if nbytes != block.nbytes:
                block = replace(block, nbytes=nbytes)
            tensor.storage().resize_(tensor.numel())
            blocks.append(block)
            tensors.append(tensor)
        if not blocks:
            return 0
        self._store.load_batch_into(blocks, tensors)
        return len(blocks)

    def drain_offloads(self) -> None:
        """Drain in-flight D2G copies, release their endpoints, free sources."""
        if not self._async:
            return
        if not self._pending_sources and not self._endpoints_pending:
            return
        self._d2h_stream.synchronize()
        self._store.release_d2h_endpoints()
        for tensor in self._pending_sources:
            tensor.storage().resize_(0)
        self._pending_sources.clear()
        self._endpoints_pending = False

    def release_offload_sources(self) -> None:
        """Free source storage before the copy drains; endpoints release later."""
        if not self._async or not self._pending_sources:
            return
        for tensor in self._pending_sources:
            tensor.record_stream(self._d2h_stream)
            tensor.storage().resize_(0)
        self._pending_sources.clear()
        self._endpoints_pending = True

    def drain_loads(self) -> None:
        """Wait for in-flight G2D copies and release their endpoints."""
        if not self._async:
            return
        self._h2d_stream.synchronize()
        self._store.release_h2d_endpoints()

    def close(self) -> None:
        self._store.close()


def get_activation_backend():
    """Return the activation offload backend, or raise if the pool is disabled."""
    from fsdp_turbo.memory.memfabric_adapter.window_owner import get_window_owner

    owner = get_window_owner()
    if owner is None:
        raise RuntimeError(
            "swap_backend='bigmemory' but the dram_pool window owner was never "
            "initialized; trainer.setup() must call init_window_owner() (bigmemory "
            "enabled) before the model is wrapped."
        )
    return ActivationBackend(owner.get_region_store("activation"))


def get_optimizer_backend():
    """Return the optimizer offload backend, or raise if the pool is disabled."""
    from fsdp_turbo.memory.memfabric_adapter.window_owner import get_window_owner

    owner = get_window_owner()
    if owner is None:
        raise RuntimeError(
            "optimizer backend='bigmemory' but the dram_pool window owner was "
            "never initialized; trainer.setup() must call init_window_owner() "
            "before build_optimizer()."
        )
    return OptimizerStateBackend(owner.get_region_store("optimizer"))
