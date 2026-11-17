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
"""DRAM pool configuration; no memfabric import so it parses without memfabric_hybrid."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, Literal

logger = logging.getLogger(__name__)

# ralloc sizes must be 2M aligned, same as the hybm large page.
RALLOC_SIZE_ALIGNMENT = 2 * 1024 * 1024

SUPPORTED_DATA_OP_TYPES = ("HOST_RDMA", "HOST_TCP", "HOST_URMA", "HOST_SHM", "SDMA", "DEVICE_RDMA")

# DEVICE_SCHEDULE (async device_copy*) requires a nonzero HBM meta window.
ASYNC_DEFAULT_HBM_SIZE = 1 << 30

SUPPORTED_REGIONS = ("activation", "optimizer")


@dataclass
class DramRegionConfig:
    """One business' sub-window layout inside a rank's reserved window."""

    size: int = 0  # total bytes for this business across all ranks (2M aligned)


@dataclass
class DramPoolConfig:
    """Remote DRAM pool (ralloc) connection detail; one pool per process, shared by all businesses."""

    enabled: bool = False
    backend: Literal["bigmemory", "local"] = "local"  # "local" = fallback to pin_memory

    store_url: str = ""  # control-plane address tcp://ip:port, same as FAR daemon
    world_size: int = 1  # declared window capacity; members join dynamically (match daemon --world)
    device_id: int = 0  # 0=auto: owner uses LOCAL_RANK; else explicit logical device (HYBM needs a real card id)
    rpc_port_base: int = 11100  # control-plane rpc port base (port = base + rank_id)

    # Per-contributor capacity, passed verbatim to ralloc.create; each rank
    # extends only total_alloc_size // local_world_size, which must not exceed this.
    max_dram_size: int = 0  # single-contributor DRAM capacity (bytes, 2M aligned)
    max_hbm_size: int = 0  # HBM window (0 = none)
    # World-total bytes to reserve; each rank extends total_alloc_size //
    # local_world_size up front and lays region sub-windows inside it.
    total_alloc_size: int = 0  # world-total bytes to extend (2M aligned)
    region: Dict[str, DramRegionConfig] = field(default_factory=dict)
    data_op_type: str = "HOST_RDMA"  # HOST_RDMA / DEVICE_RDMA (A2) / HOST_URMA (A5) ...
    enable_56bits_gva: bool = False  # must be true when total address space >32TB
    nic: str = ""  # device NIC port for DEVICE_RDMA, tcp://ip:port

    extend_timeout: float = 300.0  # overall timeout for remote block allocation (s)
    extend_retry: float = 5.0  # retry interval after a failed allocation (s)

    register_buffers: bool = True  # pre-register local buffers with ralloc before copying
    batch_copy: bool = True  # aggregate batch copies via copy_data_batch/device_copy_batch
    async_copy: bool = True  # True = async device_copy* on streams; False = sync copy_data*

    def make_pool(self, pool_id: int):
        """Construct a :class:`RallocPool` SDK handle from this config."""
        from fsdp_turbo.memory.memfabric_adapter import RallocPool

        max_hbm_size = self.max_hbm_size
        if max_hbm_size <= 0 and self.async_copy and self.data_op_type == "DEVICE_RDMA":
            # DEVICE_SCHEDULE (async copy) needs a nonzero HBM meta window.
            max_hbm_size = ASYNC_DEFAULT_HBM_SIZE

        return RallocPool(
            store_url=self.store_url,
            world_size=self.world_size,
            device_id=self.device_id,
            data_op_type=self.data_op_type,
            nic=self.nic,
            rpc_port_base=self.rpc_port_base,
            max_dram_size=self.max_dram_size,
            max_hbm_size=max_hbm_size,
            enable_56bits_gva=self.enable_56bits_gva,
            pool_id=pool_id,
            extend_timeout=self.extend_timeout,
            extend_retry=self.extend_retry,
            register_buffers=self.register_buffers,
            batch_copy=self.batch_copy,
            async_copy=self.async_copy,
        )

    def validate(self) -> None:
        if not self.enabled:
            return
        if self.backend not in ("bigmemory", "local"):
            raise ValueError(f"dram_pool.backend must be 'bigmemory' or 'local', got {self.backend!r}")
        if self.backend == "bigmemory":
            if not self.store_url:
                raise ValueError("dram_pool.store_url must be set when backend='bigmemory'.")
            if self.max_dram_size > 0 and self.max_dram_size % RALLOC_SIZE_ALIGNMENT != 0:
                raise ValueError(
                    f"dram_pool.max_dram_size must be 2M aligned when backend='bigmemory'; got {self.max_dram_size}."
                )
            if self.max_hbm_size > 0 and self.max_hbm_size % RALLOC_SIZE_ALIGNMENT != 0:
                raise ValueError("dram_pool.max_hbm_size must be 2M aligned when backend='bigmemory'.")
            if self.data_op_type not in SUPPORTED_DATA_OP_TYPES:
                raise ValueError(
                    f"dram_pool.data_op_type must be one of {SUPPORTED_DATA_OP_TYPES}, got {self.data_op_type!r}"
                )
            if self.data_op_type == "DEVICE_RDMA" and not self.nic:
                raise ValueError(
                    "dram_pool.nic must be set (e.g. 'tcp://<ip>:<port>') when data_op_type='DEVICE_RDMA'."
                )
            if self.data_op_type == "HOST_URMA" and not self.enable_56bits_gva:
                raise ValueError("dram_pool.enable_56bits_gva must be true when data_op_type='HOST_URMA'.")
            if self.max_dram_size <= 0:
                raise ValueError("dram_pool.max_dram_size must be > 0 when backend='bigmemory'.")
            if self.max_dram_size % RALLOC_SIZE_ALIGNMENT != 0:
                raise ValueError("dram_pool.max_dram_size must be 2M aligned when backend='bigmemory'.")
            if self.total_alloc_size <= 0:
                raise ValueError("dram_pool.total_alloc_size must be > 0 when backend='bigmemory'.")
            if self.total_alloc_size % RALLOC_SIZE_ALIGNMENT != 0:
                raise ValueError("dram_pool.total_alloc_size must be 2M aligned when backend='bigmemory'.")
            total = 0
            for name, reg in self.region.items():
                if name not in SUPPORTED_REGIONS:
                    raise ValueError(
                        f"dram_pool.region.{name!r} is not a supported business; "
                        f"supported region types are {list(SUPPORTED_REGIONS)}."
                    )
                if reg.size <= 0:
                    raise ValueError(f"dram_pool.region.{name}.size must be > 0, got {reg.size}.")
                if reg.size % RALLOC_SIZE_ALIGNMENT != 0:
                    raise ValueError(f"dram_pool.region.{name}.size must be 2M aligned; got {reg.size}.")
                total += reg.size
            if total > self.total_alloc_size:
                raise ValueError(
                    f"dram_pool regions sum to {total}B which exceeds total_alloc_size "
                    f"({self.total_alloc_size}B); sub-windows are carved out of the "
                    "world-total reserved memory and must fit inside it."
                )
            if self.region and total < self.total_alloc_size:
                spare = self.total_alloc_size - total
                logger.warning(
                    "dram_pool.total_alloc_size (%dB) is larger than sum(region "
                    "size) (%dB): %dB of the reserved world-total memory will "
                    "go unused.",
                    self.total_alloc_size,
                    total,
                    spare,
                )

    def region_offsets(self, local_world_size: int) -> "Dict[str, tuple]":
        """Return {name: (offset, per_rank_size)} laid out in config order."""
        if local_world_size <= 0:
            raise ValueError(f"local_world_size must be > 0, got {local_world_size}.")
        out: Dict[str, tuple] = {}
        offset = 0
        for name, reg in self.region.items():
            per_rank = reg.size // local_world_size
            per_rank = per_rank // RALLOC_SIZE_ALIGNMENT * RALLOC_SIZE_ALIGNMENT
            out[name] = (offset, per_rank)
            offset += per_rank
        return out
