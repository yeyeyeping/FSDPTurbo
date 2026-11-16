# Copyright (c) 2025, Huawei Technologies Co., Ltd.  All rights reserved.
"""CPU-only end-to-end tests of the remote offload flows.

The user config (DramPoolConfig -> window owner -> region store) is real; only
the memfabric SDK is faked (remote bytes live in a dict) and the accelerator
layer is replaced by CPU no-op streams/events. So the real AdamWSwap and
AsyncSwapHandler code paths run against remote memory without an NPU.
"""

# pytest injects fixtures through same-named test parameters, which pylint reads
# as redefining the fixture function.
# pylint: disable=redefined-outer-name

import ctypes
import importlib
import sys
import types
from unittest.mock import MagicMock

import pytest
import torch

from fsdp_turbo.memory.memfabric_adapter.config import DramPoolConfig, DramRegionConfig
from fsdp_turbo.memory.memfabric_adapter.offload import ActivationBackend, OptimizerStateBackend
from fsdp_turbo.memory.memfabric_adapter.window_owner import init_window_owner
from fsdp_turbo.memory.swap_activation.tensor_swap_manager import AsyncSwapHandler, SwapTensor, TensorLocation
from fsdp_turbo.memory.swap_optimizer.swap_optimizer import AdamWSwap, SwapOptimizerOperate

_MB = 1 << 20
_URL = "tcp://127.0.0.1:10000"


class _DataOpType:
    HOST_RDMA, DEVICE_RDMA, DEVICE_SCHEDULE = 1, 32, 64


class _Remote:
    """Remote address space backed by bytearrays keyed by GVA."""

    def __init__(self):
        self.blocks, self.next_gva = {}, 0x7000_0000_0000

    def new_block(self, size):
        base, self.next_gva = self.next_gva, self.next_gva + max(size, _MB)
        self.blocks[base] = bytearray(size)
        return base

    def _region(self, addr):
        for base, buf in self.blocks.items():
            if base <= addr < base + len(buf):
                return buf, addr - base
        return None

    def copy_bytes(self, src, dst, size):
        src_region, dst_region = self._region(src), self._region(dst)
        if src_region and dst_region:
            dst_region[0][dst_region[1] : dst_region[1] + size] = src_region[0][src_region[1] : src_region[1] + size]
        elif src_region:
            ctypes.memmove(dst, bytes(src_region[0][src_region[1] : src_region[1] + size]), size)
        elif dst_region:
            dst_region[0][dst_region[1] : dst_region[1] + size] = ctypes.string_at(src, size)


class _Ralloc:
    RallocConfig = types.SimpleNamespace
    RallocRole = types.SimpleNamespace(NEAR=0)
    RallocMemType = types.SimpleNamespace(HOST=0)
    RallocDataOpType = _DataOpType

    def __init__(self, remote):
        self.remote = remote

    def initialize(self, *args):
        return 0

    def uninitialize(self, flag):
        return 0

    def _copy_many(self, srcs, dsts, sizes):
        for src, dst, size in zip(srcs, dsts, sizes):
            self.remote.copy_bytes(src, dst, size)
        return 0

    def create(self, **kwargs):
        handle = MagicMock()
        handle.extend_remote_mem = lambda mem_type, size: (0, {"gva": self.remote.new_block(size)})
        handle.copy_data = lambda src, dst, size, flags: self.remote.copy_bytes(src, dst, size) or 0
        handle.copy_data_batch = lambda srcs, dsts, sizes, count, flags: self._copy_many(srcs, dsts, sizes)
        handle.device_copy_batch = lambda srcs, dsts, sizes, stream: self._copy_many(srcs, dsts, sizes)
        handle.register = lambda addr, size: 0
        handle.unregister = lambda addr: 0
        return handle


@pytest.fixture
def window_owner(monkeypatch):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    ralloc = _Ralloc(_Remote())
    module = types.ModuleType("memfabric_hybrid")
    setattr(module, "ralloc", ralloc)
    module.initialize = lambda: 0
    module.uninitialize = lambda: None
    module.get_and_clear_last_err_msg = lambda: ""
    adapter = importlib.import_module("fsdp_turbo.memory.memfabric_adapter")
    monkeypatch.setitem(sys.modules, "memfabric_hybrid", module)
    monkeypatch.setattr(adapter, "_memfabric", ralloc)
    monkeypatch.setattr(adapter, "_env_refcount", 0)
    monkeypatch.setattr(importlib.import_module(f"{adapter.__name__}.window_owner"), "_owner", None)

    config = DramPoolConfig(
        enabled=True,
        backend="bigmemory",
        store_url=_URL,
        total_alloc_size=4 * _MB,
        region={
            "activation": DramRegionConfig(size=2 * _MB),
            "optimizer": DramRegionConfig(size=2 * _MB),
        },
        async_copy=False,
    )
    owner = init_window_owner(config)
    yield owner
    owner.close()


@pytest.fixture
def cpu_accelerator(monkeypatch):
    """Emulate the accelerator surface on CPU (no-op streams/events, CPU device)."""
    stream = MagicMock()
    props = types.SimpleNamespace(total_memory=1 << 30)
    monkeypatch.setattr(torch.accelerator, "Stream", MagicMock, raising=False)
    monkeypatch.setattr(torch.accelerator, "Event", MagicMock, raising=False)
    monkeypatch.setattr(torch.accelerator, "stream", lambda _: MagicMock(), raising=False)
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: stream, raising=False)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: "cpu", raising=False)
    monkeypatch.setattr(torch.accelerator, "get_device_properties", lambda _: props, raising=False)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda: 0, raising=False)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None, raising=False)
    monkeypatch.setattr(SwapOptimizerOperate, "swap_to_device_stream", None)
    monkeypatch.setattr(SwapOptimizerOperate, "swap_to_host_stream", None)
    monkeypatch.setattr(SwapOptimizerOperate, "param_to_device_states_map", {})
    monkeypatch.setattr(SwapOptimizerOperate, "param_to_cpu_states_map", {})


def test_optimizer_remote_offload_matches_torch_adamw(window_owner, cpu_accelerator):
    torch.manual_seed(1234)
    params = [torch.nn.Parameter(torch.randn(4, 8)) for _ in range(3)]
    for param in params:
        param._local_tensor = param.detach()  # plain-tensor stand-in for DTensor._local_tensor
    ref_params = [torch.nn.Parameter(p.detach().clone()) for p in params]

    backend = OptimizerStateBackend(window_owner.get_region_store("optimizer"))
    optimizer = AdamWSwap(params, lr=1e-3, backend=backend, chunk_numel=64)
    reference = torch.optim.AdamW(ref_params, lr=1e-3)

    for _ in range(3):
        grads = [torch.randn_like(p) for p in params]
        for param, ref_param, grad in zip(params, ref_params, grads):
            param.grad = grad.clone()
            ref_param.grad = grad.clone()
        optimizer.step()
        reference.step()

    for param, ref_param in zip(params, ref_params):
        torch.testing.assert_close(param, ref_param)
    # After every step the states live only in the remote pool.
    states = [s for p in params for s in optimizer.param_to_device_states_map[p].values() if s is not None]
    assert all(s.storage().size() == 0 for s in states)
    # Loading them back reproduces torch's optimizer state exactly.
    optimizer._load_states(params)
    for param, ref_param in zip(params, ref_params):
        for key in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(optimizer.state[param][key], reference.state[ref_param][key])


def test_activation_remote_offload_roundtrip(window_owner, cpu_accelerator, monkeypatch):
    monkeypatch.setattr(type(AsyncSwapHandler), "_instances", {})
    backend = ActivationBackend(window_owner.get_region_store("activation"))
    handler = AsyncSwapHandler(backend=backend)
    tensor = torch.arange(16, dtype=torch.float32)
    expected = tensor.clone()

    swap_tensor = handler.swap_out_cur_and_release_prev(tensor, layer_idx=0, layer_nums=2)
    assert isinstance(swap_tensor, SwapTensor)
    assert swap_tensor.key in backend._blocks and swap_tensor.current_location is TensorLocation.HOST

    tensor.zero_()  # clobber the device copy; the reload must come from remote memory
    restored = handler.wait_cur_and_prefetch_next(swap_tensor, prefetch=False, layer_idx=0)
    torch.testing.assert_close(restored, expected)
    assert swap_tensor.current_location is TensorLocation.DEVICE
