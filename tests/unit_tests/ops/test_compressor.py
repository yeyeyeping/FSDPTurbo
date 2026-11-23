# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

import sys
from types import ModuleType

import pytest
import torch

from fsdp_turbo.ops import registry
from fsdp_turbo.ops.compressor import compressor
from fsdp_turbo.ops.compressor.compressor_ascendc import compressor_ascendc


@pytest.fixture(autouse=True)
def _backend_config(monkeypatch):
    monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", {})
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})


def _reference(x, wkv, wgate, ape, ratio):
    kv = x.float() @ wkv.float().t()
    score = x.float() @ wgate.float().t() + ape[torch.arange(x.size(1)) % ratio]
    complete = x.size(1) // ratio
    kv = kv[:, : complete * ratio].unflatten(1, (complete, ratio))
    score = score[:, : complete * ratio].unflatten(1, (complete, ratio))
    return (kv * score.softmax(dim=2)).sum(dim=2)


def _inputs(seqlen, head_dim=4, hidden=6, ratio=2, seed=0):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(1, seqlen, hidden, generator=generator)
    wkv = torch.randn(head_dim, hidden, generator=generator) * 0.1
    wgate = torch.randn(head_dim, hidden, generator=generator) * 0.1
    ape = torch.randn(ratio, head_dim, generator=generator) * 0.1
    return x, wkv, wgate, ape


def _state(block_count, block_size, head_dim):
    # Block id 0 is reserved, so the cache holds one extra row.
    state = torch.zeros(block_count + 1, block_size, 2 * head_dim)
    table = torch.arange(1, block_count + 1, dtype=torch.int32).reshape(1, block_count)
    return state, table


@pytest.mark.parametrize("ratio", [2, 4])
@pytest.mark.parametrize("seqlen", [4, 9])
def test_prefill_matches_reference(ratio, seqlen):
    x, wkv, wgate, ape = _inputs(seqlen, ratio=ratio)
    state, table = _state(4, 8, wkv.size(0))

    output = compressor(
        x,
        wkv,
        wgate,
        state,
        table,
        ape,
        compress_ratio=ratio,
        start_pos=torch.zeros(1, dtype=torch.int32),
    )

    torch.testing.assert_close(output, _reference(x, wkv, wgate, ape, ratio))


def test_prefill_gradients_match_reference():
    ratio = 2
    x, wkv, wgate, ape = _inputs(6, ratio=ratio)
    state, table = _state(2, 8, wkv.size(0))

    leaves = [tensor.detach().clone().requires_grad_() for tensor in (x, wkv, wgate)]
    output = compressor(
        *leaves,
        state,
        table,
        ape,
        compress_ratio=ratio,
        start_pos=torch.zeros(1, dtype=torch.int32),
    )
    output.square().sum().backward()

    reference_leaves = [tensor.detach().clone().requires_grad_() for tensor in (x, wkv, wgate)]
    _reference(*reference_leaves, ape, ratio).square().sum().backward()

    for actual_leaf, reference_leaf in zip(leaves, reference_leaves):
        torch.testing.assert_close(actual_leaf.grad, reference_leaf.grad, rtol=1e-5, atol=1e-6)


def test_decode_finishes_a_group_from_the_cache():
    ratio = 2
    x, wkv, wgate, ape = _inputs(2, ratio=ratio)
    state, table = _state(1, 4, wkv.size(0))

    first = compressor(
        x[:, :1],
        wkv,
        wgate,
        state,
        table,
        ape,
        compress_ratio=ratio,
        start_pos=torch.zeros(1, dtype=torch.int32),
    )
    assert first.shape == (1, 0, wkv.size(0))

    output = compressor(
        x[:, 1:],
        wkv,
        wgate,
        state,
        table,
        ape,
        compress_ratio=ratio,
        start_pos=torch.ones(1, dtype=torch.int32),
    )

    torch.testing.assert_close(output, _reference(x, wkv, wgate, ape, ratio))


@pytest.mark.parametrize("backend", ["eager", "ascendc"])
def test_configured_backend_on_cpu_matches_reference(backend):
    registry.set_ops_backend_config({"compressor": backend})
    x, wkv, wgate, ape = _inputs(6)
    state, table = _state(2, 4, wkv.size(0))
    actual = compressor(x, wkv, wgate, state, table, ape, compress_ratio=2, start_pos=torch.zeros(1, dtype=torch.int32))
    torch.testing.assert_close(actual, _reference(x, wkv, wgate, ape, 2))


@pytest.mark.parametrize("missing", [False, True])
def test_ascendc_weight_conversion_and_missing_dependency(monkeypatch, missing):
    # Route CPU storage to the adapter to check its contract without NPU hardware.
    implementations = dict(registry._BACKEND_REGISTRY["compressor"])
    implementations["ascendc"] = {"cpu": compressor_ascendc}
    monkeypatch.setitem(registry._BACKEND_REGISTRY, "compressor", implementations)
    registry.set_ops_backend_config({"compressor": "ascendc"})
    x, wkv, wgate, ape = _inputs(6)
    x = x.bfloat16().requires_grad_()
    wkv.requires_grad_()
    wgate.requires_grad_()
    state, table = _state(2, 4, wkv.size(0))
    start = torch.zeros(1, dtype=torch.int32)
    calls = []

    def native(inputs, kv_weight, gate_weight, cache, bias, ratio, **kwargs):
        calls.append((kv_weight.dtype, gate_weight.dtype))
        assert cache is state and bias is ape
        assert kwargs["state_block_table"] is table and kwargs["start_pos"] is start
        assert kwargs["coff"] == kwargs["cache_mode"] == 1
        return _reference(inputs, kv_weight, gate_weight, bias, ratio)

    package = ModuleType("cann_ops_transformer")
    ops = ModuleType("cann_ops_transformer.ops")
    ops.compressor = native
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", package)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops", None if missing else ops)
    actual = compressor(x, wkv, wgate, state, table, ape, compress_ratio=2, start_pos=start)
    expected = _reference(x, wkv if missing else wkv.bfloat16(), wgate if missing else wgate.bfloat16(), ape, 2)
    torch.testing.assert_close(actual, expected)
    actual_grads = torch.autograd.grad(actual.square().sum(), (x, wkv, wgate))
    expected_grads = torch.autograd.grad(expected.square().sum(), (x, wkv, wgate))
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad)
    assert calls == ([] if missing else [(torch.bfloat16, torch.bfloat16)])
