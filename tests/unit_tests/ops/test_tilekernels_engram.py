"""CPU and adapter contract tests for TileKernels Engram gating."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch

from fsdp_turbo.fsdp_turbo_config import (
    DistributedConfig,
    FSDPTurboConfig,
    ModelConfig,
    load_config_from_yaml,
)
from fsdp_turbo.ops import registry
from fsdp_turbo.ops.engram_gate.engram_gate_eager import engram_gate_eager
from fsdp_turbo.ops.tilekernels import tilekernels_engram_gate


def _reference(hidden, kv, query_weight, key_weight, eps, clamp_value, token_mask=None):
    copies, hidden_size = hidden.shape[-2:]
    key, value = kv.split([copies * hidden_size, hidden_size], dim=-1)
    key = key.float().unflatten(-1, (copies, hidden_size))
    states = hidden.float()
    weight = query_weight.float() * key_weight.float()
    reciprocal = torch.rsqrt(states.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
    dot = (states * weight * key).sum(-1) * reciprocal * hidden_size**-0.5
    magnitude = dot.abs().clamp_min(clamp_value).sqrt()
    gate = torch.sigmoid(torch.where(dot < 0, -magnitude, magnitude))
    if token_mask is not None:
        gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0)
    return (states + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(hidden.dtype)


def _make_inputs(hidden_size=8, dtype=torch.float32):
    generator = torch.Generator().manual_seed(31)
    hidden = torch.randn(2, 3, 4, hidden_size, generator=generator).to(dtype).requires_grad_(True)
    kv = torch.randn(2, 3, 5 * hidden_size, generator=generator).to(dtype).requires_grad_(True)
    query_weight = torch.randn(4, hidden_size, generator=generator).to(dtype).requires_grad_(True)
    key_weight = torch.randn(4, hidden_size, generator=generator).to(dtype).requires_grad_(True)
    token_mask = torch.tensor([[True, False, True], [False, True, True]])
    return hidden, kv, query_weight, key_weight, token_mask


def _assert_forward_and_gradients(operator, inputs):
    hidden, kv, query_weight, key_weight, token_mask = inputs
    reference_inputs = [
        tensor.detach().clone().requires_grad_(True) for tensor in (hidden, kv, query_weight, key_weight)
    ]
    expected = _reference(*reference_inputs, 1e-6, 1e-6, token_mask)
    actual = operator(hidden, kv, query_weight, key_weight, 1e-6, 1e-6, token_mask)
    grad_output = torch.randn_like(expected)
    actual_gradients = torch.autograd.grad(actual, inputs[:4], grad_output)
    expected_gradients = torch.autograd.grad(expected, reference_inputs, grad_output)
    tolerance = 2e-2 if hidden.dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=tolerance, atol=tolerance)


def test_tilekernels_engram_gate_dispatches_using_input_device(monkeypatch):
    inputs = _make_inputs()
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})
    expected = object()
    backend = Mock(return_value=expected)
    monkeypatch.setitem(registry._BACKEND_REGISTRY["tilekernels_engram_gate"]["eager"], "*", backend)
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: torch.device("meta"))

    assert tilekernels_engram_gate(*inputs[:4], 1e-6, 1e-6, inputs[4]) is expected
    backend.assert_called_once_with(*inputs[:4], 1e-6, 1e-6, inputs[4])


def test_tilekernels_engram_gate_cpu_forward_and_all_gradients():
    _assert_forward_and_gradients(engram_gate_eager, _make_inputs())


def test_engram_config_uses_default_backend_selection():
    config = FSDPTurboConfig()
    assert config.ops.get("engram_gate") is None


@pytest.mark.parametrize("implementation", ["eager", "pypto", "tilekernels"])
def test_engram_config_accepts_backends_from_yaml(tmp_path, implementation):
    path = tmp_path / "config.yaml"
    path.write_text(f"ops:\n  engram_gate: {implementation}\n", encoding="utf-8")
    assert load_config_from_yaml(path).ops["engram_gate"] == implementation


@pytest.mark.parametrize("implementation", ["unknown", "", True, 1, [], {}])
def test_engram_config_rejects_invalid_backends(implementation):
    with pytest.raises(ValueError, match="engram_gate"):
        FSDPTurboConfig(ops={"engram_gate": implementation})


def test_engram_config_accepts_null_backend():
    config = FSDPTurboConfig(ops={"engram_gate": None})
    assert config.ops.get("engram_gate") is None


@pytest.mark.parametrize("implementation", ["eager", "pypto", "tilekernels"])
def test_legacy_engram_gate_impl_rejected(tmp_path, implementation):
    path = tmp_path / "config.yaml"
    path.write_text(f"model:\n  engram_gate_impl: {implementation}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"model\.engram_gate_impl has been removed"):
        load_config_from_yaml(path)


@pytest.mark.parametrize("implementation", ["eager", "pypto", "tilekernels"])
def test_native_cp_requires_eager_engram(implementation):
    model = ModelConfig()
    distributed = DistributedConfig(kv_allgather_parallel_size=2)
    ops = {"inplace_rope": "eager", "einsum": "eager", "partial_rope": "eager", "engram_gate": implementation}
    if implementation == "eager":
        FSDPTurboConfig(model=model, distributed=distributed, ops=ops)
    else:
        with pytest.raises(ValueError, match="CP requires eager Engram gating"):
            FSDPTurboConfig(model=model, distributed=distributed, ops=ops)


@pytest.fixture(name="npu_adapter")
def fixture_npu_adapter(monkeypatch):
    monkeypatch.setitem(
        registry._BACKEND_REGISTRY,
        "tilekernels_engram_gate",
        {"eager": {"*": engram_gate_eager}},
    )
    monkeypatch.setitem(registry._BACKEND_REGISTRY, "engram_gate", {})
    path = Path(__file__).parents[3] / "fsdp_turbo/ops/engram/engram_tilekernels.py"
    spec = importlib.util.spec_from_file_location("test_tilekernels_engram_adapter", path)
    assert spec is not None and spec.loader is not None
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    monkeypatch.setattr(torch.accelerator, "get_device_name", lambda device: "Ascend950", raising=False)

    def raw_reference(states, packed_kv, weight, token_mask):
        ones = torch.ones_like(weight)
        return _reference(states, packed_kv.flatten(-2), weight, ones, 1e-6, 1e-6, token_mask)

    def forward(states, packed_kv, weight, eps, clamp_value, image_token_mask=None, inplace=False):
        assert not inplace
        token_mask = None if image_token_mask is None else ~image_token_mask
        return (raw_reference(states, packed_kv, weight, token_mask),)

    def backward(grad_output, states, packed_kv, weight, *args, image_token_mask=None):
        with torch.enable_grad():
            reference_states = states.detach().requires_grad_(True)
            reference_kv = packed_kv.detach().requires_grad_(True)
            reference_weight = weight.detach().requires_grad_(True)
            token_mask = None if image_token_mask is None else ~image_token_mask
            output = raw_reference(reference_states, reference_kv, reference_weight, token_mask)
            grad_states, grad_kv, grad_weight = torch.autograd.grad(
                output,
                (reference_states, reference_kv, reference_weight),
                grad_output,
            )
        return grad_states, grad_kv, grad_weight.unsqueeze(0)

    forward_module = ModuleType("tile_kernels.engram.engram_gate_fwd_kernel")
    forward_module.engram_gate_fwd = Mock(side_effect=forward)
    backward_module = ModuleType("tile_kernels.engram.engram_gate_bwd_kernel")
    backward_module.engram_gate_bwd = Mock(side_effect=backward)
    package = ModuleType("tile_kernels")
    package.__path__ = []
    engram_package = ModuleType("tile_kernels.engram")
    engram_package.__path__ = []
    monkeypatch.setitem(sys.modules, "tile_kernels", package)
    monkeypatch.setitem(sys.modules, "tile_kernels.engram", engram_package)
    monkeypatch.setitem(sys.modules, "tile_kernels.engram.engram_gate_fwd_kernel", forward_module)
    monkeypatch.setitem(sys.modules, "tile_kernels.engram.engram_gate_bwd_kernel", backward_module)
    return adapter, forward_module, backward_module


def test_tilekernels_engram_adapter_forward_and_all_gradients(npu_adapter):
    adapter, forward_module, backward_module = npu_adapter
    _assert_forward_and_gradients(
        adapter.engram_gate_tilekernels,
        _make_inputs(hidden_size=256, dtype=torch.bfloat16),
    )
    forward_module.engram_gate_fwd.assert_called_once()
    backward_module.engram_gate_bwd.assert_called_once()


def test_tilekernels_engram_rejects_non_950_device(npu_adapter, monkeypatch):
    adapter, forward_module, _ = npu_adapter
    monkeypatch.setattr(torch.accelerator, "get_device_name", lambda device: "Ascend910B")
    with pytest.raises(ModuleNotFoundError, match="requires Ascend 950"):
        adapter.engram_gate_tilekernels(*_make_inputs(hidden_size=256, dtype=torch.bfloat16)[:4], 1e-6, 1e-6)
    forward_module.engram_gate_fwd.assert_not_called()
