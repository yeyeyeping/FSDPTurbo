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

"""Reference clipped SwiGLU, also usable on accelerator tensors."""

import pytest
import torch

from fsdp_turbo.ops import registry
from fsdp_turbo.ops.clipped_swiglu import clipped_swiglu
from fsdp_turbo.ops.rms_norm import rms_norm


@pytest.fixture(autouse=True)
def isolated_config(monkeypatch):
    monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", {})
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})


def _call(op):
    x = torch.randn(2, 8, requires_grad=True)
    if op == "clipped_swiglu":
        return clipped_swiglu(x, 1.0)
    return rms_norm(x, torch.ones(8), 1e-6)


@pytest.mark.parametrize("op", ["clipped_swiglu", "rms_norm"])
@pytest.mark.parametrize("backend", ["ascendc", "eager"])
def test_interface_selects_configured_backend(op, backend, monkeypatch):
    calls = []
    expected = torch.randn(2, 4)

    def selected(*args):
        calls.append(args)
        return expected

    monkeypatch.setitem(registry._BACKEND_REGISTRY, op, {backend: {"*": selected}})
    registry.set_ops_backend_config({op: backend})
    assert _call(op) is expected
    assert len(calls) == 1


@pytest.mark.parametrize("op", ["clipped_swiglu", "rms_norm"])
@pytest.mark.parametrize("error", [ModuleNotFoundError, RuntimeError])
def test_only_missing_backend_dependency_falls_back(op, error, monkeypatch):
    calls = []
    expected = torch.randn(2, 4)

    def unavailable(*args):
        calls.append("ascendc")
        raise error("kernel failure")

    def fallback(*args):
        calls.append("eager")
        return expected

    monkeypatch.setitem(registry._BACKEND_REGISTRY, op, {"ascendc": {"*": unavailable}, "eager": {"*": fallback}})
    registry.set_ops_backend_config({op: "ascendc"})
    if error is ModuleNotFoundError:
        assert _call(op) is expected
        assert calls == ["ascendc", "eager"]
        assert _call(op) is expected
        assert calls == ["ascendc", "eager", "eager"]
    else:
        with pytest.raises(RuntimeError, match="kernel failure"):
            _call(op)
        assert calls == ["ascendc"]


@pytest.mark.parametrize("op", ["clipped_swiglu", "rms_norm"])
def test_npu_only_backend_is_skipped_for_cpu(op, monkeypatch):
    original = registry._BACKEND_REGISTRY[op]

    def unexpected(*args):
        pytest.fail("NPU implementation was invoked with CPU tensors")

    monkeypatch.setitem(registry._BACKEND_REGISTRY, op, {"ascendc": {"npu": unexpected}, "eager": original["eager"]})
    registry.set_ops_backend_config({op: "ascendc"})
    output = _call(op)
    assert output.device.type == "cpu" and output.requires_grad
    output.sum().backward()
