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

"""Verify TorchNPU SFA routing, statistics and shared-KV gradients without NPUs."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


def _load_backend(monkeypatch, native_forward, native_backward):
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(
            npu_sparse_flash_attention=native_forward,
            npu_sparse_flash_attention_grad=native_backward,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "fsdp_turbo.ops.registry",
        SimpleNamespace(register_op=lambda *args, **kwargs: lambda function: function),
    )
    directory = Path(__file__).resolve().parents[3] / "fsdp_turbo/ops/sparse_flash_attention"
    package = ModuleType("_sfa_contract")
    package.__path__ = [str(directory)]
    monkeypatch.setitem(sys.modules, "_sfa_contract", package)
    spec = importlib.util.spec_from_file_location(
        "_sfa_contract.backend", directory / "sparse_flash_attention_ascendc.py"
    )
    backend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)
    return backend


@pytest.mark.parametrize("device_name", ["Ascend950PR", "Ascend910_9391"])
@pytest.mark.parametrize("packed,stats_axis", [(False, None), (False, 1), (False, 2), (True, 0)])
def test_sparse_attention_routes_forward_and_backward(monkeypatch, device_name, packed, stats_axis):
    calls = []

    def forward(query, key, value, **kwargs):
        calls.append("forward")
        stats = torch.ones(query.shape[:-1], dtype=torch.float32)
        if stats_axis is not None:
            stats = stats.unsqueeze(stats_axis)
        return query.clone(), stats, stats

    def backward(
        query,
        key,
        value,
        indices,
        gradient,
        output,
        maximum,
        denominator,
        *args,
        **kwargs,
    ):
        calls.append("backward")
        return (
            torch.ones_like(query),
            torch.full_like(key, 2),
            torch.full_like(value, 3),
            torch.ones_like(kwargs["query_rope"]),
            torch.ones_like(kwargs["key_rope"]),
        )

    native_forward, native_backward = (
        Mock(side_effect=forward),
        Mock(side_effect=backward),
    )
    cann_forward, cann_backward = Mock(side_effect=forward), Mock(side_effect=backward)
    monkeypatch.setitem(
        sys.modules,
        "cann_ops_transformer.ops.attention.sparse_flash_attention",
        SimpleNamespace(sparse_flash_attention=cann_forward),
    )
    monkeypatch.setitem(
        sys.modules,
        "cann_ops_transformer.ops.attention.sparse_flash_attention_grad",
        SimpleNamespace(sparse_flash_attention_grad=cann_backward),
    )
    device_probe = Mock(return_value=device_name)
    monkeypatch.setattr(torch.accelerator, "get_device_name", device_probe, raising=False)
    backend = _load_backend(monkeypatch, native_forward, native_backward)
    shape = (3, 2, 512) if packed else (1, 3, 2, 512)
    query = torch.randn(shape, requires_grad=True)
    latent = torch.randn((*shape[:-2], 1, 512), requires_grad=True)
    query_rope = torch.randn((*shape[:-1], 64), requires_grad=True)
    key_rope = torch.randn((*latent.shape[:-1], 64), requires_grad=True)
    indices = torch.zeros((*shape[:-2], 1024), dtype=torch.int32)
    output, maximum, denominator = backend.sparse_flash_attention_ascendc(
        query,
        latent,
        latent,
        indices,
        0.125,
        rope_head_dim=64,
        query_rope=query_rope,
        key_rope=key_rope,
        cu_seqlens=torch.tensor([0, 1, 3], dtype=torch.int32) if packed else None,
        return_softmax_stats=True,
    )
    assert not maximum.requires_grad and not denominator.requires_grad
    assert maximum.shape == denominator.shape == query.shape[:-1]
    output.sum().backward()
    assert native_forward.call_count == native_backward.call_count == 1
    cann_forward.assert_not_called()
    cann_backward.assert_not_called()
    device_probe.assert_not_called()
    assert native_forward.call_args.kwargs["layout_query"] == ("TND" if packed else "BSND")
    assert native_backward.call_args.args[8:] == (0.125, 1)
    assert "sinks" not in native_backward.call_args.kwargs
    assert calls == ["forward", "backward"]
    torch.testing.assert_close(query.grad, torch.ones_like(query))
    torch.testing.assert_close(latent.grad, torch.full_like(latent, 5))


@pytest.mark.parametrize("missing", ["forward", "backward"])
def test_missing_torchnpu_kernel_raises_without_fallback(monkeypatch, missing):
    forward, backward = Mock(), Mock()
    backend = _load_backend(
        monkeypatch,
        None if missing == "forward" else forward,
        None if missing == "backward" else backward,
    )
    with pytest.raises(RuntimeError, match="requires torch_npu"):
        backend.sparse_flash_attention_ascendc(None, None, None, None, 1.0)
    forward.assert_not_called()
    backward.assert_not_called()
