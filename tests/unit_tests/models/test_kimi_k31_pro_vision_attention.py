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
"""Exercise K31-Pro vision attention through the real wrapper and CPU dispatcher."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch


@pytest.fixture(name="vision_model")
def build_vision_model(monkeypatch):
    """Replace unrelated model dependencies while keeping the attention path real."""
    package_name = "_k31_pro_vision_attention"
    package = ModuleType(package_name)
    package.__path__ = []
    dependencies = {
        package_name: package,
        f"{package_name}.configuration_kimi_k31_pro": SimpleNamespace(KimiK31ProConfig=object),
        f"{package_name}.modeling_kimi_linear": SimpleNamespace(KimiLinearForCausalLM=object),
        "transformers.activations": SimpleNamespace(PytorchGELUTanh=torch.nn.GELU),
        "transformers.configuration_utils": SimpleNamespace(PretrainedConfig=object),
        "transformers.modeling_utils": SimpleNamespace(PreTrainedModel=torch.nn.Module),
        "transformers.models.llava.modeling_llava": SimpleNamespace(LlavaCausalLMOutputWithPast=dict),
        "transformers.utils": SimpleNamespace(is_flash_attn_2_available=lambda: False),
    }
    for name, dependency in dependencies.items():
        monkeypatch.setitem(sys.modules, name, dependency)
    source = Path(__file__).resolve().parents[3] / "fsdp_turbo/models/kimi/kimi_k31_pro/modeling_kimi_k31_pro.py"
    spec = importlib.util.spec_from_file_location(f"{package_name}.modeling_kimi_k31_pro", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("heads", [1, 3])
def test_vision_attention_device_dispatch_forward_and_backward(vision_model, heads):
    """Catch duplicate device keywords and preserve TND output and Q/K/V gradients."""
    torch.manual_seed(42)
    query, key, value = (torch.randn(5, heads, 4, requires_grad=True) for _ in range(3))
    reference_inputs = [tensor.detach().clone().requires_grad_() for tensor in (query, key, value)]
    boundaries = torch.tensor([0, 5], dtype=torch.int32)
    output = vision_model.multihead_attention(
        query,
        key,
        value,
        q_cu_seqlens=boundaries,
        k_cu_seqlens=boundaries,
        module=torch.nn.Module(),
    )

    ref_query, ref_key, ref_value = reference_inputs
    scores = torch.einsum("thd,shd->hts", ref_query, ref_key) * (query.shape[-1] ** -0.5)
    expected = torch.einsum("hts,shd->thd", scores.softmax(-1), ref_value).flatten(-2)
    torch.testing.assert_close(output, expected)
    gradient = torch.randn_like(output)
    actual_grads = torch.autograd.grad(output, (query, key, value), gradient)
    expected_grads = torch.autograd.grad(expected, reference_inputs, gradient)
    for actual, expected in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual, expected)
