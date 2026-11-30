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

"""Check DSA KL gating without loading the complete reference model."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
from torch import nn


@pytest.mark.parametrize(
    "device,device_name,training,grad_enabled,expected",
    [
        ("npu", "Ascend950PR", True, True, True),
        ("npu", "Ascend910_9391", True, True, False),
        ("cpu", "", True, True, False),
        ("npu", "Ascend950PR", False, True, False),
        ("npu", "Ascend950PR", True, False, False),
    ],
)
def test_indexer_kl_gate_and_stale_loss_reset(monkeypatch, device, device_name, training, grad_enabled, expected):
    name = "_k31_pro_dsa_contract"
    package = ModuleType(name)
    package.__path__ = []
    dependencies = {
        name: package,
        name + ".configuration_kimi_k31_pro": SimpleNamespace(KimiLinearConfig=object),
        name + ".modeling_kimi_k31_pro": SimpleNamespace(KimiK31ProForConditionalGeneration=nn.Module),
        name + ".modeling_kimi_linear": SimpleNamespace(
            KimiMLAAttention=nn.Module,
            KimiDecoderLayer=nn.Module,
            KimiLinearModel=nn.Module,
            KimiLinearForCausalLM=nn.Module,
        ),
        name + ".moe": SimpleNamespace(FSDPTurboKimiSparseMoeBlock=nn.Module),
        "fsdp_turbo.ops.flash_attn": SimpleNamespace(flash_attention_forward=Mock()),
        "fsdp_turbo.ops.lightning_indexer": SimpleNamespace(
            lightning_indexer_topk=Mock(), lightning_indexer_kl_loss=Mock()
        ),
        "fsdp_turbo.ops.sparse_flash_attention": SimpleNamespace(sparse_flash_attention=Mock()),
    }
    for dependency, module in dependencies.items():
        monkeypatch.setitem(sys.modules, dependency, module)
    monkeypatch.setattr(torch.accelerator, "get_device_name", lambda *args: device_name, raising=False)
    path = Path(__file__).resolve().parents[3] / "fsdp_turbo/models/kimi/kimi_k31_pro/dsa.py"
    spec = importlib.util.spec_from_file_location(name + ".dsa", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    attention = module.KimiDSAAttention.__new__(module.KimiDSAAttention)
    nn.Module.__init__(attention)  # pylint: disable=unnecessary-dunder-call
    attention.train(training)
    attention.indexer = SimpleNamespace(implementation="ascendc")
    attention.indexer_loss = object()
    attention.num_heads = attention.q_head_dim = attention.kv_lora_rank = attention.qk_rope_head_dim = 2
    for projection in ("q_a_layernorm", "q_a_proj", "q_b_proj", "kv_a_layernorm"):
        setattr(attention, projection, MagicMock())
    attention.kv_a_proj_with_mqa = Mock(
        return_value=SimpleNamespace(split=lambda *args, **kwargs: (MagicMock(), MagicMock()))
    )
    attention._forward_sparse_mla = Mock(return_value="output")
    hidden = MagicMock()
    hidden.shape = (1, 3, 4)
    hidden.device = SimpleNamespace(type=device, index=0)
    with torch.set_grad_enabled(grad_enabled):
        assert attention(hidden) == "output"
    assert attention.indexer_loss is None
    assert attention._forward_sparse_mla.call_args.args[-1] is expected
