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
import pytest
import torch
from fsdp_turbo.ops.text_gated_residual import text_gated_residual
from fsdp_turbo.ops.text_gated_residual.text_gated_residual_eager import text_gated_residual_eager
from fsdp_turbo.ops.registry import set_ops_backend_config
from fsdp_turbo.utils.device import set_accelerator_compatible

pytest.importorskip("triton")

try:
    set_accelerator_compatible()
except RuntimeError:
    pass
acc = torch.accelerator.current_accelerator()
pytestmark = pytest.mark.skipif(acc is None or acc.type != "npu", reason="requires NPU")


@pytest.fixture(autouse=True)
def _select_triton_backend():
    set_ops_backend_config({"text_gated_residual": "triton"})
    yield
    set_ops_backend_config({})


def inputs(with_gate):
    torch.manual_seed(42)
    device = acc.type
    values = [
        torch.randn(8, 256, dtype=torch.bfloat16, device=device),
        torch.randn(256, dtype=torch.bfloat16, device=device) * 0.1,
        torch.randn(16, 256, dtype=torch.bfloat16, device=device) * 0.05,
        torch.randn(256, 16, dtype=torch.bfloat16, device=device) * 0.05,
    ]
    if with_gate:
        values.append(torch.randn(4, 256, dtype=torch.bfloat16, device=device) * 0.05)
    for value in values:
        value.requires_grad_(True)
    return values


@pytest.mark.parametrize("with_gate", [False, True])
def test_triton_matches_eager(with_gate):
    values = inputs(with_gate)
    refs = [value.detach().clone().requires_grad_(True) for value in values]
    gate = values[4] if with_gate else None
    ref_gate = refs[4] if with_gate else None
    kwargs = dict(hc_count=4, hidden_size=64, eps=1e-6)
    actual = text_gated_residual(*values[:4], gate, **kwargs)
    expected = text_gated_residual_eager(*refs[:4], ref_gate, **kwargs)
    if not with_gate:
        actual, expected = (actual,), (expected,)
    for got, ref in zip((actual[0], *actual[2:]), (expected[0], *expected[2:])):
        torch.testing.assert_close(got, ref, rtol=3e-2, atol=3e-2)
    loss = actual[0].float().square().mean()
    ref_loss = expected[0].float().square().mean()
    if with_gate:
        loss = loss + actual[2].float().square().mean()
        ref_loss = ref_loss + expected[2].float().square().mean()
    loss.backward()
    ref_loss.backward()
    for value, ref in zip(values, refs):
        torch.testing.assert_close(value.grad, ref.grad, rtol=3e-2, atol=3e-2)
