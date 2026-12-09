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

"""Region attention outputs and caller-controlled gradient recording."""

import pytest
import torch

from fsdp_turbo.ops.csa_compress_regions import csa_compress_regions
from fsdp_turbo.ops.region_attention_logsumexp import region_attention_logsumexp


def test_csa_complete_regions_leave_tail_gradient_zero():
    keys = torch.arange(10.0).reshape(5, 1, 2).requires_grad_()
    logits = torch.zeros_like(keys, requires_grad=True)
    summary = csa_compress_regions(keys, logits, region_size=2)
    torch.testing.assert_close(summary, torch.tensor([[[1.0, 2.0]], [[5.0, 6.0]]]))

    summary.sum().backward()
    expected_key_grad = torch.full_like(keys, 0.5)
    expected_key_grad[-1] = 0
    expected_logit_grad = torch.tensor([-0.5, 0.5, -0.5, 0.5, 0.0]).reshape(-1, 1, 1).expand_as(logits)
    torch.testing.assert_close(keys.grad, expected_key_grad)
    torch.testing.assert_close(logits.grad, expected_logit_grad)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('query_start', [0, 3, 6])
@pytest.mark.parametrize('record_grad', [False, True])
def test_region_logsumexp_keeps_causal_mask_fp32_and_respects_grad_mode(dtype, query_start, record_grad):
    torch.manual_seed(7)
    query = torch.randn(3, 2, 4, 8, dtype=dtype, requires_grad=True)
    keys = torch.randn(4, 2, 2, 8, dtype=dtype, requires_grad=True)
    expected = torch.einsum('cghd,rtgd->cghrt', query.detach().float(), keys.detach().float()).logsumexp((2, 4))
    visible = torch.arange(4)[None, :] < (query_start + torch.arange(3)[:, None]) // 2
    expected = expected.masked_fill(~visible[:, None, :], -torch.inf)
    with torch.set_grad_enabled(record_grad):
        actual = region_attention_logsumexp(query, keys, query_start)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert actual.dtype == torch.float32
    assert actual.requires_grad == record_grad
