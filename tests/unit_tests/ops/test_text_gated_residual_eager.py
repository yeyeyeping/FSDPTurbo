# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Parity tests for the text gated residual operator.

The reference below repeats the stock hyper-connection math (grouped RMSNorm
with the ``1 + gamma`` convention, low-rank stream mixing, optional injection)
so the fused path and the portable implementation are checked against the same
definition. Runs on CPU.
"""

import pytest
import torch
import torch.nn.functional as F

from fsdp_turbo.ops.text_gated_residual import text_gated_residual
from fsdp_turbo.ops.registry import set_ops_backend_config


@pytest.fixture(autouse=True)
def _reset_backend_config():
    yield
    set_ops_backend_config({})


def _reference(x, gamma, w_down, w_up, w_gate=None, *, hc_count, hidden_size, eps=1e-6):
    grouped = x.reshape(*x.shape[:-1], -1, hidden_size)
    z = grouped.float()
    normed = (z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + eps)).flatten(-2)
    normed = (normed * (1.0 + gamma.float())).type_as(x)
    weights = torch.sigmoid(F.linear(F.silu(F.linear(normed, w_down) / hc_count), w_up))
    streams = normed.unflatten(-1, (hc_count, hidden_size))
    mixed = (weights.unflatten(-1, (hc_count, hidden_size)) * streams).mean(dim=-2)
    if w_gate is None:
        return mixed
    injection = 2 * torch.sigmoid(F.linear(normed, w_gate) / hc_count)
    return mixed, x, injection


def _inputs(batch=2, seq=3, hc_count=2, hidden_size=8, lowrank=4, dtype=torch.float32):
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(batch, seq, hc_count * hidden_size, generator=generator, dtype=dtype)
    gamma = torch.zeros(hc_count * hidden_size, dtype=dtype)
    w_down = torch.randn(lowrank, hc_count * hidden_size, generator=generator, dtype=dtype) * 0.1
    w_up = torch.randn(hc_count * hidden_size, lowrank, generator=generator, dtype=dtype) * 0.1
    w_gate = torch.randn(hc_count, hc_count * hidden_size, generator=generator, dtype=dtype) * 0.1
    return x, gamma, w_down, w_up, w_gate


@pytest.mark.parametrize("use_combine", [False, True])
def test_eager_matches_reference(use_combine):
    x, gamma, w_down, w_up, w_gate = _inputs()
    expected = _reference(x, gamma, w_down, w_up, w_gate if use_combine else None, hc_count=2, hidden_size=8)
    actual = text_gated_residual(
        x,
        gamma,
        w_down,
        w_up,
        w_gate if use_combine else None,
        hc_count=2,
        hidden_size=8,
    )
    if use_combine:
        for got, want in zip(actual, expected):
            assert torch.allclose(got, want, atol=1e-6)
    else:
        assert torch.allclose(actual, expected, atol=1e-6)


def test_gradients_match_reference():
    x, gamma, w_down, w_up, w_gate = _inputs()
    tensors = [t.clone().requires_grad_(True) for t in (x, gamma, w_down, w_up, w_gate)]
    expected = _reference(*tensors, hc_count=2, hidden_size=8)
    sum(t.sum() for t in expected).backward()
    expected_grads = [t.grad.clone() for t in tensors]

    tensors = [t.clone().detach().requires_grad_(True) for t in (x, gamma, w_down, w_up, w_gate)]
    actual = text_gated_residual(*tensors, hc_count=2, hidden_size=8)
    sum(t.sum() for t in actual).backward()
    for got, want in zip((t.grad for t in tensors), expected_grads):
        assert torch.allclose(got, want, atol=1e-6)


def test_configured_unavailable_backend_falls_back_when_enabled():
    x, gamma, w_down, w_up, w_gate = _inputs()
    set_ops_backend_config(
        {
            "text_gated_residual": "ascendc",
            "config": {"enable_fallback": ["text_gated_residual"]},
        }
    )
    actual = text_gated_residual(x, gamma, w_down, w_up, w_gate, hc_count=2, hidden_size=8)
    set_ops_backend_config({})
    expected = text_gated_residual(x, gamma, w_down, w_up, w_gate, hc_count=2, hidden_size=8)
    for got, want in zip(actual, expected):
        assert torch.allclose(got, want, atol=1e-6)


def test_rejects_unknown_operator():
    with pytest.raises(TypeError):
        set_ops_backend_config({"not_an_operator": "eager"})
