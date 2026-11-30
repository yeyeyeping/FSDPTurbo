import itertools

import pytest
import torch

from fsdp_turbo.ops import registry
from fsdp_turbo.ops.kda import chunk_kda
from fsdp_turbo.ops.registry import get_op


@pytest.mark.parametrize("disable_recompute", [None, False, True])
def test_chunk_kda_dispatches_to_registered_cpu_op(monkeypatch, disable_recompute):
    calls = []

    def fake_chunk_kda(*args, **kwargs):
        calls.append((args, kwargs))
        return "output", "final_state"

    def unexpected_backend(*args, **kwargs):
        pytest.fail("CPU input must select the CPU backend")

    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: torch.device("cuda"))
    monkeypatch.setitem(registry._BACKEND_REGISTRY["chunk_kda"]["eager"], "*", fake_chunk_kda)
    monkeypatch.setitem(registry._BACKEND_REGISTRY["chunk_kda"], "ascendc", {"npu": unexpected_backend})
    monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", {})
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})

    inputs = tuple(torch.tensor(i) for i in range(5))
    result = chunk_kda(*inputs, output_final_state=True, disable_recompute=disable_recompute)

    expected_kwargs = {"output_final_state": True}
    if disable_recompute is not None:
        expected_kwargs["disable_recompute"] = disable_recompute
    assert result == ("output", "final_state")
    assert calls == [(inputs, expected_kwargs)]


def test_chunk_kda_has_cpu_fallback():
    assert registry._BACKEND_REGISTRY["chunk_kda"]["eager"]["*"].__name__ == "chunk_kda_eager"


def test_chunk_kda_cpu_returns_expected_shapes():
    batch_size, sequence_length, head_count, key_dim, value_dim = 1, 3, 1, 2, 2
    q = torch.randn(batch_size, sequence_length, head_count, key_dim)
    k = torch.randn_like(q)
    v = torch.randn(batch_size, sequence_length, head_count, value_dim)
    g = -torch.rand_like(q)
    beta = torch.sigmoid(torch.randn(batch_size, sequence_length, head_count))

    output, final_state, intermediate_states = get_op("chunk_kda")(
        q,
        k,
        v,
        g,
        beta,
        output_final_state=True,
        return_intermediate_states=True,
        chunk_size=2,
    )

    assert output.shape == (batch_size, sequence_length, head_count, value_dim)
    assert final_state.shape == (batch_size, head_count, key_dim, value_dim)
    assert intermediate_states.shape == (batch_size, 2, head_count, key_dim, value_dim)


@pytest.mark.parametrize("packed", [False, True])
def test_eager_matches_recurrence_and_gradients(packed):
    from fsdp_turbo.ops.kda.chunk_kda_eager import chunk_kda_eager

    torch.manual_seed(17)
    shape = (1, 5, 2, 3)
    query, key, value = [torch.randn(shape, requires_grad=True) for _ in range(3)]
    gate = (-torch.rand(shape)).requires_grad_()
    beta = torch.rand(shape[:-1], requires_grad=True)
    inputs = (query, key, value, gate, beta)
    boundaries = [0, 2, 5] if packed else [0, 5]
    actual, _ = chunk_kda_eager(
        *inputs,
        scale=0.5,
        chunk_size=2,
        cu_seqlens=torch.tensor(boundaries) if packed else None,
    )
    reference = []
    for start, end in itertools.pairwise(boundaries):
        state = torch.zeros(1, 2, 3, 3)
        for token in range(start, end):
            state = state * gate[:, token].exp().unsqueeze(-1)
            delta = (value[:, token] - torch.einsum("bhk,bhkv->bhv", key[:, token], state)) * beta[:, token, :, None]
            state = state + key[:, token, :, :, None] * delta.unsqueeze(-2)
            reference.append(torch.einsum("bhk,bhkv->bhv", query[:, token] * 0.5, state))
    expected = torch.stack(reference, dim=1)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    actual_gradients = torch.autograd.grad(actual.square().sum(), inputs, retain_graph=True)
    expected_gradients = torch.autograd.grad(expected.square().sum(), inputs)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(actual_gradient, expected_gradient, atol=5e-5, rtol=5e-5)
