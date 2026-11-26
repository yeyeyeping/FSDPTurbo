"""Check DeepSeekV4 clipped activation integration against Transformers."""

from copy import deepcopy

import pytest
import torch
from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4Experts as HFExperts
from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4MLP as HFMLP

from fsdp_turbo.ops import registry
from fsdp_turbo.models.deepseek.deepseek_v4 import modeling
from fsdp_turbo.models.deepseek.deepseek_v4.adapter import build_deepseek_v4_model_args


@pytest.fixture(autouse=True)
def isolated_backend_config(monkeypatch):
    monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", {})
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})


def _reference_gate(module, packed):
    gate, up = packed.chunk(2, dim=-1)
    if module.limit is not None:
        gate = gate.clamp(max=module.limit)
        up = up.clamp(min=-module.limit, max=module.limit)
    return module.act_fn(gate) * up


def _config(backend="eager", hidden_act="silu"):
    ops = {"clipped_swiglu": backend, "rms_norm": "eager"}
    registry.set_ops_backend_config(ops)
    return DeepseekV4Config(
        hidden_size=8,
        intermediate_size=4,
        n_routed_experts=2,
        num_experts_per_tok=1,
        swiglu_limit=1.0,
        hidden_act=hidden_act,
        ops=ops,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("backend", ["ascendc", "eager"])
@pytest.mark.parametrize("shared", [True, False])
def test_model_output_and_gradients(dtype, backend, shared, monkeypatch):
    torch.manual_seed(42)
    config = _config(backend)
    actual = (modeling.DeepseekV4MLP(config) if shared else modeling.DeepseekV4Experts(config)).to(dtype)
    reference = (HFMLP(config) if shared else HFExperts(config)).to(dtype)
    for parameter in actual.parameters():
        torch.nn.init.normal_(parameter, std=0.8)
    reference.load_state_dict(actual.state_dict())
    calls = []
    original = modeling.clipped_swiglu

    def activation(inputs, limit):
        calls.append((inputs.detach(), limit))
        return original(inputs, limit)

    monkeypatch.setattr(modeling, "clipped_swiglu", activation)
    inputs = torch.randn(5, 8, dtype=dtype, requires_grad=True)
    baseline_inputs = inputs.detach().clone().requires_grad_()
    if shared:
        output, expected = actual(inputs), reference(baseline_inputs)
    else:
        indices = torch.tensor([[0], [1], [0], [1], [0]])
        weights = torch.tensor([[0.3], [0.7], [0.2], [0.6], [0.4]], dtype=dtype)
        output, expected = actual(inputs, indices, weights), reference(baseline_inputs, indices, weights)
    assert calls
    for packed, limit in calls:
        assert limit == config.swiglu_limit
        assert packed.dtype == dtype
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    upstream = torch.randn_like(output)
    output.backward(upstream)
    expected.backward(upstream)
    torch.testing.assert_close(inputs.grad, baseline_inputs.grad, rtol=0, atol=0)
    for parameter, baseline in zip(actual.parameters(), reference.parameters()):
        torch.testing.assert_close(parameter.grad, baseline.grad, rtol=0, atol=0)


def test_clipping_boundary_gradients(monkeypatch):
    expert = modeling.DeepseekV4Experts(_config())
    reference = deepcopy(expert)
    reference.apply_expert_activation = lambda packed: _reference_gate(reference, packed)
    inputs = torch.tensor([[-2.0, 1.0, 2.0, -1.0, -2.0, -1.0, 1.0, 2.0]], requires_grad=True)
    baseline = inputs.detach().clone().requires_grad_()
    calls = []
    original = modeling.clipped_swiglu

    def activation(packed, limit):
        calls.append(packed.detach().clone())
        return original(packed, limit)

    monkeypatch.setattr(modeling, "clipped_swiglu", activation)
    actual = expert._apply_gate(inputs)
    expected = reference._apply_gate(baseline)
    assert len(calls) == 1
    torch.testing.assert_close(calls[0], inputs.detach(), rtol=0, atol=0)
    actual.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(inputs.grad, baseline.grad, rtol=0, atol=0)


def test_non_silu_keeps_original_activation(monkeypatch):
    def unexpected_activation(inputs, limit):
        pytest.fail("Non-SiLU activation called clipped SwiGLU")

    monkeypatch.setattr(modeling, "clipped_swiglu", unexpected_activation)
    config = _config(hidden_act="relu")
    expert = modeling.DeepseekV4Experts(config)
    shared = modeling.DeepseekV4MLP(config)
    expert._apply_gate(torch.randn(3, 8))
    shared(torch.randn(3, 8))


def test_model_config_propagates_operator_backends():
    ops = {"clipped_swiglu": "eager", "rms_norm": "eager"}
    config = build_deepseek_v4_model_args(ops=ops)
    assert config.ops == ops and config.ops is not ops
    block = modeling.DeepseekV4SparseMoeBlock(_config(), layer_idx=0)
    assert not hasattr(block.experts, "use_fused_clipped_swiglu")
    assert not hasattr(block.shared_experts, "use_fused_clipped_swiglu")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("save_activation_output", [False, True])
def test_native_ep_preserves_fp32_activation_and_gradients(dtype, save_activation_output, tmp_path, monkeypatch):
    import torch.distributed as dist

    from fsdp_turbo.distributed.expert_parallel import utils as ep_utils

    # CPU histc does not accept integer expert indices.
    monkeypatch.setattr(ep_utils, "EP_BINCOUNT_DISPATCH", True)
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: torch.device("cpu"))
    dist.init_process_group("gloo", init_method=(tmp_path / "ep_init").as_uri(), rank=0, world_size=1)
    try:
        torch.manual_seed(42)
        expert = modeling.DeepseekV4Experts(_config()).to(dtype)
        for parameter in expert.parameters():
            torch.nn.init.normal_(parameter, std=0.8)
        expert.num_global_experts = expert.num_experts
        expert.expert_ids_per_ep_rank = torch.arange(expert.num_experts)
        baseline = deepcopy(expert)
        baseline.apply_expert_activation = lambda packed: _reference_gate(baseline, packed)
        inputs = torch.randn(5, 8, dtype=dtype, requires_grad=True)
        reference = inputs.detach().clone().requires_grad_()
        indices = torch.tensor([[0], [1], [0], [1], [0]])
        weights = torch.tensor([[0.3], [0.7], [0.2], [0.6], [0.4]], requires_grad=True)
        reference_weights = weights.detach().clone().requires_grad_()
        calls = []
        original = modeling.clipped_swiglu

        class SavedActivationOutput(torch.autograd.Function):
            """Model a backend that saves its activation output for backward."""

            @staticmethod
            def forward(ctx, value):
                output = value.clone()
                ctx.save_for_backward(output)
                return output

            @staticmethod
            def backward(ctx, grad_output):
                (output,) = ctx.saved_tensors
                return grad_output * torch.ones_like(output)

        def activation(packed, limit):
            calls.append(packed.dtype)
            output = original(packed, limit)
            return SavedActivationOutput.apply(output) if save_activation_output else output

        monkeypatch.setattr(modeling, "clipped_swiglu", activation)
        output = expert.native_eager_forward(inputs, indices, weights, ep_group=dist.group.WORLD)
        expected = baseline.native_eager_forward(reference, indices, reference_weights, ep_group=dist.group.WORLD)
        assert calls == [torch.float32]
        assert output.dtype == torch.float32
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        upstream = torch.randn_like(output)
        output.backward(upstream)
        expected.backward(upstream)
        torch.testing.assert_close(inputs.grad, reference.grad, rtol=0, atol=0)
        torch.testing.assert_close(weights.grad, reference_weights.grad, rtol=0, atol=0)
        for parameter, original_parameter in zip(expert.parameters(), baseline.parameters()):
            torch.testing.assert_close(parameter.grad, original_parameter.grad, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_invalid_backend_is_rejected():
    with pytest.raises(ValueError, match="ops.clipped_swiglu"):
        build_deepseek_v4_model_args(ops={"clipped_swiglu": "unknown"})


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_generic_ep_uses_existing_clipped_activation(dtype, monkeypatch):
    from fsdp_turbo.distributed.expert_parallel import dispatcher

    torch.manual_seed(42)
    expert = modeling.DeepseekV4Experts(_config()).to(dtype)
    for parameter in expert.parameters():
        torch.nn.init.normal_(parameter, std=0.8)
    baseline = deepcopy(expert)
    baseline.apply_expert_activation = lambda packed: _reference_gate(baseline, packed)
    inputs = torch.randn(5, 8, dtype=dtype, requires_grad=True)
    reference = inputs.detach().clone().requires_grad_()
    counts = torch.tensor([3, 2])
    calls = []
    original = modeling.clipped_swiglu

    def activation(packed, limit):
        calls.append((packed.dtype, limit))
        return original(packed, limit)

    monkeypatch.setattr(modeling, "clipped_swiglu", activation)
    output = dispatcher.experts_computation(
        inputs,
        counts,
        expert.gate_up_proj,
        expert.down_proj,
        fused=False,
        act_limit=expert.limit,
        weight_owner=expert,
    )
    expected = dispatcher.experts_computation(
        reference,
        counts,
        baseline.gate_up_proj,
        baseline.down_proj,
        fused=False,
        act_limit=baseline.limit,
        weight_owner=baseline,
    )
    assert calls == [(dtype, expert.limit)]
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    upstream = torch.randn_like(output)
    output.backward(upstream)
    expected.backward(upstream)
    torch.testing.assert_close(inputs.grad, reference.grad, rtol=0, atol=0)
    for parameter, original_parameter in zip(expert.parameters(), baseline.parameters()):
        torch.testing.assert_close(parameter.grad, original_parameter.grad, rtol=0, atol=0)
