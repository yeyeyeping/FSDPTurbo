"""Check model-owned RMSNorm dispatch against stock DeepSeek-V4 arithmetic."""

import os
from copy import deepcopy

import pytest
import torch
from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4RMSNorm as HFRMSNorm

from fsdp_turbo.ops import registry
from fsdp_turbo.models.deepseek.deepseek_v4 import modeling
from fsdp_turbo.models.deepseek.deepseek_v4.adapter import build_deepseek_v4_model_args


@pytest.fixture(autouse=True)
def isolated_backend_config(monkeypatch):
    monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", {})
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})


def _config(backend="ascendc", **overrides):
    values = dict(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=8,
        moe_intermediate_size=8,
        num_hidden_layers=3,
        layer_types=["sliding_attention", "compressed_sparse_attention", "heavily_compressed_attention"],
        num_attention_heads=2,
        head_dim=8,
        q_lora_rank=8,
        o_lora_rank=4,
        o_groups=1,
        index_n_heads=2,
        index_head_dim=8,
        index_topk=2,
        sliding_window=4,
        partial_rotary_factor=0.5,
        hc_mult=2,
        n_routed_experts=2,
        num_experts_per_tok=1,
        n_shared_experts=1,
        num_hash_layers=0,
        ops={"rms_norm": backend, "clipped_swiglu": "eager"},
        use_fused_lightning_indexer=False,
        indexer_loss_coeff=0.0,
    )
    values.update(overrides)
    config = modeling.DeepseekV4Config(**values)
    config._attn_implementation = "eager"
    return config


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("eps", [1e-6, 1e-3])
@pytest.mark.parametrize("backend", ["eager", "ascendc"])
def test_norm_matches_stock_output_and_gradients(dtype, eps, backend, monkeypatch):
    registry.set_ops_backend_config({"rms_norm": backend})
    torch.manual_seed(123)
    actual = modeling.DeepseekV4RMSNorm(16, eps=eps)
    with torch.no_grad():
        actual.weight.copy_(torch.linspace(0.17, 1.83, 16))
    reference = HFRMSNorm(16, eps=eps)
    reference.load_state_dict(actual.state_dict())
    parameter = actual.weight
    calls = []
    original = modeling.rms_norm

    def operator(value, weight, epsilon):
        calls.append((value.dtype, weight.dtype, epsilon))
        return original(value, weight, epsilon)

    monkeypatch.setattr(modeling, "rms_norm", operator)
    value = torch.randn(2, 16, 3, dtype=dtype).transpose(1, 2).requires_grad_()
    baseline_value = value.detach().clone().requires_grad_()
    output = actual(value)
    expected = reference(baseline_value)
    assert calls == [(torch.float32, torch.float32, eps)]
    assert output.dtype == dtype
    assert actual.weight is parameter and actual.weight.dtype == torch.float32
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    gradient = torch.randn_like(output)
    output.backward(gradient)
    expected.backward(gradient)
    torch.testing.assert_close(value.grad, baseline_value.grad, rtol=0, atol=0)
    torch.testing.assert_close(actual.weight.grad, reference.weight.grad, rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["eager", "ascendc"])
@pytest.mark.parametrize("mtp_layers", [0, 2])
def test_all_weighted_norms_use_shared_operator(backend, mtp_layers):
    model = modeling.DeepseekV4ForCausalLM(_config(backend, num_nextn_predict_layers=mtp_layers))
    norms = {name: module for name, module in model.named_modules() if isinstance(module, HFRMSNorm)}
    assert "model.norm" in norms
    assert "model.layers.1.self_attn.compressor.indexer.kv_norm" in norms
    assert "model.layers.2.self_attn.compressor.kv_norm" in norms
    assert all(isinstance(module, modeling.DeepseekV4RMSNorm) for module in norms.values())
    if mtp_layers:
        assert "mtp.enorm" in norms and "mtp.hnorm" in norms and "mtp.final_layernorm" in norms
        assert "mtp.additional_projections.4.enorm" in norms
        assert "mtp.layers.4.layer.input_layernorm" in norms


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mtp_layers", [0, 2])
def test_model_loss_and_parameter_gradients_match_disabled_path(dtype, mtp_layers):
    torch.manual_seed(31)
    model = modeling.DeepseekV4ForCausalLM(
        _config(num_hidden_layers=1, layer_types=["sliding_attention"], num_nextn_predict_layers=mtp_layers)
    ).to(dtype)
    reference = deepcopy(model)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    output = model(input_ids=ids, labels=ids, use_cache=False)
    actual_total = output.loss + sum(output.mtp_loss or [] if mtp_layers else [])
    actual_total.backward()
    registry.set_ops_backend_config({"rms_norm": "eager", "clipped_swiglu": "eager"})
    expected = reference(input_ids=ids, labels=ids, use_cache=False)
    torch.testing.assert_close(output.logits, expected.logits, rtol=0, atol=0)
    torch.testing.assert_close(output.loss, expected.loss, rtol=0, atol=0)
    if mtp_layers:
        assert len(output.mtp_loss) == len(expected.mtp_loss) == mtp_layers
        for actual_loss, expected_loss in zip(output.mtp_loss, expected.mtp_loss):
            torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
    (expected.loss + sum(expected.mtp_loss or [] if mtp_layers else [])).backward()
    for (name, parameter), (baseline_name, baseline) in zip(model.named_parameters(), reference.named_parameters()):
        assert name == baseline_name
        assert (parameter.grad is None) == (baseline.grad is None)
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, baseline.grad, rtol=0, atol=0)


def test_builder_validates_operator_backends():
    assert build_deepseek_v4_model_args().ops == {}
    ops = {"rms_norm": "eager"}
    assert build_deepseek_v4_model_args(ops=ops).ops == ops
    with pytest.raises(ValueError, match="ops.rms_norm"):
        build_deepseek_v4_model_args(ops={"rms_norm": "unknown"})


@pytest.mark.skipif(os.environ.get("RUN_NPU_TESTS") != "1", reason="requires an idle NPU")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("fp32_weight", [False, True])
def test_npu_norm_preserves_output_dtype_and_matches_gradients(dtype, fp32_weight):
    registry.set_ops_backend_config({"rms_norm": "ascendc"})
    device = torch.accelerator.current_accelerator()
    assert device is not None and device.type == "npu"
    torch.manual_seed(29)
    weight_dtype = torch.float32 if fp32_weight else dtype
    actual = modeling.DeepseekV4RMSNorm(16, eps=1e-6).to(device=device, dtype=weight_dtype)
    reference = HFRMSNorm(16, eps=1e-6).to(dtype=weight_dtype)
    with torch.no_grad():
        reference.weight.copy_(torch.linspace(0.17, 1.83, 16))
        actual.weight.copy_(reference.weight.to(device))
    parameter = actual.weight
    source = torch.randn(2, 3, 16, dtype=dtype)
    value = source.to(device).requires_grad_()
    baseline = source.clone().requires_grad_()
    output = actual(value)
    expected = reference(baseline)
    assert output.dtype == dtype and actual.weight is parameter and actual.weight.dtype == weight_dtype
    gradient = torch.randn_like(expected)
    output.backward(gradient.to(device))
    expected.backward(gradient)
    rtol, atol = (2e-5, 2e-5) if dtype == torch.float32 else (1e-2, 1e-2)
    torch.testing.assert_close(output.cpu(), expected, rtol=rtol, atol=atol)
    torch.testing.assert_close(value.grad.cpu(), baseline.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(actual.weight.grad.cpu(), reference.weight.grad, rtol=rtol, atol=atol)
