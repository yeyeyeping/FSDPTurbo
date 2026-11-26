# Copyright 2026 Huawei Technologies Co., Ltd.
"""Check V4 mHC semantics, decoder gradients and checkpoint compatibility."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch.utils.checkpoint import checkpoint
from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4DecoderLayer as HFDeepseekV4DecoderLayer,
    DeepseekV4HyperConnection as HFDeepseekV4HyperConnection,
)

from fsdp_turbo.fsdp_turbo_config import load_config_from_yaml
from fsdp_turbo.models.deepseek.deepseek_v4.adapter import build_deepseek_v4_model_args
from fsdp_turbo.models.deepseek.deepseek_v4.modeling import (
    DeepseekV4DecoderLayer,
    DeepseekV4ForCausalLM,
    DeepseekV4HyperConnection,
    DeepseekV4Model,
)
from fsdp_turbo.ops import registry
from fsdp_turbo.ops.mhc import mhc_post
from fsdp_turbo.ops.registry import set_ops_backend_config


@pytest.fixture(autouse=True)
def eager_backends():
    set_ops_backend_config({"mhc_pre_sinkhorn": "eager", "mhc_post": "eager"})
    yield
    set_ops_backend_config({})


def _config():
    return DeepseekV4Config(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        q_lora_rank=8,
        qk_rope_head_dim=4,
        o_groups=1,
        o_lora_rank=8,
        moe_intermediate_size=16,
        n_routed_experts=2,
        num_experts_per_tok=1,
        n_shared_experts=1,
        layer_types=["sliding_attention"],
        mlp_layer_types=["moe"],
        num_nextn_predict_layers=1,
        use_fused_rmsnorm=False,
        use_fused_lightning_indexer=False,
        indexer_loss_coeff=0.0,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_current_pre_collapse_matches_transformers_outputs_and_gradients(dtype):
    torch.manual_seed(42)
    config = _config()
    reference = HFDeepseekV4HyperConnection(config).to(dtype)
    for parameter in reference.parameters():
        torch.nn.init.uniform_(parameter, -0.5, 0.5)
    fused = DeepseekV4HyperConnection(config).to(dtype)
    fused.load_state_dict(reference.state_dict(), strict=True)
    inputs = torch.randn(2, 5, 4, config.hidden_size, dtype=dtype, requires_grad=True)
    reference_inputs = inputs.detach().clone().requires_grad_()
    actual = fused(inputs)
    expected = reference(reference_inputs)
    for output, reference_output in zip(actual, expected, strict=True):
        torch.testing.assert_close(output, reference_output, rtol=2e-5, atol=2e-6)
    upstream = tuple(torch.randn_like(output) for output in actual)
    actual_gradients = torch.autograd.grad(actual, (inputs, *fused.parameters()), upstream)
    expected_gradients = torch.autograd.grad(expected, (reference_inputs, *reference.parameters()), upstream)
    tolerance = 1e-2 if dtype == torch.bfloat16 else 2e-5
    for gradient, reference_gradient in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(gradient, reference_gradient, rtol=tolerance, atol=tolerance * 0.1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_decoder_loss_and_grad_norm_match_and_recompute_is_consistent(dtype):
    torch.manual_seed(123)
    config = _config()
    reference = DeepseekV4ForCausalLM(config).to(dtype).model.layers[0]
    stock_attn_hc = HFDeepseekV4HyperConnection(config).to(dtype)
    stock_attn_hc.load_state_dict(reference.attn_hc.state_dict(), strict=True)
    stock_ffn_hc = HFDeepseekV4HyperConnection(config).to(dtype)
    stock_ffn_hc.load_state_dict(reference.ffn_hc.state_dict(), strict=True)
    reference.attn_hc = stock_attn_hc
    reference.ffn_hc = stock_ffn_hc
    fused = DeepseekV4DecoderLayer(_config(), 0).to(dtype)
    fused.load_state_dict(reference.state_dict(), strict=True)
    # Nonuniform streams and asymmetric mixers expose a reversed residual axis.
    with torch.no_grad():
        for connection in (reference.attn_hc, reference.ffn_hc):
            connection.scale.fill_(0.3)
            connection.base.uniform_(-0.5, 0.5)
        fused.load_state_dict(reference.state_dict(), strict=True)
    inputs = torch.randn(1, 5, 4, 16, dtype=dtype, requires_grad=True)
    reference_inputs = inputs.detach().clone().requires_grad_()
    positions = torch.arange(5).unsqueeze(0)
    embeddings = {"main": (torch.ones(1, 5, 4, dtype=dtype), torch.zeros(1, 5, 4, dtype=dtype))}
    kwargs = {"position_ids": positions, "position_embeddings": embeddings, "attention_mask": None}
    actual = fused(inputs, **kwargs)
    expected = HFDeepseekV4DecoderLayer.forward(reference, reference_inputs, **kwargs)
    tolerance = 3e-2 if dtype == torch.bfloat16 else 2e-5
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance * 0.1)
    loss = actual.float().square().mean()
    reference_loss = expected.float().square().mean()
    loss.backward()
    reference_loss.backward()
    actual_norm = torch.stack([parameter.grad.float().square().sum() for parameter in fused.parameters()]).sum().sqrt()
    expected_norm = (
        torch.stack([parameter.grad.float().square().sum() for parameter in reference.parameters()]).sum().sqrt()
    )
    torch.testing.assert_close(loss, reference_loss, rtol=tolerance, atol=1e-6)
    torch.testing.assert_close(actual_norm, expected_norm, rtol=tolerance, atol=1e-6)
    for name, parameter in fused.named_parameters():
        if "_hc." in name:
            assert parameter.grad is not None and parameter.grad.float().norm() > 0
    recomputed = deepcopy(fused)
    recomputed.zero_grad(set_to_none=True)
    checkpoint_inputs = inputs.detach().clone().requires_grad_()
    output = checkpoint(lambda streams: recomputed(streams, **kwargs), checkpoint_inputs, use_reentrant=False)
    output.float().square().mean().backward()
    torch.testing.assert_close(output, actual, rtol=0, atol=0)
    torch.testing.assert_close(checkpoint_inputs.grad, inputs.grad, rtol=0, atol=0)
    for parameter, original in zip(recomputed.parameters(), fused.parameters(), strict=True):
        torch.testing.assert_close(parameter.grad, original.grad, rtol=0, atol=0)


def test_model_config_mtp_and_state_dict_compatibility():
    selected_backends = dict(registry._OPS_BACKEND_CONFIG)
    args = build_deepseek_v4_model_args()
    assert "use_fused_mhc" not in args.to_dict()
    assert "ops" not in args.to_dict()
    assert registry._OPS_BACKEND_CONFIG == selected_backends
    with torch.device("meta"):
        reference = DeepseekV4ForCausalLM(_config())
        fused = DeepseekV4ForCausalLM(_config())
        for layer in (reference.model.layers[0], reference.mtp.layers["1"].layer):
            layer.attn_hc = HFDeepseekV4HyperConnection(_config())
            layer.ffn_hc = HFDeepseekV4HyperConnection(_config())
    assert reference.state_dict().keys() == fused.state_dict().keys()
    for layer in (fused.model.layers[0], fused.mtp.layers["1"].layer):
        assert isinstance(layer.attn_hc, DeepseekV4HyperConnection)
        assert isinstance(layer.ffn_hc, DeepseekV4HyperConnection)
    # Require the exact HF class because the fused implementation is also its subclass.
    # pylint: disable-next=unidiomatic-typecheck
    assert type(reference.model.layers[0].attn_hc) is HFDeepseekV4HyperConnection


@pytest.mark.parametrize("model_class", [DeepseekV4Model, DeepseekV4ForCausalLM])
@pytest.mark.parametrize(
    "model_ops",
    [None, {}, {"mhc_pre_sinkhorn": "eager", "mhc_post": "eager"}, {"mhc_post": "tilekernels"}],
    ids=["missing", "empty", "same-backend", "different-backend"],
)
def test_model_construction_preserves_backend_selection_and_cache(model_class, model_ops):
    with torch.device("meta"):
        DeepseekV4ForCausalLM(_config())
    inputs = (torch.ones(1, 1, 16), torch.ones(1, 1, 4, 16), torch.ones(1, 1, 4), torch.eye(4)[None, None])
    expected = mhc_post(*inputs)
    selected_backends = dict(registry._OPS_BACKEND_CONFIG)
    cached_post = dict(registry._CALLABLE_CACHE["mhc_post"])
    config = _config()
    if model_ops is not None:
        config.ops = model_ops
    with torch.device("meta"):
        model_class(config)
    assert registry._OPS_BACKEND_CONFIG == selected_backends
    assert registry._CALLABLE_CACHE["mhc_post"] == cached_post
    torch.testing.assert_close(mhc_post(*inputs), expected, rtol=0, atol=0)


@pytest.mark.parametrize("filename", ["config.yaml", "config_train.yaml"])
def test_example_yaml_uses_mhc_without_a_model_switch(filename):
    path = Path(__file__).resolve().parents[3] / "examples" / "deepseekv4" / filename
    config = load_config_from_yaml(path)
    assert not hasattr(config.model, "enable_mhc")
    assert config.ops["mhc_pre_sinkhorn"] == "ascendc"
    assert config.ops["mhc_post"] == "ascendc"
    set_ops_backend_config(config.ops)
    assert registry._OPS_BACKEND_CONFIG == config.ops
    with torch.device("meta"):
        model = DeepseekV4ForCausalLM(_config())
    for layer in (model.model.layers[0], model.mtp.layers["1"].layer):
        assert isinstance(layer.attn_hc, DeepseekV4HyperConnection)
        assert isinstance(layer.ffn_hc, DeepseekV4HyperConnection)
    assert registry._OPS_BACKEND_CONFIG == config.ops
