"""DeepSeek-V4 RoPE integration preserves stock outputs and gradients."""

import copy
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4Attention as ReferenceAttention,
    DeepseekV4RotaryEmbedding,
    apply_rotary_pos_emb as reference_rotary,
    eager_attention_forward,
)

from fsdp_turbo.models.deepseek.deepseek_v4 import modeling
from fsdp_turbo.models.deepseek.deepseek_v4.context_parallel import deepseek_v4_cp_attention_forward


class _NpuLayoutInput:
    """Expose NPU device metadata while checking layout with host tensors."""

    device = SimpleNamespace(type="npu")

    def __init__(self, tensor):
        self.tensor = tensor

    def __getitem__(self, selection):
        return self.tensor[selection]


def test_v4_layout_matches_existing_rope_interface():
    """The model passes BSND inputs and broadcast coefficients to the existing RoPE op."""
    value = torch.randn(1, 64, 8, 512)
    angles = torch.randn(1, 8, 32)

    def check_layout(x, cos, sin, *, interleaved):
        assert interleaved
        assert x.shape == (1, 8, 64, 64)
        assert cos.shape == sin.shape == (1, 8, 1, 32)
        return x

    with mock.patch.object(modeling, "rope", side_effect=check_layout) as operator:
        output = modeling.apply_rotary_pos_emb(_NpuLayoutInput(value), angles.cos(), angles.sin())
    operator.assert_called_once()
    assert torch.equal(output, value)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("inverse", [False, True])
def test_partial_rotation_preserves_input_and_matches_stock_gradient(dtype, inverse):
    torch.manual_seed(19)
    value = torch.randn(2, 4, 7, 16, dtype=dtype, requires_grad=True)
    original = value.detach().clone()
    reference_input = value.detach().clone().requires_grad_()
    angles = torch.randn(2, 7, 4)
    cos, sin = angles.cos(), angles.sin()
    if inverse:
        sin = -sin
    with mock.patch.object(modeling, "rope", side_effect=AssertionError("Non-NPU input called the NPU RoPE wrapper")):
        output = modeling.apply_rotary_pos_emb(value, cos, sin)
    expected = reference_rotary(reference_input, cos, sin)
    assert torch.equal(value, original)
    assert torch.equal(output[..., :8], value[..., :8])
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    upstream = torch.randn_like(output)
    output.backward(upstream)
    expected.backward(upstream)
    torch.testing.assert_close(value.grad, reference_input.grad, rtol=0, atol=0)
    assert torch.equal(value.grad[..., :8], upstream[..., :8])


@pytest.mark.parametrize(
    "layer_type",
    [
        "sliding_attention",
        "compressed_sparse_attention",
        "heavily_compressed_attention",
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_attention_and_cp_use_stock_rope_and_preserve_loss_and_gradients(layer_type, dtype):
    torch.manual_seed(356)
    config = DeepseekV4Config(
        hidden_size=32,
        num_hidden_layers=1,
        layer_types=[layer_type],
        num_attention_heads=4,
        head_dim=16,
        q_lora_rank=16,
        o_lora_rank=8,
        o_groups=2,
        index_n_heads=2,
        index_head_dim=16,
        index_topk=2,
        sliding_window=3,
        partial_rotary_factor=0.5,
    )
    config._attn_implementation = "eager"
    attention = modeling.DeepseekV4Attention(config, 0).to(dtype)
    with torch.no_grad():
        for name, parameter in attention.named_parameters():
            if name.endswith("norm.weight"):
                parameter.fill_(1)
            else:
                parameter.normal_(std=0.1)
    reference = ReferenceAttention(config, 0).to(dtype)
    reference.load_state_dict(attention.state_dict())
    cp_attention = copy.deepcopy(attention)
    length = 256 if layer_type == "heavily_compressed_attention" else 12
    value = torch.randn(2, length, 32, dtype=dtype, requires_grad=True)
    reference_input = value.detach().clone().requires_grad_()
    cp_input = value.detach().clone().requires_grad_()
    positions = torch.arange(length).unsqueeze(0).expand(2, -1)
    embedding = DeepseekV4RotaryEmbedding(config)
    coefficients = {name: embedding(value, positions, layer_type=name) for name in ("main", "compress")}
    allowed = (positions[0][None, :] <= positions[0][:, None]) & (
        positions[0][None, :] > positions[0][:, None] - config.sliding_window
    )
    mask = value.new_zeros(2, 1, length, length).masked_fill(~allowed, torch.finfo(dtype).min)
    expected, _ = reference(reference_input, coefficients, positions, mask)
    with mock.patch.object(
        modeling, "rope", side_effect=AssertionError("Non-NPU attention called the RoPE op")
    ) as operator:
        output, _ = attention(value, coefficients, positions, mask)
        operator.assert_not_called()

        def gathered_attention(module, query, key, value, attention_mask, **kwargs):
            compressed = kwargs.pop("_fsdp_turbo_prepared_compressed_kv")
            if compressed is not None:
                key = torch.cat((key, compressed), dim=2)
            return eager_attention_forward(module, query, key, key, attention_mask, **kwargs)

        with mock.patch.object(modeling.ALL_ATTENTION_FUNCTIONS, "get_interface", return_value=gathered_attention):
            cp_output, _ = deepseek_v4_cp_attention_forward(
                cp_attention,
                cp_input,
                coefficients,
                torch.arange(length),
                {"position_ids": positions, "attention_mask": None},
                None,
                lambda tensor, group, dim: tensor,
                {},
            )
    operator.assert_not_called()
    tolerance = 0 if dtype == torch.float32 else 2e-3
    torch.testing.assert_close(output, expected, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(cp_output, expected, rtol=tolerance, atol=tolerance)
    loss, expected_loss, cp_loss = (tensor.float().square().mean() for tensor in (output, expected, cp_output))
    torch.testing.assert_close(loss, expected_loss, rtol=tolerance, atol=tolerance)
    loss.backward()
    expected_loss.backward()
    cp_loss.backward()
    torch.testing.assert_close(value.grad, reference_input.grad, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(cp_input.grad, reference_input.grad, rtol=tolerance, atol=tolerance)
    for (_, parameter), (_, reference_parameter) in zip(attention.named_parameters(), reference.named_parameters()):
        if reference_parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, reference_parameter.grad, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("mode", ["indexer_loss", "fused_indexer", "both"])
def test_upstream_indexer_paths_keep_stock_rope_and_auxiliary_gradients(mode):
    """Upstream indexer options must retain their objective after the merge."""
    torch.manual_seed(357)
    config = DeepseekV4Config(
        hidden_size=32,
        num_hidden_layers=1,
        layer_types=["compressed_sparse_attention"],
        num_attention_heads=4,
        head_dim=16,
        q_lora_rank=16,
        o_lora_rank=8,
        o_groups=2,
        index_n_heads=2,
        index_head_dim=16,
        index_topk=2,
        sliding_window=3,
        partial_rotary_factor=0.5,
    )
    config._attn_implementation = "eager"
    config.indexer_loss_coeff = 0.2 if mode != "fused_indexer" else 0.0
    config.ops = {"lightning_indexer_v2": "ascendc" if mode != "indexer_loss" else "eager"}
    attention = modeling.DeepseekV4Attention(config, 0).train()
    with torch.no_grad():
        for name, parameter in attention.named_parameters():
            if name.endswith("norm.weight"):
                parameter.fill_(1)
            else:
                parameter.normal_(std=0.1)
    reference = copy.deepcopy(attention)
    value = torch.randn(1, 16, 32, requires_grad=True)
    reference_input = value.detach().clone().requires_grad_()
    positions = torch.arange(16).unsqueeze(0)
    embedding = DeepseekV4RotaryEmbedding(config)
    coefficients = {name: embedding(value, positions, layer_type=name) for name in ("main", "compress")}
    allowed = (positions[0][None, :] <= positions[0][:, None]) & (
        positions[0][None, :] > positions[0][:, None] - config.sliding_window
    )
    mask = value.new_zeros(1, 1, 16, 16).masked_fill(~allowed, torch.finfo(value.dtype).min)
    with (
        modeling.collect_indexer_losses() as objectives,
        mock.patch.object(
            modeling, "rope", side_effect=AssertionError("Non-NPU indexer called the RoPE op")
        ) as operator,
    ):
        output, _ = attention(value, coefficients, positions, mask)
    operator.assert_not_called()
    with (
        modeling.collect_indexer_losses() as reference_objectives,
        mock.patch.object(modeling, "apply_rotary_pos_emb", reference_rotary),
    ):
        expected, _ = reference(reference_input, coefficients, positions, mask)
    assert len(objectives) == len(reference_objectives) == int(bool(config.indexer_loss_coeff))
    torch.testing.assert_close(output, expected)
    loss = output.square().mean()
    expected_loss = expected.square().mean()
    if objectives:
        assert torch.isfinite(objectives[0]) and objectives[0].requires_grad
        torch.testing.assert_close(objectives[0], reference_objectives[0])
        loss = loss + objectives[0]
        expected_loss = expected_loss + reference_objectives[0]
    loss.backward()
    expected_loss.backward()
    torch.testing.assert_close(value.grad, reference_input.grad)
    for (_, parameter), (_, reference_parameter) in zip(attention.named_parameters(), reference.named_parameters()):
        if reference_parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, reference_parameter.grad)
    if objectives:
        gradient = attention.compressor.indexer.q_b_proj.weight.grad
        assert gradient is not None and torch.isfinite(gradient).all() and gradient.norm() > 0


def test_fused_indexer_loss_keeps_context_and_operator_arguments():
    """Verify the fused-loss branch on host tensors without invoking native kernels."""
    hidden_states = SimpleNamespace(device=SimpleNamespace(type="npu"), shape=(1, 8, 8))
    query = torch.randn(1, 2, 8, 4)
    key_value = torch.randn(1, 1, 8, 4)
    compressed = torch.randn(1, 1, 2, 4)
    indices = torch.zeros(1, 8, 1, dtype=torch.int32)
    indexer_inputs = (torch.randn(1, 8, 2, 4), torch.randn(1, 2, 4), torch.randn(1, 8, 2))
    compressor = mock.Mock(return_value=(compressed, indices, indexer_inputs))
    compressor.compress_rate = 4
    context = modeling.AttentionIndexerLoss(torch.zeros(()), 0.2, 0.2)
    module = SimpleNamespace(
        config=SimpleNamespace(
            use_sparse_flash_attn=True,
            ops={"lightning_indexer_v2": "ascendc"},
            indexer_loss_coeff=0.2,
            o_groups=1,
        ),
        training=True,
        layer_type="compressed_sparse_attention",
        head_dim=4,
        rope_layer_type="compress",
        q_a_norm=lambda value: value,
        q_a_proj=lambda value: torch.zeros(1, 8, 8),
        q_b_proj=lambda value: query.transpose(1, 2).contiguous().view(1, 8, 8),
        q_b_norm=lambda value: value,
        kv_norm=lambda value: value,
        kv_proj=lambda value: key_value.transpose(1, 2).contiguous().view(1, 8, 4),
        compressor=compressor,
        layer_idx=0,
        scaling=0.5,
        attention_dropout=0.0,
        o_a_proj=lambda value: value,
        o_b_proj=lambda value: value,
        attach_indexer_objective=mock.Mock(),
    )
    bridge = mock.Mock(return_value=(query.transpose(1, 2), None))
    coefficients = {"compress": (torch.ones(1, 8, 2), torch.zeros(1, 8, 2))}
    with mock.patch.object(modeling, "_deepseek_v4_sparse_attention", bridge):
        output, _ = modeling.DeepseekV4Attention.forward(
            module,
            hidden_states,
            coefficients,
            torch.arange(8).unsqueeze(0),
            torch.zeros(1, 1, 8, 8),
            attention_indexer_loss=context,
        )
    assert output.shape == hidden_states.shape
    assert compressor.call_args.kwargs == {
        "return_indices": True,
        "return_scores": False,
        "return_indexer_inputs": True,
    }
    assert bridge.call_args.kwargs["indexer_inputs"] is indexer_inputs
    assert bridge.call_args.kwargs["indexer_loss_context"] is context
    module.attach_indexer_objective.assert_not_called()
