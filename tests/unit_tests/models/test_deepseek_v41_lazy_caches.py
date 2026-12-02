"""Full-sequence workspaces must preserve values and gradients across input shapes."""

import pytest
import torch
import torch.nn.functional as F

from fsdp_turbo.models.deepseek.deepseek_v41 import compressor as compressor_module
from fsdp_turbo.models.deepseek.deepseek_v41.attention import Attention
from fsdp_turbo.models.deepseek.deepseek_v41.compressor import Compressor
from fsdp_turbo.models.deepseek.deepseek_v41.model_args import ModelArgs
from fsdp_turbo.models.deepseek.deepseek_v41.runtime import shared_attn
from fsdp_turbo.ops import registry


@pytest.fixture(autouse=True)
def _backend_config(monkeypatch):
    monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", {})
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})
    registry.set_ops_backend_config({"compressor": "eager"})


def _args(**overrides):
    values = dict(
        max_seq_len=32,
        dim=8,
        head_dim=4,
        n_heads=2,
        q_lora_rank=4,
        o_groups=1,
        o_lora_rank=4,
        rope_head_dim=2,
        window_size=4,
        compress_ratios=(2,),
        kv_source_layers=(0,),
        index_source_layers=(0,),
        index_n_heads=1,
        index_head_dim=4,
        index_topk=2,
        candidate_source_layer=-1,
        original_seq_len=0,
        norm_eps=1e-6,
    )
    values.update(overrides)
    return ModelArgs(**values)


def _fake_compressor(x, wkv, wgate, state_cache, block_table, ape, *, compress_ratio, start_pos):
    # Exercise the real allocation/call path without requiring the CANN extension.
    assert state_cache.dtype == torch.float32
    assert block_table.dtype == torch.int32
    assert block_table.min() >= 1
    assert block_table.max() < state_cache.shape[0]
    return x[:, ::compress_ratio, : wkv.shape[0]]


def test_compressor_training_cache_uses_actual_local_shape(monkeypatch):
    monkeypatch.setattr(compressor_module, "compressor", _fake_compressor)
    model = Compressor(_args(max_seq_len=1048576), 0)
    assert model.state_cache is None
    assert model.state_block_table is None
    state_keys = set(model.state_dict())
    inputs = torch.randn(2, 1026, 8, requires_grad=True)
    model(inputs, 0).sum().backward()
    # Each of the two local samples needs two blocks; block zero is reserved.
    assert model.state_cache.shape == (5, 1024, 8)
    torch.testing.assert_close(model.state_block_table, torch.tensor([[1, 2], [3, 4]], dtype=torch.int32))
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
    cache = model.state_cache
    model(inputs.detach(), 0)
    assert model.state_cache is cache
    model(torch.randn(1, 2, 8), 0)
    assert model.state_cache.shape == (2, 1024, 8)
    assert set(model.state_dict()) == state_keys


def test_compressor_eval_uses_current_input_capacity(monkeypatch):
    monkeypatch.setattr(compressor_module, "compressor", _fake_compressor)
    model = Compressor(_args(max_seq_len=4096), 0).eval()
    assert model.state_cache is None
    with torch.no_grad():
        model(torch.randn(1, 3, 8), 0)
        cache = model.state_cache
        assert cache.shape == (2, 1024, 8)
        model(torch.randn(1, 3, 8), 0)
        assert model.state_cache is cache
        model(torch.randn(2, 1026, 8), 0)
        assert model.state_cache.shape == (5, 1024, 8)
    model.train()
    model(torch.randn(1, 2, 8), 0)
    assert model.state_cache.shape == (2, 1024, 8)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("ratio", [2, 4])
@pytest.mark.parametrize("seed", [41, 417])
def test_compressor_preserves_fp32_projection_and_gradients(dtype, ratio, seed):
    torch.manual_seed(seed)
    model = Compressor(_args(compress_ratios=(ratio,)), 0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.uniform_(-0.25, 0.25)
    inputs = torch.randn(2, 9, 8, dtype=dtype, requires_grad=True)
    projected_inputs = inputs.float()
    kv = F.linear(projected_inputs, model.wkv.weight.float())[:, : 9 // ratio * ratio]
    score = F.linear(projected_inputs, model.wgate.weight.float())[:, : 9 // ratio * ratio]
    pooled = (kv.unflatten(1, (-1, ratio)) * score.unflatten(1, (-1, ratio)).softmax(dim=2)).sum(dim=2)
    expected = model.norm(pooled.to(dtype))
    actual = model(inputs, 0)
    torch.testing.assert_close(actual, expected)
    leaves = (inputs, *model.parameters())
    for actual_grad, expected_grad in zip(
        torch.autograd.grad(actual.float().square().sum(), leaves),
        torch.autograd.grad(expected.float().square().sum(), leaves),
    ):
        torch.testing.assert_close(actual_grad, expected_grad)
    assert set(model.state_dict()) == {"norm.weight", "wkv.weight", "wgate.weight"}


@pytest.mark.parametrize("ratio", [2, 4])
@torch.no_grad()
def test_compressor_full_sequence_batches_match_independent_samples(ratio):
    torch.manual_seed(42)
    model = Compressor(_args(max_seq_len=2048, compress_ratios=(ratio,)), 0).eval()
    for parameter in model.parameters():
        parameter.uniform_(-0.2, 0.2)
    inputs = torch.randn(2, 1024 + ratio, 8, dtype=torch.bfloat16)
    expected = model(inputs, 0)
    parts = [model(sample.unsqueeze(0), 0) for sample in inputs]
    torch.testing.assert_close(torch.cat(parts, dim=0), expected)
    model(inputs[:, :ratio], 0)
    torch.testing.assert_close(model(inputs, 0), expected)


def test_ratio_one_preserves_plain_projection():
    model = Compressor(_args(compress_ratios=(1,)), 0)
    inputs = torch.randn(2, 3, 8, dtype=torch.bfloat16)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.1)
    torch.testing.assert_close(model(inputs, 0), model.norm(model.wkv(inputs)))
    assert set(model.state_dict()) == {"norm.weight", "wkv.weight"}


@torch.no_grad()
def test_attention_and_indexer_full_sequences_do_not_reuse_history():
    torch.manual_seed(19)
    attention = Attention(0, _args()).float()
    for parameter in attention.parameters():
        parameter.uniform_(0.1, 0.2)
    inputs = torch.randn(1, 4, 8)

    def compressed_kv(tokens):
        shared_attn.reset()
        query_latent = attention.q_norm(attention.wq_a(tokens))
        kv, _ = attention._compress_kv(tokens, query_latent, 0, offset=0)
        return kv

    saved_state = shared_attn.snapshot()
    try:
        expected_kv = compressed_kv(inputs)
        expected_keys = shared_attn.index_k
        expected_window, expected_indices = attention._window_kv(inputs, attention.freqs_cis[:4], 0)

        attention.eval()
        compressed_kv(torch.randn(2, 6, 8))
        actual_kv = compressed_kv(inputs)
        torch.testing.assert_close(actual_kv, expected_kv)
        torch.testing.assert_close(shared_attn.index_k, expected_keys)
        actual_window, actual_indices = attention._window_kv(inputs, attention.freqs_cis[:4], 0)
        torch.testing.assert_close(actual_window, expected_window)
        torch.testing.assert_close(actual_indices, expected_indices)
    finally:
        shared_attn.restore(saved_state)
