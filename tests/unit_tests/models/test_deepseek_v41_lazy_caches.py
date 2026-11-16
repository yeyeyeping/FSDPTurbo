"""Training cache capacity and lazy decode storage must preserve model behavior."""

import torch

from fsdp_turbo.models.deepseek.deepseek_v41 import compressor as compressor_module
from fsdp_turbo.models.deepseek.deepseek_v41.attention import Attention
from fsdp_turbo.models.deepseek.deepseek_v41.compressor import Compressor
from fsdp_turbo.models.deepseek.deepseek_v41.model_args import ModelArgs
from fsdp_turbo.models.deepseek.deepseek_v41.runtime import shared_attn


def _args(**overrides):
    values = dict(
        max_batch_size=4,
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


def test_fused_training_cache_uses_actual_local_shape(monkeypatch):
    monkeypatch.setattr(compressor_module, "fused_compressor", _fake_compressor)
    model = Compressor(_args(max_seq_len=1048576, use_fused_compressor=True), 0)
    assert model.fused_state_cache is None
    assert model.fused_state_block_table is None
    state_keys = set(model.state_dict())
    inputs = torch.randn(2, 1026, 8, requires_grad=True)
    model(inputs, 0).sum().backward()
    # Each of the two local samples needs two blocks; block zero is reserved.
    assert model.fused_state_cache.shape == (5, 1024, 8)
    torch.testing.assert_close(model.fused_state_block_table, torch.tensor([[1, 2], [3, 4]], dtype=torch.int32))
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
    cache = model.fused_state_cache
    model(inputs.detach(), 0)
    assert model.fused_state_cache is cache
    model(torch.randn(1, 2, 8), 0)
    assert model.fused_state_cache.shape == (2, 1024, 8)
    assert set(model.state_dict()) == state_keys


def test_fused_decode_preserves_cache_between_steps(monkeypatch):
    monkeypatch.setattr(compressor_module, "fused_compressor", _fake_compressor)
    model = Compressor(_args(max_seq_len=4096, use_fused_compressor=True), 0).eval()
    assert model.fused_state_cache is None
    with torch.no_grad():
        model(torch.randn(1, 3, 8), 0)
        cache = model.fused_state_cache
        assert cache.shape == (17, 1024, 8)  # Configured batch=4, four blocks per sample, plus sentinel.
        cache.fill_(7)
        model(torch.randn(1, 1, 8), 3)
        assert model.fused_state_cache is cache
        assert torch.all(cache == 7)
    model.train()
    model(torch.randn(1, 2, 8), 0)
    assert model.fused_state_cache.shape == (2, 1024, 8)


@torch.no_grad()
def test_attention_and_indexer_reuse_decode_caches():
    torch.manual_seed(19)
    attention = Attention(0, _args()).float()
    for parameter in attention.parameters():
        parameter.uniform_(0.1, 0.2)
    inputs = torch.randn(1, 4, 8)

    def compressed_kv(tokens, start):
        query_latent = attention.q_norm(attention.wq_a(tokens))
        kv, _ = attention._compress_kv(tokens, query_latent, start, offset=0)
        return kv

    saved_state = shared_attn.snapshot()
    try:
        shared_attn.reset()
        expected_kv = compressed_kv(inputs, 0)
        expected_keys = shared_attn.index_k
        assert attention.compress_kv_cache is None
        assert attention.indexer.k_cache is None

        shared_attn.reset()
        attention.eval()
        compressed_kv(inputs[:, :3], 0)
        kv_cache = attention.compress_kv_cache
        key_cache = attention.indexer.k_cache
        assert kv_cache is not None and key_cache is not None

        # The fourth token completes the second compression group.
        actual_kv = compressed_kv(inputs[:, 3:], 3)
        assert attention.compress_kv_cache is kv_cache
        assert attention.indexer.k_cache is key_cache
        torch.testing.assert_close(actual_kv, expected_kv)
        torch.testing.assert_close(key_cache[:1, :2], expected_keys)
    finally:
        shared_attn.restore(saved_state)
