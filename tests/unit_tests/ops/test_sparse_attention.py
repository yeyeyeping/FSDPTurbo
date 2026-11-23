import pytest
import torch

from fsdp_turbo.ops import registry
from fsdp_turbo.ops.registry import get_op
from fsdp_turbo.ops.sparse_flash_attention import sparse_flash_attention
from fsdp_turbo.ops.sparse_flash_attention.sparse_flash_attention_eager import sparse_flash_attention_eager
from fsdp_turbo.ops.sparse_flash_mla import indexed_sparse_attention, sparse_flash_mla, sparse_flash_mla_backward
from fsdp_turbo.ops.sparse_flash_mla.sparse_flash_mla_eager import _indexed_sparse_attention


@pytest.fixture(autouse=True)
def _restore_backend_config():
    previous = dict(registry._OPS_BACKEND_CONFIG)
    registry.set_ops_backend_config({})
    yield
    registry.set_ops_backend_config(previous)


def _reference_sparse_flash_attention(query, key, value, topk_indices, softmax_scale, query_rope=None, key_rope=None):
    """Loop-based reference over topk_indices, skipping -1 (unused) slots."""
    batch_size, sequence_length, num_heads, head_dim = query.shape
    output = torch.zeros(batch_size, sequence_length, num_heads, head_dim, dtype=torch.float32)
    for batch in range(batch_size):
        for position in range(sequence_length):
            valid = topk_indices[batch, position] >= 0
            indices = topk_indices[batch, position][valid].long()
            if indices.numel() == 0:
                continue
            selected_key = key[batch, indices, 0, :].float()
            scores = torch.einsum('hd,kd->hk', query[batch, position].float(), selected_key) * softmax_scale
            if query_rope is not None:
                selected_key_rope = key_rope[batch, indices, 0, :].float()
                rope_scores = torch.einsum('hr,kr->hk', query_rope[batch, position].float(), selected_key_rope)
                scores = scores + rope_scores * softmax_scale
            probabilities = torch.softmax(scores, dim=-1)
            selected_value = value[batch, indices, 0, :].float()
            output[batch, position] = torch.einsum('hk,kd->hd', probabilities, selected_value)
    return output.to(query.dtype)


def _reference_indexed_sparse_attention(
    query, key_value, attention_sink, topk_indices, softmax_scale, attention_mask=None
):
    """Loop-based reference: topk gather plus appended sink logits, -1 slots skipped."""
    batch_size, sequence_length, num_heads, head_dim = query.shape
    output = torch.zeros(batch_size, sequence_length, num_heads, head_dim, dtype=torch.float32)
    for batch in range(batch_size):
        for position in range(sequence_length):
            valid = topk_indices[batch, position] >= 0
            indices = topk_indices[batch, position][valid].long()
            selected_key_value = key_value[batch, indices, :].float()
            scores = torch.einsum('hd,kd->hk', query[batch, position].float(), selected_key_value) * softmax_scale
            if attention_mask is not None:
                token_mask = attention_mask[batch, indices].bool()
                scores = scores.masked_fill(~token_mask.view(1, -1), float('-inf'))
            sink_scores = attention_sink.float().view(num_heads, 1)
            probabilities = torch.softmax(torch.cat((scores, sink_scores), dim=-1), dim=-1)[:, :-1]
            output[batch, position] = torch.einsum('hk,kd->hd', probabilities, selected_key_value)
    return output.to(query.dtype)


def test_sparse_flash_attention_has_eager_fallback():
    assert registry._BACKEND_REGISTRY['sparse_flash_attention']['eager']['*'] is sparse_flash_attention_eager


def test_indexed_sparse_attention_has_cpu_fallback():
    assert "indexed_sparse_attention" not in registry._OPERATOR_REGISTRY
    assert set(registry._BACKEND_REGISTRY["sparse_flash_mla"]) == {"ascendc", "eager"}
    with pytest.raises(TypeError, match="not device_type"):
        get_op("sparse_flash_mla", "cpu")


def test_sparse_flash_attention_cpu_matches_reference():
    torch.manual_seed(17)
    batch_size, sequence_length, num_heads, head_dim = 2, 3, 2, 4
    kv_length, topk_size = 6, 4
    query = torch.randn(batch_size, sequence_length, num_heads, head_dim)
    key = torch.randn(batch_size, kv_length, 1, head_dim)
    value = torch.randn(batch_size, kv_length, 1, head_dim)
    topk_indices = torch.randint(0, kv_length, (batch_size, sequence_length, topk_size))

    output = sparse_flash_attention_eager(query, key, value, topk_indices, 0.2)

    expected = _reference_sparse_flash_attention(query, key, value, topk_indices, 0.2)
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)


def test_sparse_flash_attention_cpu_masks_negative_indices():
    torch.manual_seed(19)
    query = torch.randn(1, 2, 1, 4)
    key = torch.randn(1, 5, 1, 4)
    value = torch.randn(1, 5, 1, 4)
    topk_indices = torch.tensor([[[2, -1, 4, -1]]]).expand(1, 2, -1)

    output = sparse_flash_attention_eager(query, key, value, topk_indices, 0.2)

    expected = _reference_sparse_flash_attention(query, key, value, topk_indices, 0.2)
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)
    clamped_indices = topk_indices.clamp_min(0)
    clamped_output = sparse_flash_attention_eager(query, key, value, clamped_indices, 0.2)
    assert not torch.allclose(output, clamped_output)


def test_sparse_flash_attention_cpu_supports_query_prefix_of_kv():
    """KV-AllGather prefix: the query block is a causal suffix of the KV."""
    torch.manual_seed(43)
    batch_size, query_length, num_heads, head_dim = 1, 3, 2, 4
    kv_length, topk_size = 7, 4
    query = torch.randn(batch_size, query_length, num_heads, head_dim)
    key = torch.randn(batch_size, kv_length, 1, head_dim)
    value = torch.randn(batch_size, kv_length, 1, head_dim)
    # Row i is the global position kv_length - query_length + i, so its causal
    # prefix is [0, position] and the indices never point past the row.
    topk_indices = torch.stack(
        [
            torch.cat(
                (
                    torch.arange(max(0, offset + 1 - topk_size), offset + 1),
                    torch.full((topk_size - min(offset + 1, topk_size),), -1),
                )
            )
            for offset in range(kv_length - query_length, kv_length)
        ]
    ).unsqueeze(0)

    output = sparse_flash_attention_eager(query, key, value, topk_indices, 0.2)

    expected = _reference_sparse_flash_attention(query, key, value, topk_indices.long(), 0.2)
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)


def test_sparse_flash_attention_cpu_applies_rope():
    torch.manual_seed(23)
    rope_head_dim = 2
    query = torch.randn(1, 2, 2, 4)
    key = torch.randn(1, 5, 1, 4)
    value = torch.randn(1, 5, 1, 4)
    query_rope = torch.randn(1, 2, 2, rope_head_dim)
    key_rope = torch.randn(1, 5, 1, rope_head_dim)
    topk_indices = torch.randint(0, 5, (1, 2, 3))

    output = sparse_flash_attention_eager(query, key, value, topk_indices, 0.2, rope_head_dim, query_rope, key_rope)

    expected = _reference_sparse_flash_attention(query, key, value, topk_indices, 0.2, query_rope, key_rope)
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)


def test_sparse_flash_attention_wrapper_forwards_semantic_arguments(monkeypatch):
    calls = []

    def fake_sparse_flash_attention(*args, **kwargs):
        calls.append((args, kwargs))
        return 'output'

    monkeypatch.setattr(torch.accelerator, 'current_accelerator', lambda: torch.device('cpu'))
    monkeypatch.setitem(registry._BACKEND_REGISTRY['sparse_flash_attention']['eager'], '*', fake_sparse_flash_attention)
    registry._CALLABLE_CACHE.pop('sparse_flash_attention', None)

    sparse_flash_attention('q', 'k', 'v', 'idx', 0.2)
    result = sparse_flash_attention('q', 'k', 'v', 'idx', 0.2, rope_head_dim=64, query_rope='qr', key_rope='kr')

    assert result == 'output'
    assert calls == [
        (
            ('q', 'k', 'v', 'idx', 0.2),
            {
                'rope_head_dim': 0,
                'query_rope': None,
                'key_rope': None,
                'sparse_mode': 3,
                'cu_seqlens': None,
                'return_softmax_stats': False,
                'query_offset': None,
            },
        ),
        (
            ('q', 'k', 'v', 'idx', 0.2),
            {
                'rope_head_dim': 64,
                'query_rope': 'qr',
                'key_rope': 'kr',
                'sparse_mode': 3,
                'cu_seqlens': None,
                'return_softmax_stats': False,
                'query_offset': None,
            },
        ),
    ]


def test_indexed_sparse_attention_cpu_matches_reference():
    torch.manual_seed(29)
    query = torch.randn(2, 3, 2, 4)
    key_value = torch.randn(2, 6, 4)
    attention_sink = torch.randn(2)
    topk_indices = torch.randint(0, 6, (2, 3, 4))

    output = indexed_sparse_attention(query, key_value, attention_sink, topk_indices, 0.2)

    expected = _reference_indexed_sparse_attention(query, key_value, attention_sink, topk_indices, 0.2)
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)


def test_indexed_sparse_attention_cpu_masks_negative_and_invalid_tokens():
    torch.manual_seed(31)
    query = torch.randn(1, 2, 1, 4)
    key_value = torch.randn(1, 5, 4)
    attention_sink = torch.randn(1)
    topk_indices = torch.tensor([[[3, -1, 1, 2]]]).expand(1, 2, -1)
    attention_mask = torch.tensor([[True, False, True, True, True]])

    output = indexed_sparse_attention(
        query, key_value, attention_sink, topk_indices, 0.2, attention_mask=attention_mask
    )

    expected = _reference_indexed_sparse_attention(query, key_value, attention_sink, topk_indices, 0.2, attention_mask)
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)


def test_indexed_sparse_attention_cpu_merges_compressed_kv():
    torch.manual_seed(37)
    query = torch.randn(1, 2, 1, 4)
    key_value = torch.randn(1, 5, 4)
    compressed_key_value = torch.randn(1, 3, 4)
    attention_sink = torch.randn(1)
    topk_indices = torch.tensor([[[1, 3, -1]]]).expand(1, 2, -1)
    compressed_topk_indices = torch.tensor([[[0, -1, 2]]]).expand(1, 2, -1)

    output = indexed_sparse_attention(
        query,
        key_value,
        attention_sink,
        topk_indices,
        0.2,
        compressed_key_value=compressed_key_value,
        compressed_topk_indices=compressed_topk_indices,
    )

    merged_key_value = torch.cat((key_value, compressed_key_value), dim=1)
    kv_length = key_value.size(1)
    merged_indices = torch.cat(
        (
            topk_indices,
            torch.where(compressed_topk_indices >= 0, compressed_topk_indices + kv_length, compressed_topk_indices),
        ),
        dim=-1,
    )
    expected = _reference_indexed_sparse_attention(query, merged_key_value, attention_sink, merged_indices, 0.2)
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)


def test_indexed_sparse_attention_cpu_builds_hca_causal_indices():
    torch.manual_seed(39)
    query = torch.randn(1, 8, 1, 4)
    key_value = torch.randn(1, 8, 4)
    compressed_key_value = torch.randn(1, 2, 4)
    attention_sink = torch.randn(1)
    positions = torch.arange(8)
    original_indices = torch.arange(8).view(1, 1, -1).expand(1, 8, -1)
    original_indices = original_indices.masked_fill(original_indices > positions.view(1, -1, 1), -1)

    output = indexed_sparse_attention(
        query,
        key_value,
        attention_sink,
        original_indices,
        0.2,
        compressed_key_value=compressed_key_value,
        compress_ratio=4,
    )

    compressed_indices = torch.arange(2).view(1, 1, -1).expand(1, 8, -1)
    compressed_indices = compressed_indices.masked_fill(
        compressed_indices >= ((positions + 1) // 4).view(1, -1, 1),
        -1,
    )
    merged_indices = torch.cat(
        (original_indices, torch.where(compressed_indices >= 0, compressed_indices + 8, compressed_indices)),
        dim=-1,
    )
    expected = _reference_indexed_sparse_attention(
        query,
        torch.cat((key_value, compressed_key_value), dim=1),
        attention_sink,
        merged_indices,
        0.2,
    )
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)


def test_indexed_sparse_attention_cpu_rejects_non_bsnd_layout():
    query = torch.randn(1, 2, 1, 4)
    key_value = torch.randn(1, 3, 4)

    with pytest.raises(NotImplementedError):
        indexed_sparse_attention(
            query, key_value, torch.randn(1), torch.zeros(1, 2, 1, dtype=torch.long), 0.2, layout='BNSD'
        )


def test_indexed_sparse_attention_wrapper_forwards_semantic_contract(monkeypatch):
    calls = []

    def fake_indexed_sparse_attention(*args, **kwargs):
        calls.append((args, kwargs))
        return 'output'

    monkeypatch.setitem(registry._BACKEND_REGISTRY["sparse_flash_mla"], "eager", {"*": fake_indexed_sparse_attention})
    registry.set_ops_backend_config({"sparse_flash_mla": "eager"})
    query = torch.ones(1)

    result = indexed_sparse_attention(query, 'kv', 'sink', 'idx', 0.2)

    assert result == 'output'
    assert calls == [
        (
            (query, 'kv', 'sink', 'idx', 0.2),
            dict(
                attention_mask=None,
                compressed_key_value=None,
                compressed_topk_indices=None,
                compress_ratio=1,
                window_size=None,
                layout="BSND",
                cu_seqlens=None,
                cu_seqlens_ori_kv=None,
                cu_seqlens_cmp_kv=None,
                operation="attention",
            ),
        )
    ]


def test_indexed_sparse_attention_eager_config_runs_portable_implementation():
    torch.manual_seed(41)
    query = torch.randn(1, 2, 1, 4)
    key_value = torch.randn(1, 5, 4)
    attention_sink = torch.randn(1)
    topk_indices = torch.randint(0, 5, (1, 2, 3))

    registry.set_ops_backend_config({"sparse_flash_mla": "eager"})
    output = indexed_sparse_attention(query, key_value, attention_sink, topk_indices, 0.2)
    expected = _indexed_sparse_attention(query, key_value, attention_sink, topk_indices, 0.2)

    torch.testing.assert_close(output, expected, rtol=0, atol=0)


def test_sparse_flash_mla_explicit_backward_matches_autograd():
    torch.manual_seed(43)
    query = torch.randn(2, 8, 3, 4, requires_grad=True)
    raw = torch.randn(2, 8, 4, requires_grad=True)
    compressed = torch.randn(2, 2, 4, requires_grad=True)
    sinks = torch.randn(3, requires_grad=True)
    window = torch.arange(8).view(1, 8, 1).expand(2, -1, 2).int()
    selected = torch.zeros(2, 8, 2, dtype=torch.int32)
    selected[:, :3] = -1
    selected[:, :, -1] = -1
    registry.set_ops_backend_config({"sparse_flash_mla": "eager"})
    options = dict(compressed_key_value=compressed, compressed_topk_indices=selected)
    output, lse = sparse_flash_mla(query, raw, sinks, window, 0.5, **options)
    upstream = torch.randn_like(output)
    expected = torch.autograd.grad(output, (query, raw, compressed, sinks), upstream)
    actual = sparse_flash_mla_backward(
        query, raw, sinks, window, 0.5, **options, grad_output=upstream, output=output, softmax_lse=lse
    )
    for got, want in zip(actual[:4], expected, strict=True):
        torch.testing.assert_close(got, want)
    assert actual.teacher.shape == selected.shape
    assert not actual.teacher.requires_grad
    assert (actual.teacher[selected < 0] == 0).all()


def test_sparse_flash_mla_missing_backward_falls_back_before_forward(monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    from fsdp_turbo.ops.sparse_flash_mla import sparse_flash_mla_ascendc as native

    forward = Mock()
    monkeypatch.setitem(
        sys.modules,
        "cann_ops_transformer",
        SimpleNamespace(
            ops=SimpleNamespace(
                sparse_flash_mla=forward,
            )
        ),
    )
    monkeypatch.setitem(
        registry._BACKEND_REGISTRY["sparse_flash_mla"], "ascendc", {"*": native.sparse_flash_mla_ascendc}
    )
    registry.set_ops_backend_config({"sparse_flash_mla": "ascendc"})
    query = torch.randn(1, 2, 1, 4, requires_grad=True)
    kv = torch.randn(1, 2, 4, requires_grad=True)
    sinks = torch.zeros(1, requires_grad=True)
    indices = torch.tensor([[[0, -1], [0, 1]]])
    actual = indexed_sparse_attention(query, kv, sinks, indices, 0.5, window_size=2)
    expected = _indexed_sparse_attention(query, kv, sinks, indices, 0.5)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.sum().backward()
    assert kv.grad is not None
    forward.assert_not_called()


def test_sparse_flash_mla_arbitrary_indices_preserve_draft_attention(monkeypatch):
    from fsdp_turbo.ops.sparse_flash_mla import sparse_flash_mla_ascendc as native

    monkeypatch.setattr(native, "_get_cann_ops", lambda: pytest.fail("arbitrary indices must not launch CANN"))
    monkeypatch.setitem(
        registry._BACKEND_REGISTRY["sparse_flash_mla"], "ascendc", {"*": native.sparse_flash_mla_ascendc}
    )
    registry.set_ops_backend_config({"sparse_flash_mla": "ascendc"})
    query = torch.randn(1, 2, 2, 4)
    kv = torch.randn(1, 5, 4)
    sinks = torch.randn(2)
    indices = torch.tensor([[[4, 0, -1], [4, 4, 1]]])
    output = indexed_sparse_attention(query, kv, sinks, indices, 0.5)
    expected = _reference_indexed_sparse_attention(query, kv, sinks, indices, 0.5)
    torch.testing.assert_close(output, expected)


def test_sparse_flash_mla_native_explicit_backward_preserves_padding_and_teacher(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from fsdp_turbo.ops.sparse_flash_mla import sparse_flash_mla_ascendc as native

    query = torch.randn(1, 8, 2, 512, dtype=torch.bfloat16)
    raw = torch.randn(1, 8, 512, dtype=query.dtype)
    compressed = torch.randn(1, 2, 512, dtype=query.dtype)
    sinks = torch.randn(2)
    window = torch.arange(8).view(1, 8, 1).int()
    selected = torch.zeros(1, 8, 3, dtype=torch.int32)
    output, lse = torch.randn_like(query), torch.randn(1, 2, 8, 1)
    teacher = torch.rand(1, 8, 1, 512)
    gradients = (query, raw.unsqueeze(2), compressed.unsqueeze(2), sinks, None, teacher)
    forward, backward = Mock(return_value=(output, lse)), Mock(return_value=gradients)
    monkeypatch.setattr(
        native,
        "_get_cann_ops",
        lambda: SimpleNamespace(
            sparse_flash_mla=forward,
            sparse_flash_mla_grad=backward,
        ),
    )
    monkeypatch.setattr(native, "_forward_metadata", lambda **kwargs: kwargs)
    monkeypatch.setattr(native, "_backward_metadata", lambda **kwargs: kwargs)
    monkeypatch.setitem(
        registry._BACKEND_REGISTRY["sparse_flash_mla"], "ascendc", {"*": native.sparse_flash_mla_ascendc}
    )
    registry.set_ops_backend_config({"sparse_flash_mla": "ascendc"})
    options = dict(compressed_key_value=compressed, compressed_topk_indices=selected)
    actual_output, actual_lse = sparse_flash_mla(query, raw, sinks, window, 0.5, **options)
    assert actual_output is output and actual_lse is lse
    result = sparse_flash_mla_backward(
        query, raw, sinks, window, 0.5, **options, grad_output=query, output=output, softmax_lse=lse
    )
    for actual, expected in zip(result[:4], (query, raw, compressed, sinks), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(result.teacher, teacher.squeeze(2)[..., :3], rtol=0, atol=0)
    for call in (forward.call_args, backward.call_args):
        padded = call.kwargs["cmp_sparse_indices"]
        assert padded.shape == (1, 8, 1, 512)
        assert (padded[..., 3:] == -1).all()
        assert call.kwargs["metadata"]["topk"] == 512
        assert call.kwargs["ori_win_left"] == 127
        assert call.kwargs["cmp_mask_mode"] == 3
    assert backward.call_args.args[3] is lse
