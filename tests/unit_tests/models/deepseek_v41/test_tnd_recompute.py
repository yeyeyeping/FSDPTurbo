# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""TND block recompute preserves cross-layer state and gradients with optional indexer replay caching."""

import itertools
from copy import deepcopy
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from fsdp_turbo.distributed.context_parallel.kv_allgather.tnd import TNDRuntime
from fsdp_turbo.memory.recompute.recompute import RecomputePlanConfig, recompute_modules
from fsdp_turbo.models.deepseek.deepseek_v41.adapter import initialize_deepseek_v41_model
from fsdp_turbo.models.deepseek.deepseek_v41.cp_attention import CPAttention
from fsdp_turbo.models.deepseek.deepseek_v41.layers import Block, make_identity_pre_mix
from fsdp_turbo.models.deepseek.deepseek_v41.model_args import ModelArgs
from fsdp_turbo.models.deepseek.deepseek_v41.runtime import (
    ContextParallelAttentionState,
    SharedAttentionRuntime,
    _tnd_indexer_state,
    _TNDIndexerReplay,
)


@pytest.fixture(autouse=True)
def cpu_attention(monkeypatch):
    """Evaluate each packed document with the existing BSND eager operator."""
    from fsdp_turbo.models.deepseek.deepseek_v41 import cp_attention
    from fsdp_turbo.ops.sparse_flash_mla.sparse_flash_mla_eager import sparse_flash_mla_eager

    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda *args: torch.device("cpu"))

    def packed_attention(query, key_value, sink, indices, scale, **kwargs):
        query_bounds = kwargs["cu_seqlens"].tolist()
        kv_bounds = kwargs["cu_seqlens_ori_kv"].tolist()
        compressed = kwargs.get("compressed_key_value")
        compressed_bounds = kwargs["cu_seqlens_cmp_kv"].tolist() if compressed is not None else None
        outputs = []
        for doc, (start, end) in enumerate(itertools.pairwise(query_bounds)):
            options = {}
            if compressed is not None:
                options = {
                    "compressed_key_value": compressed[compressed_bounds[doc] : compressed_bounds[doc + 1]].unsqueeze(
                        0
                    ),
                    "compressed_topk_indices": kwargs["compressed_topk_indices"][start:end].unsqueeze(0),
                }
            outputs.append(
                sparse_flash_mla_eager(
                    query[start:end].unsqueeze(0),
                    key_value[kv_bounds[doc] : kv_bounds[doc + 1]].unsqueeze(0),
                    sink,
                    indices[start:end].unsqueeze(0),
                    scale,
                    operation="attention",
                    **options,
                ).squeeze(0)
            )
        return torch.cat(outputs)

    monkeypatch.setattr(cp_attention, "indexed_sparse_attention", packed_attention)


@pytest.mark.parametrize("binding", ["self", "child"])
def test_tnd_checkpoint_skips_shared_attention_snapshot(monkeypatch, binding):
    from fsdp_turbo.models.deepseek.deepseek_v41 import adapter

    module = nn.Module()
    module.attn = nn.Module()
    target = module if binding == "self" else module.attn
    target.cp_runtime = object()
    shared = SharedAttentionRuntime()
    shared.snapshot = Mock(wraps=shared.snapshot)
    shared.restore = Mock(wraps=shared.restore)
    monkeypatch.setattr(adapter.reference_model, "shared_attn", shared)
    context = adapter._shared_attn_replay_isolation(module)
    live = object()
    shared.publish("compress_kv", live)
    for _ in range(2):
        with context:
            assert shared.compress_kv is live
        assert shared.compress_kv is live
    shared.snapshot.assert_not_called()
    shared.restore.assert_not_called()


@pytest.mark.parametrize("mode", ["plain", "unbound_tnd", "method"])
def test_other_checkpoints_preserve_shared_attention_isolation(monkeypatch, mode):
    from fsdp_turbo.models.deepseek.deepseek_v41 import adapter

    module = None if mode == "method" else nn.Module()
    if mode == "unbound_tnd":
        module.attn = nn.Module()
        module.attn.cp_runtime = None
    shared = SharedAttentionRuntime()
    monkeypatch.setattr(adapter.reference_model, "shared_attn", shared)
    captured, live, replayed = object(), object(), object()
    shared.publish("compress_kv", captured)
    context = adapter._shared_attn_replay_isolation(module)
    shared.publish("compress_kv", live)
    for _ in range(2):
        with context:
            assert shared.compress_kv is captured
            shared.publish("compress_kv", replayed)
        assert shared.compress_kv is live
    with pytest.raises(ValueError, match="test exit"), context:
        shared.publish("compress_kv", replayed)
        raise ValueError("test exit")
    assert shared.compress_kv is live


def test_fsdp_can_find_loss_in_model_output():
    from torch.utils._pytree import tree_flatten

    from fsdp_turbo.models.deepseek.deepseek_v41.adapter import DeepseekV41CausalLMOutput

    loss = torch.tensor(1.0, requires_grad=True)
    logits = torch.randn(1, 2, 3, requires_grad=True)
    leaves, _ = tree_flatten(DeepseekV41CausalLMOutput(loss=loss, logits=logits))
    assert any(value is loss for value in leaves)
    assert any(value is logits for value in leaves)


def runtime(monkeypatch, ends, rank=0, size=1):
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: rank)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: size)
    result = TNDRuntime(None, "halo_prefix")
    result.lcm = 2
    result.window = 4
    result.start_batch(ends)
    return result


def model_args():
    return ModelArgs(
        max_seq_len=32,
        dim=8,
        moe_inter_dim=8,
        n_layers=4,
        n_mtp_layers=0,
        n_heads=2,
        head_dim=4,
        rope_head_dim=2,
        q_lora_rank=4,
        o_groups=1,
        o_lora_rank=4,
        window_size=4,
        compress_ratios=(2, 2, 2, 2),
        kv_source_layers=(0, 2),
        index_source_layers=(0, 2),
        index_n_heads=1,
        index_head_dim=4,
        index_topk=2,
        n_routed_experts=2,
        n_activated_experts=1,
        norm_eps=1e-6,
    )


class Blocks(nn.Module):
    def __init__(self, args, rt):
        super().__init__()
        self.layers = nn.ModuleList([Block(i, args, attention_cls=CPAttention).float() for i in range(4)])
        initialize_deepseek_v41_model(self)
        for layer in self.layers:
            layer.attn.cp_runtime = rt

    def forward(self, hidden):
        pre = make_identity_pre_mix(hidden, 4)
        state = ContextParallelAttentionState(tnd_documents={})
        for layer in self.layers:
            hidden, pre, state = layer(hidden, 0, pre, None, cp_state=state)
        return hidden, pre


def test_recompute_matches_sequential_batches(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda *args: torch.device("cpu"))
    torch.manual_seed(17)
    rt = runtime(monkeypatch, [0, 6, 20])
    reference = Blocks(model_args(), rt)
    replayed = deepcopy(reference, {id(rt): rt})
    recompute_modules(
        replayed, RecomputePlanConfig(apply_modules=["layers.{*}"], flatten_inputs=True, early_stop=False)
    )
    for ends in ([0, 6, 20], [0, 10, 20]):
        values = torch.randn(1, 20, 4, 8)
        gradients = []
        for model in (reference, replayed):
            rt.start_batch(ends)
            plan = rt.plan
            inputs = values.clone().requires_grad_()
            outputs = model(inputs)
            gradients.append(
                torch.autograd.grad(
                    sum(out.square().sum() for out in outputs), (inputs, *model.parameters()), allow_unused=True
                )
            )
            assert rt.plan is plan
        for got, want in zip(gradients[1], gradients[0]):
            if want is None:
                assert got is None
            else:
                torch.testing.assert_close(got, want)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("chunk_loss", [False, True])
def test_model_recompute_repeats_indexer_and_preserves_loss_gradients(monkeypatch, fused, chunk_loss):
    from fsdp_turbo.models.deepseek.deepseek_v41 import cp_attention
    from fsdp_turbo.models.deepseek.deepseek_v41.adapter import build_deepseek_v41_model

    torch.manual_seed(29)
    rt = runtime(monkeypatch, [0, 6, 20])
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    args = model_args()
    args.vocab_size = 16
    if fused:
        args.index_n_heads = 32
        args.index_head_dim = 128
    reference = build_deepseek_v41_model(
        model_args=args,
        context_parallel=True,
        use_fused_lightning_indexer=fused,
        chunk_loss=chunk_loss,
        chunk_loss_size=3,
    ).float()
    initialize_deepseek_v41_model(reference)
    reference.set_tnd_context_parallel(rt)
    replayed = deepcopy(reference, {id(rt): rt})
    recompute_modules(
        replayed, RecomputePlanConfig(apply_modules=["model.layers.{*}"], flatten_inputs=True, early_stop=False)
    )
    operation = "fused_lightning_indexer" if fused else "_compute_index_score"
    indexer = Mock(wraps=getattr(cp_attention, operation))
    monkeypatch.setattr(cp_attention, operation, indexer)

    for ends in ([0, 6, 20], [0, 10, 20]):
        tokens = torch.randint(args.vocab_size, (1, 20))
        batch = {
            "input_ids": tokens,
            "labels": tokens.clone(),
            "actual_seq_len": torch.tensor(ends[1:]),
            "sfa_layout": "TND",
        }
        rt.start_batch(ends)
        expected = reference(**batch).loss
        expected_gradients = torch.autograd.grad(expected, tuple(reference.parameters()), allow_unused=True)
        rt.start_batch(ends)
        indexer.reset_mock()
        actual = replayed(**batch).loss
        forward_calls = indexer.call_count
        assert forward_calls == 4
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        live_plan, live_state = rt.plan, rt.shared
        for retain in (True, False):
            indexer.reset_mock()
            gradients = torch.autograd.grad(
                actual, tuple(replayed.parameters()), allow_unused=True, retain_graph=retain
            )
            for (name, _), got, want in zip(replayed.named_parameters(), gradients, expected_gradients):
                if want is None:
                    assert got is None, name
                else:
                    torch.testing.assert_close(got, want, atol=0, rtol=0, msg=name)
            assert indexer.call_count == forward_calls
            assert rt.plan is live_plan and rt.shared is live_state
            assert not rt.shared


def test_tnd_cp_state_preserves_previous_source_and_tensor_references(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda *args: torch.device("cpu"))
    rt = runtime(monkeypatch, [0, 6, 20])
    source = CPAttention(0, model_args()).float()
    initialize_deepseek_v41_model(source)
    source.cp_runtime = rt
    hidden = torch.randn(1, 20, 8, requires_grad=True)
    untouched = torch.randn(1, requires_grad=True)
    initial = ContextParallelAttentionState(tnd_documents={("compress", 128): {0: untouched}})
    _, first = source(hidden, 0, cp_state=initial)
    first_kv = dict(first.tnd_documents[("compress", 2)])
    first_values = {doc: tensor.detach().clone() for doc, tensor in first_kv.items()}

    _, second = source(hidden + 0.1, 0, cp_state=first)

    assert ("compress", 2) not in initial.tnd_documents
    assert second is not first
    assert second.tnd_documents is not first.tnd_documents
    for key in first.tnd_documents:
        assert second.tnd_documents[key] is not first.tnd_documents[key]
    assert second.tnd_documents[("compress", 128)][0] is untouched
    for doc, tensor in first_kv.items():
        assert first.tnd_documents[("compress", 2)][doc] is tensor
        assert second.tnd_documents[("compress", 2)][doc] is not tensor
        torch.testing.assert_close(tensor, first_values[doc])
    gradient = torch.autograd.grad(sum(tensor.square().sum() for tensor in first_kv.values()), hidden)[0]
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("tnd", [False, True])
def test_indexer_replay_requires_tnd_and_explicit_opt_in(monkeypatch, enabled, tnd):
    from fsdp_turbo.models.deepseek.deepseek_v41 import adapter

    assert ModelArgs().reuse_tnd_indexer_on_recompute is False
    rt = runtime(monkeypatch, [0, 6, 20])
    module = nn.Module()
    module.attn = nn.Module()
    module.attn.cp_runtime = rt if tnd else None
    module.attn.reuse_tnd_indexer_on_recompute = enabled
    context = adapter._tnd_indexer_replay_context(module)
    with context:
        state = _tnd_indexer_state(rt)
        if tnd and enabled:
            assert state == {"cache": [], "position": 0}
        else:
            assert state == {}
    assert "position" not in state


@pytest.mark.parametrize("chunk_loss", [False, True])
@pytest.mark.parametrize("same_geometry", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("reuse", [False, True])
def test_indexer_replay_preserves_loss_gradients_and_isolation(monkeypatch, chunk_loss, same_geometry, dtype, reuse):
    from fsdp_turbo.models.deepseek.deepseek_v41 import cp_attention
    from fsdp_turbo.models.deepseek.deepseek_v41.adapter import build_deepseek_v41_model

    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda *args: torch.device("cpu"))
    torch.manual_seed(29)
    rt = runtime(monkeypatch, [0, 6, 20])
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    args = model_args()
    args.vocab_size = 16
    args.reuse_tnd_indexer_on_recompute = reuse
    args.compress_ratios = (0, 2, 1, 1)
    args.kv_source_layers = (1, 2)
    args.index_source_layers = (1, 2, 3)
    args.index_n_heads = 32
    args.index_head_dim = 128
    args.candidate_source_layer = 2
    args.candidate_topk_blocks = 2048
    args.candidate_block_size = 8
    reference = build_deepseek_v41_model(
        model_args=args,
        context_parallel=True,
        use_fused_lightning_indexer=True,
        chunk_loss=chunk_loss,
        chunk_loss_size=3,
    )
    reference = reference.float() if dtype == torch.float32 else reference.bfloat16()
    initialize_deepseek_v41_model(reference)
    reference.set_tnd_context_parallel(rt)
    replayed = deepcopy(reference, {id(rt): rt})
    recompute_modules(
        replayed, RecomputePlanConfig(apply_modules=["model.layers.{*}"], flatten_inputs=True, early_stop=False)
    )
    calls = []
    operation_name = "fused_lightning_indexer"
    indexer = getattr(cp_attention, operation_name)

    def traced(*inputs, **kwargs):
        calls.append(kwargs.get("candidate_block_indices") is not None)
        return indexer(*inputs, **kwargs)

    monkeypatch.setattr(cp_attention, operation_name, traced)
    boundaries = ([0, 6, 20], [0, 6, 20] if same_geometry else [0, 10, 20])
    batches = []
    for ends in boundaries:
        tokens = torch.randint(args.vocab_size, (1, 20))
        labels = tokens.clone()
        labels[:, 3] = -100
        batches.append(
            {"input_ids": tokens, "labels": labels, "actual_seq_len": torch.tensor(ends[1:]), "sfa_layout": "TND"}
        )
    expected = []
    for ends, batch in zip(boundaries, batches):
        rt.start_batch(ends)
        loss = reference(**batch).loss
        gradients = torch.autograd.grad(loss, tuple(reference.parameters()), allow_unused=True)
        expected.append((loss.detach(), gradients))
        assert _tnd_indexer_state(rt).get("cache") is None
    assert any(calls) and not all(calls)
    expected_calls = len(calls)
    calls.clear()
    caches = []
    replay_forward_calls = 0
    for index, (ends, batch) in enumerate(zip(boundaries, batches)):
        rt.start_batch(ends)
        calls_before_forward = len(calls)
        loss = replayed(**batch).loss
        forward_calls = len(calls) - calls_before_forward
        replay_forward_calls += forward_calls
        torch.testing.assert_close(loss, expected[index][0], atol=0, rtol=0)
        cache = _tnd_indexer_state(rt).get("cache")
        caches.append(cache)
        if reuse:
            assert len(cache) == 6
            assert {key[:2] for key, _ in cache} == {(layer, doc) for layer in (1, 2, 3) for doc in (0, 1)}
            for _, (indices, candidates) in cache:
                assert not indices.requires_grad and indices.grad_fn is None
                if candidates is not None:
                    assert all(value is None or not value.requires_grad for value in candidates)
        else:
            assert cache is None
        live_plan, live_state = rt.plan, rt.shared
        for retain in (True, False):
            calls_before_backward = len(calls)
            actual = torch.autograd.grad(loss, tuple(replayed.parameters()), allow_unused=True, retain_graph=retain)
            for (name, _), got, want in zip(replayed.named_parameters(), actual, expected[index][1]):
                if want is None:
                    assert got is None, name
                else:
                    torch.testing.assert_close(got, want, atol=0, rtol=0, msg=name)
            assert rt.plan is live_plan and rt.shared is live_state
            assert _tnd_indexer_state(rt).get("cache") is cache
            assert _tnd_indexer_state(rt).get("position") is None
            assert len(calls) == calls_before_backward + (0 if reuse else forward_calls)
    if reuse:
        assert caches[0] is not caches[1]
    assert replay_forward_calls == expected_calls


def test_indexer_replay_resets_cursor_and_rejects_wrong_document(monkeypatch):
    rt = runtime(monkeypatch, [0, 6, 20])
    attention = CPAttention(0, model_args()).float()
    initialize_deepseek_v41_model(attention)
    attention.cp_runtime = rt
    attention.indexer.use_fused_lightning_indexer = True
    attention.reuse_tnd_indexer_on_recompute = True
    projections = attention._project_documents(torch.randn(1, 20, 8), rt.plan)
    replay = _TNDIndexerReplay(rt)
    result = attention._index_document(projections[0], torch.randn(1, 3, 4), None)
    next_replay = _TNDIndexerReplay(rt)
    next_result = attention._index_document(projections[1], torch.randn(1, 7, 4), None)
    cache = _tnd_indexer_state(rt)["cache"]
    live_plan, live_state = rt.plan, rt.shared
    live_lengths, live_positions = rt._cu_seqlens, rt._window_positions
    for _ in range(2):
        for context, position, expected in ((next_replay, 1, next_result), (replay, 0, result)):
            with context:
                assert rt.plan is live_plan and rt.shared is live_state
                assert rt._cu_seqlens is live_lengths and rt._window_positions is live_positions
                assert _tnd_indexer_state(rt)["cache"] is cache
                assert _tnd_indexer_state(rt)["position"] == position
                assert attention._index_document(projections[position], None, None) is expected
                assert _tnd_indexer_state(rt)["position"] == position + 1
            assert "position" not in _tnd_indexer_state(rt)
    with pytest.raises(RuntimeError, match="layer/document order"), replay:
        attention._index_document(projections[1], None, None)
    assert "position" not in _tnd_indexer_state(rt)
    with pytest.raises(ValueError, match="test exit"), replay:
        assert attention._index_document(projections[0], None, None) is result
        raise ValueError("test exit")
    assert rt.plan is live_plan and rt.shared is live_state
    assert _tnd_indexer_state(rt) == {"cache": cache}


@pytest.mark.parametrize("value", [0, 1, "true", None])
def test_indexer_replay_rejects_non_boolean_config(value):
    with pytest.raises(ValueError, match="reuse_tnd_indexer_on_recompute must be a boolean"):
        ModelArgs(reuse_tnd_indexer_on_recompute=value)
