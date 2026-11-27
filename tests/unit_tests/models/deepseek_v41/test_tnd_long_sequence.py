"""Packed CP loss, tiled attention and replay retain document-local semantics."""

from copy import deepcopy
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from fsdp_turbo.distributed.context_parallel.kv_allgather.tnd import TNDRuntime, shifted_targets
from fsdp_turbo.memory.recompute.recompute import RecomputePlanConfig, recompute_modules
from fsdp_turbo.models.deepseek.deepseek_v41.adapter import DeepseekV41ForCausalLMAdapter, initialize_deepseek_v41_model
from fsdp_turbo.models.deepseek.deepseek_v41.attention import Attention
from fsdp_turbo.models.deepseek.deepseek_v41.cp_attention import CPAttention
from fsdp_turbo.models.deepseek.deepseek_v41.layers import Block, apply_rotary_emb, make_identity_pre_mix
from fsdp_turbo.models.deepseek.deepseek_v41.model_args import ModelArgs, LongSequenceChunkingPlan
from fsdp_turbo.models.deepseek.deepseek_v41.runtime import (
    ContextParallelAttentionState,
    _tnd_indexer_state,
)


def _reference_tnd_attention(query, key_value, sinks, positions, scale, **kwargs):
    """Test-only oracle for CP/replay logic; this does not validate CANN kernels."""
    from fsdp_turbo.ops.sparse_flash_mla.sparse_flash_mla_eager import _indexed_sparse_attention

    query_bounds = kwargs["cu_seqlens"].tolist()
    raw_bounds = kwargs["cu_seqlens_ori_kv"].tolist()
    compressed = kwargs.get("compressed_key_value")
    compressed_bounds = kwargs["cu_seqlens_cmp_kv"].tolist() if compressed is not None else None
    outputs = []
    for doc, (lo, hi) in enumerate(zip(query_bounds[:-1], query_bounds[1:])):
        options = {}
        if compressed is not None:
            options = dict(
                compressed_key_value=compressed[compressed_bounds[doc] : compressed_bounds[doc + 1]].unsqueeze(0),
                compressed_topk_indices=kwargs["compressed_topk_indices"][lo:hi].unsqueeze(0),
            )
        outputs.append(
            _indexed_sparse_attention(
                query[lo:hi].unsqueeze(0),
                key_value[raw_bounds[doc] : raw_bounds[doc + 1]].unsqueeze(0),
                sinks,
                positions[lo:hi].unsqueeze(0),
                scale,
                **options,
            ).squeeze(0)
        )
    return torch.cat(outputs)


@pytest.fixture(autouse=True)
def _mock_tnd_attention(monkeypatch):
    from fsdp_turbo.models.deepseek.deepseek_v41 import cp_attention

    monkeypatch.setattr(cp_attention, "indexed_sparse_attention", _reference_tnd_attention)


def runtime(monkeypatch, ends, rank=0, size=1):
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: rank)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: size)
    result = TNDRuntime(None, "halo_prefix")
    result.lcm = 2
    result.window = 4
    result.start_batch(ends)
    return result


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("ignored", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("padding", [False, True])
def test_chunk_loss_matches_full_stream_gradients(monkeypatch, rank, ignored, dtype, padding):
    torch.manual_seed(11)
    rt = runtime(monkeypatch, [0, 4, 14], rank, 2)
    # Isolate the local contribution; FSDP's averaging cancels CP's backward factor.
    hidden = torch.randn(1, rt.plan.local_end - rt.plan.local_start, 4, requires_grad=True)
    backbone = nn.Module()
    backbone.head = nn.Linear(4, 7, bias=False).to(dtype)
    backbone.head.compute_dtype = dtype
    model = DeepseekV41ForCausalLMAdapter(backbone, SimpleNamespace(), chunk_loss=True, chunk_loss_size=3)
    model.tnd_context_parallel = rt
    labels = torch.tensor([[0, 1, 2, 3, 4, -100, 6, 0, 1, 2, 3, 4, 5, 6]])
    if ignored:
        labels.fill_(-100)
    mask = torch.ones_like(labels)
    if padding:
        mask[:, 2:4] = 0
        mask[:, 11:] = 0
    labels = labels.masked_fill(mask == 0, -100)
    batch = rt.split_batch(
        dict(
            input_ids=torch.arange(14).reshape(1, -1),
            labels=labels,
            attention_mask=mask,
            actual_seq_len=torch.tensor([4, 14]),
        )
    )
    assert batch["labels"] is labels
    torch.testing.assert_close(batch["attention_mask"], mask[:, rt.plan.local_start : rt.plan.local_end])
    actual = model.model.head(hidden, partial(model._cp_chunk_loss_function, group=rt.group), batch["labels"])
    targets = shifted_targets(labels, [0, 4, 14], [0, 14], 0)
    expected = F.cross_entropy(
        F.linear(hidden.to(dtype), backbone.head.weight).float().flatten(0, 1),
        targets[:, rt.plan.local_start : rt.plan.local_end].flatten(),
        reduction="sum",
    )
    expected = expected / targets.ne(-100).sum().clamp_min(1)
    torch.testing.assert_close(actual, expected)
    for got, want in zip(
        torch.autograd.grad(actual, (hidden, backbone.head.weight), retain_graph=True),
        torch.autograd.grad(expected, (hidden, backbone.head.weight)),
    ):
        torch.testing.assert_close(
            got,
            want,
            atol=3e-4 if dtype == torch.bfloat16 else 1e-6,
            rtol=0.02 if dtype == torch.bfloat16 else 1e-5,
        )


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


@pytest.mark.parametrize("tile", [2, 3, 7])
@pytest.mark.parametrize("fused", [False, True])
def test_tiled_attention_and_block_replay_match(monkeypatch, tile, fused):
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda *args: torch.device("cpu"))
    torch.manual_seed(15)
    rt = runtime(monkeypatch, [0, 6, 20])
    reference = Blocks(model_args(), rt)
    for layer in reference.layers:
        if layer.attn.indexer is not None:
            layer.attn.indexer.use_fused_lightning_indexer = fused
    tiled = deepcopy(reference, {id(rt): rt})
    for layer in tiled.layers:
        layer.attn.query_tile_size = tile
        layer.attn.enable_long_sequence_chunking = True
        if layer.attn.indexer is not None:
            layer.attn.indexer.chunking_plan = LongSequenceChunkingPlan(index_query_tile=4)
    replayed = deepcopy(tiled, {id(rt): rt})
    recompute_modules(
        replayed, RecomputePlanConfig(apply_modules=["layers.{*}"], flatten_inputs=True, early_stop=False)
    )
    values = torch.randn(1, 20, 4, 8)
    results = []
    for model in (reference, tiled, replayed):
        inputs = values.clone().requires_grad_()
        outputs = model(inputs)
        grads = torch.autograd.grad(
            sum(out.square().sum() for out in outputs), (inputs, *model.parameters()), allow_unused=True
        )
        results.append((outputs, grads))
    for outputs, grads in results[1:]:
        for actual, expected in zip(outputs, results[0][0]):
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
        for actual, expected in zip(grads, results[0][1]):
            if expected is None:
                assert actual is None
            else:
                torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize("ratio", [2, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_unaligned_raw_halo_matches_full_prefix_loss_and_gradients(monkeypatch, ratio, dtype):
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda *args: torch.device("cpu"))
    torch.manual_seed(41)
    args = model_args()
    args.compress_ratios = (ratio,) * args.n_layers
    attention = CPAttention(0, args)
    attention = attention.bfloat16() if dtype == torch.bfloat16 else attention.float()
    initialize_deepseek_v41_model(attention)
    start, end = 16, 24
    halo_start = start - args.window_size + 1
    assert halo_start % ratio != 0
    latent = torch.randn(1, end - start, args.q_lora_rank, dtype=dtype, requires_grad=True)
    raw = torch.randn(1, end, args.head_dim, dtype=dtype, requires_grad=True)
    compressed = torch.randn(1, end // ratio, args.head_dim, dtype=dtype, requires_grad=True)
    freqs = attention.freqs_cis[start:end]
    positions = torch.arange(start, end)[:, None] - args.window_size + 1 + torch.arange(args.window_size)
    indices = torch.arange(end // ratio).expand(end - start, -1).clone()
    indices.masked_fill_(indices >= (torch.arange(start, end)[:, None] + 1) // ratio, -1)
    actual = attention._attention_tile(
        latent, freqs, raw[:, halo_start:end], compressed, indices, start, end, halo_start
    )

    # The untiled reference keeps the full document prefix and independent KV lengths.
    query = attention.wq_b(latent).unflatten(-1, (args.n_heads, args.head_dim))
    query = apply_rotary_emb(query, freqs)
    projection = SimpleNamespace(xs=latent, freqs_q=freqs, segment=SimpleNamespace(q_lo=start, q_hi=end))
    bounds = [torch.tensor([0, length], dtype=torch.int32) for length in (end - start, end, end // ratio)]
    expected = attention._apply_attention(
        [projection], query.squeeze(0), raw.squeeze(0), compressed.squeeze(0), indices, positions.int(), bounds
    )
    labels = torch.arange(end - start).reshape(1, -1) % args.dim
    labels[:, 2] = -100
    actual_loss = F.cross_entropy(actual.float().flatten(0, 1), labels.flatten())
    expected_loss = F.cross_entropy(expected.float().flatten(0, 1), labels.flatten())
    tolerance = dict(atol=3e-4, rtol=0.02) if dtype == torch.bfloat16 else dict(atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(actual, expected, **tolerance)
    torch.testing.assert_close(actual_loss, expected_loss, **tolerance)
    inputs = (latent, raw, compressed, *attention.parameters())
    actual_grads = torch.autograd.grad(actual_loss, inputs, retain_graph=True, allow_unused=True)
    expected_grads = torch.autograd.grad(expected_loss, inputs, allow_unused=True)
    for got, want in zip(actual_grads, expected_grads):
        if want is None:
            assert got is None
        else:
            torch.testing.assert_close(got, want, **tolerance)


@pytest.mark.parametrize(
    "options,expected",
    [
        ({}, 0),
        ({"long_sequence_chunking_plan": {}}, 0),
        ({"long_sequence_chunking_plan": {"index_query_tile": 0}}, 0),
        ({"long_sequence_chunking_plan": {"index_query_tile": 4}}, 4),
    ],
)
def test_index_query_tile_config_defaults_and_mapping(options, expected):
    args = ModelArgs(**options)
    assert args.long_sequence_chunking_plan.index_query_tile == expected
    assert not args.enable_long_sequence_chunking


@pytest.mark.parametrize("chunking_enabled", [False, True])
def test_fused_index_tiles_keep_local_queries_and_candidates(monkeypatch, chunking_enabled):
    from fsdp_turbo.models.deepseek.deepseek_v41 import cp_attention
    from fsdp_turbo.ops.cpu.lightning_indexer import fused_lightning_indexer_cpu

    torch.manual_seed(7)
    rt = runtime(monkeypatch, [0, 20], rank=1, size=2)
    args = model_args()
    args.enable_long_sequence_chunking = chunking_enabled
    attention = CPAttention(0, args).float()
    initialize_deepseek_v41_model(attention)
    attention.cp_runtime = rt
    indexer = attention.indexer
    indexer.use_fused_lightning_indexer = True
    indexer.is_candidate_source = True
    indexer.candidate_block_size = 2
    indexer.candidate_topk_blocks = 2
    projection = attention._project_documents(torch.randn(1, 10, 8), rt.plan)[0]
    keys = torch.randn(1, 10, 4)
    calls = []

    def traced(q, k, w, **kwargs):
        calls.append((q.shape[1], k.shape[1], kwargs.get("query_start")))
        return fused_lightning_indexer_cpu(q, k, w, **kwargs)

    monkeypatch.setattr(cp_attention, "fused_lightning_indexer", traced)
    indexer.chunking_plan = LongSequenceChunkingPlan(index_query_tile=0)
    full, full_candidates = attention._index_document(projection, keys, None)
    assert calls == [(20, 10, None)]
    calls.clear()
    indexer.chunking_plan = LongSequenceChunkingPlan(index_query_tile=4)
    tiled, candidates = attention._index_document(projection, keys, None)
    assert calls == ([(4, 7, 10), (4, 9, 14), (2, 10, 18)] if chunking_enabled else [(20, 10, None)])
    torch.testing.assert_close(tiled, full)

    candidate_start = 10 if chunking_enabled else 0
    torch.testing.assert_close(candidates[0], full_candidates[0][candidate_start:])
    torch.testing.assert_close(candidates[1], full_candidates[1][candidate_start:])
    indexer.is_candidate_source = False
    indexer.uses_candidates = True
    indexer.chunking_plan = LongSequenceChunkingPlan(index_query_tile=0)
    full, _ = attention._index_document(projection, keys, full_candidates)
    indexer.chunking_plan = LongSequenceChunkingPlan(index_query_tile=4)
    tiled, _ = attention._index_document(projection, keys, candidates)
    torch.testing.assert_close(tiled, full)


def test_nonstream_fused_indexer_keeps_unaligned_local_tail(monkeypatch):
    from fsdp_turbo.models.deepseek.deepseek_v41 import cp_attention
    from fsdp_turbo.ops.cpu.lightning_indexer import fused_lightning_indexer_cpu

    # A caller-supplied odd document boundary exposes the non-streaming tile path.
    rt = runtime(monkeypatch, [0, 21, 22], rank=1, size=2)
    attention = CPAttention(0, model_args()).float()
    initialize_deepseek_v41_model(attention)
    attention.cp_runtime = rt
    indexer = attention.indexer
    indexer.use_fused_lightning_indexer = True
    indexer.chunking_plan = LongSequenceChunkingPlan(index_query_tile=0)
    projection = attention._project_documents(torch.randn(1, 12, 8), rt.plan)[0]
    keys = torch.randn(1, 11, 4)
    calls = []

    def traced(query, key, weights, **kwargs):
        calls.append(query.shape[1])
        return fused_lightning_indexer_cpu(query, key, weights, **kwargs)

    monkeypatch.setattr(cp_attention, "fused_lightning_indexer", traced)
    indices, _ = attention._index_document(projection, keys, None)
    assert calls == [21]
    assert indices.shape[:2] == (1, 11)


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("chunk_loss", [False, True])
@pytest.mark.parametrize("same_geometry", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("reuse", [False, True])
def test_indexer_replay_preserves_loss_gradients_and_isolation(
    monkeypatch, streaming, chunk_loss, same_geometry, dtype, reuse
):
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
    args.enable_long_sequence_chunking = True
    args.long_sequence_chunking_plan = LongSequenceChunkingPlan(
        index_query_tile=4 if streaming else 0, attention_query_tile=3
    )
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


@pytest.mark.parametrize("tile", [0, 3])
@pytest.mark.parametrize("streaming", [False, True])
def test_packed_documents_match_independent_bsnd_attention(monkeypatch, tile, streaming):
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda *args: torch.device("cpu"))
    torch.manual_seed(23)
    rt = runtime(monkeypatch, [0, 6, 20])
    packed = CPAttention(0, model_args()).float()
    initialize_deepseek_v41_model(packed)
    packed.cp_runtime = rt
    packed.query_tile_size = tile
    packed.indexer.chunking_plan = LongSequenceChunkingPlan(index_query_tile=4 if streaming else 0)

    def reject_fused_tiles(*args, **kwargs):
        pytest.fail("Non-fused TND must use dense selection regardless of index_query_tile")

    monkeypatch.setattr(packed, "_index_document", reject_fused_tiles)
    independent = [Attention(0, model_args()).float() for _ in range(2)]
    for model in independent:
        model.load_state_dict(packed.state_dict())
    hidden = torch.randn(1, 20, 8, requires_grad=True)
    actual, _ = packed(hidden, 0, cp_state=ContextParallelAttentionState(tnd_documents={}))
    expected = torch.cat([model(part, 0) for model, part in zip(independent, hidden.split([6, 14], dim=1))], dim=1)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    actual_grads = torch.autograd.grad(
        actual.square().sum(), (hidden, *packed.parameters()), retain_graph=True, allow_unused=True
    )
    reference_inputs = torch.autograd.grad(expected.square().sum(), hidden, retain_graph=True)[0]
    torch.testing.assert_close(actual_grads[0], reference_inputs, atol=2e-6, rtol=2e-5)
    per_doc_grads = [
        torch.autograd.grad(expected.square().sum(), tuple(model.parameters()), retain_graph=True, allow_unused=True)
        for model in independent
    ]
    for got, first, second in zip(actual_grads[1:], *per_doc_grads):
        if first is None:
            assert second is None and got is None
        else:
            torch.testing.assert_close(got, first + second, atol=2e-6, rtol=2e-5)


def _distributed_worker(rank, store, exchange_style, ratio, fused, streaming, reuse):
    from datetime import timedelta
    from unittest.mock import patch
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        torch.manual_seed(31)
        rt = TNDRuntime(dist.group.WORLD, exchange_style)
        ends = [0, 6, 46] if ratio == 2 else [0, 8, 52]
        total = ends[-1]
        rt.lcm, rt.window = ratio, 4
        rt.start_batch(ends)
        full_hidden = torch.randn(1, total, 4, requires_grad=True)
        local_hidden = full_hidden.detach()[:, rt.plan.local_start : rt.plan.local_end].clone().requires_grad_()
        backbone = nn.Module()
        backbone.head = nn.Linear(4, 7, bias=False)
        backbone.head.compute_dtype = torch.float32
        adapter = DeepseekV41ForCausalLMAdapter(backbone, SimpleNamespace(), chunk_loss=True, chunk_loss_size=3)
        adapter.tnd_context_parallel = rt
        labels = torch.arange(total).reshape(1, -1) % 7
        actual = adapter.model.head(local_hidden, partial(adapter._cp_chunk_loss_function, group=rt.group), labels)
        targets = shifted_targets(labels, ends, [0, total], 0)
        expected = F.cross_entropy(F.linear(full_hidden, backbone.head.weight).flatten(0, 1), targets.flatten())
        torch.testing.assert_close(actual, expected)
        local_grad, weight_grad = torch.autograd.grad(actual, (local_hidden, backbone.head.weight))
        full_grad, full_weight_grad = torch.autograd.grad(expected, (full_hidden, backbone.head.weight))
        torch.testing.assert_close(local_grad / 2, full_grad[:, rt.plan.local_start : rt.plan.local_end])
        dist.all_reduce(weight_grad)
        torch.testing.assert_close(weight_grad / 2, full_weight_grad)
        single_groups = [dist.new_group([member]) for member in range(2)]
        full_rt = TNDRuntime(single_groups[rank], exchange_style)
        full_rt.lcm, full_rt.window = ratio, 4
        full_rt.start_batch(ends)

        # Inspect exact raw halos whose starts fall inside compression groups.
        if exchange_style == "halo_prefix":
            local_rows = {
                segment.doc_id: full_hidden.detach()[
                    :, ends[segment.doc_id] + segment.q_lo : ends[segment.doc_id] + segment.q_hi
                ]
                .clone()
                .requires_grad_()
                for segment in rt.plan.docs
            }
            buffers = rt.gather_document_rows(local_rows, 1, "raw")
            for segment in rt.plan.docs:
                lo, hi = rt.plan.row_ranges(1)[segment.doc_id]
                assert lo == max(0, segment.q_lo - rt.window + 1)
                assert hi - lo <= segment.q_hi - segment.q_lo + rt.window - 1
                if lo:
                    assert lo % ratio != 0
                torch.testing.assert_close(
                    buffers[segment.doc_id], full_hidden[:, ends[segment.doc_id] + lo : ends[segment.doc_id] + hi]
                )
            sum(value.sum() for value in buffers.values()).backward()
            # Every local row is consumed locally; halo rows add remote contributions.
            assert all(torch.all(value.grad >= 1) for value in local_rows.values())

            def reject_full_stream(*args, **kwargs):
                raise AssertionError("halo attention must not gather the full raw or compressed stream")

            rt.gather_stream = reject_full_stream
        from fsdp_turbo.models.deepseek.deepseek_v41 import cp_attention

        with (
            patch.object(cp_attention, "indexed_sparse_attention", _reference_tnd_attention),
            patch.object(torch.accelerator, "current_accelerator", lambda *args: torch.device("cpu")),
            patch.object(
                cp_attention,
                "fused_lightning_indexer",
                wraps=cp_attention.fused_lightning_indexer,
            ) as indexer,
        ):
            args = model_args()
            args.max_seq_len = 64
            args.reuse_tnd_indexer_on_recompute = reuse
            args.compress_ratios = (0, ratio, 1, 1)
            args.kv_source_layers = (1, 2)
            args.index_source_layers = (1, 2, 3)
            args.candidate_source_layer = 2
            args.candidate_topk_blocks = 2
            args.candidate_block_size = 2
            reference = Blocks(args, rt)
            if fused:
                # The eager fused-op backend accepts small test dimensions.
                for layer in reference.layers:
                    if layer.attn.indexer is not None:
                        layer.attn.indexer.use_fused_lightning_indexer = True
                        layer.attn.enable_long_sequence_chunking = True
                        layer.attn.indexer.chunking_plan = LongSequenceChunkingPlan(index_query_tile=4)
            complete = deepcopy(reference, {id(rt): full_rt})
            tiled = deepcopy(reference, {id(rt): rt})
            for layer in tiled.layers:
                layer.attn.query_tile_size = 3
                if streaming and layer.attn.indexer is not None:
                    layer.attn.indexer.chunking_plan = LongSequenceChunkingPlan(index_query_tile=5)
            replayed = deepcopy(tiled, {id(rt): rt})
            recompute_modules(
                replayed, RecomputePlanConfig(apply_modules=["layers.{*}"], flatten_inputs=True, early_stop=False)
            )
            full_values = torch.randn(1, total, 4, 8, requires_grad=True)
            full_outputs = complete(full_values)
            full_grads = torch.autograd.grad(
                sum(out.square().sum() for out in full_outputs),
                (full_values, *complete.parameters()),
                allow_unused=True,
            )
            keep = slice(rt.plan.local_start, rt.plan.local_end)
            values = full_values.detach()[:, keep]
            results = []
            for model in (reference, tiled, replayed):
                rt.start_batch(ends)
                hidden = values.clone().requires_grad_()
                outputs = model(hidden)
                calls_after_forward = indexer.call_count
                grads = torch.autograd.grad(
                    sum(out.square().sum() for out in outputs), (hidden, *model.parameters()), allow_unused=True
                )
                assert rt.plan.cu_ends == tuple(ends)
                if model is replayed and not reuse and fused:
                    assert indexer.call_count > calls_after_forward
                else:
                    assert indexer.call_count == calls_after_forward
                assert _tnd_indexer_state(rt).get("position") is None
                if not reuse:
                    assert _tnd_indexer_state(rt).get("cache") is None
                results.append((outputs, grads))
                for actual_output, expected_output in zip(outputs, full_outputs):
                    torch.testing.assert_close(actual_output, expected_output[:, keep], atol=3e-5, rtol=3e-4)
                torch.testing.assert_close(grads[0], full_grads[0][:, keep], atol=3e-5, rtol=3e-4)
                for actual_grad, expected_grad in zip(grads[1:], full_grads[1:]):
                    if expected_grad is None:
                        assert actual_grad is None
                    else:
                        summed_grad = actual_grad.clone()
                        dist.all_reduce(summed_grad)
                        torch.testing.assert_close(summed_grad, expected_grad, atol=3e-5, rtol=3e-4)
            for outputs, grads in results[1:]:
                for actual, expected in zip(outputs, results[0][0]):
                    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-4)
                for actual, expected in zip(grads, results[0][1]):
                    if expected is None:
                        assert actual is None
                    else:
                        torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-4)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize("exchange_style", ["halo_prefix", "full_prefix"])
@pytest.mark.parametrize("ratio", [2, 4])
@pytest.mark.parametrize("fused,streaming", [(False, False), (False, True), (True, True)])
@pytest.mark.parametrize("reuse", [False, True])
def test_two_rank_tnd_recompute(tmp_path, exchange_style, ratio, fused, streaming, reuse):
    torch.multiprocessing.spawn(
        _distributed_worker,
        args=((tmp_path / "tnd_store").as_uri(), exchange_style, ratio, fused, streaming, reuse),
        nprocs=2,
        join=True,
    )


@pytest.mark.parametrize("ratio", [1, 2])
def test_kernel_and_backward_receive_normalized_cp_lengths(monkeypatch, ratio):
    from fsdp_turbo.ops.sparse_flash_mla import sparse_flash_mla_ascendc as sparse_attention

    calls = {}

    def metadata(**kwargs):
        calls["metadata"] = kwargs
        return torch.empty(1, dtype=torch.int32)

    def forward(query, **kwargs):
        calls["forward"] = kwargs
        return query.clone(), query.new_zeros(query.shape[:-1], dtype=torch.float32)

    def backward(query, grad, output, lse, **kwargs):
        calls["backward"] = kwargs
        return grad, torch.zeros_like(kwargs["ori_kv"]), torch.zeros_like(kwargs["cmp_kv"]), kwargs["sinks"] * 0

    monkeypatch.setattr(sparse_attention, "_is_a2_or_a3", lambda device: False)
    monkeypatch.setattr(
        sparse_attention,
        "_get_cann_ops",
        lambda: SimpleNamespace(
            sparse_flash_mla_metadata=metadata,
            sparse_flash_mla_grad_metadata=metadata,
            sparse_flash_mla=forward,
            sparse_flash_mla_grad=backward,
        ),
    )
    query = torch.randn(6, 2, 512, requires_grad=True)
    raw = torch.randn(10, 512, requires_grad=True)
    compressed = torch.randn(12 // ratio, 512, requires_grad=True)
    indices = torch.zeros(6, 3, dtype=torch.int32)
    bounds = dict(
        cu_seqlens=torch.tensor([0, 2, 6], dtype=torch.int64),
        cu_seqlens_ori_kv=torch.tensor([0, 4, 10], dtype=torch.int64),
        cu_seqlens_cmp_kv=torch.tensor([0, 4 // ratio, 12 // ratio], dtype=torch.int64),
    )
    result = sparse_attention._attention(
        query,
        raw,
        compressed,
        indices,
        torch.zeros(2, requires_grad=True),
        512**-0.5,
        ratio,
        4,
        layout="TND",
        **bounds,
    )
    result.sum().backward()
    for stage in ("forward", "backward", "metadata"):
        got = calls[stage]
        for key, expected in (
            ("cu_seqlens_q", [0, 2, 6]),
            ("cu_seqlens_ori_kv", [0, 4, 10]),
            ("cu_seqlens_cmp_kv", [0, 4 // ratio, 12 // ratio]),
        ):
            assert got[key].dtype == torch.int32
            assert got[key].tolist() == expected
        if ratio == 1:
            assert got["cmp_residual_kv"] is None
        else:
            assert got["cmp_residual_kv"].tolist() == [0, 0]
        assert got["ori_mask_mode"] == 4 and got["cmp_mask_mode"] == 3
    assert calls["forward"]["cmp_sparse_indices"].shape == (6, 1, 512)
    assert calls["forward"]["cmp_sparse_indices"][..., 3:].eq(-1).all()


@pytest.mark.parametrize("start,length,ratio", [(0, 4, 2), (10, 4, 2), (18, 2, 2), (9, 3, 1)])
def test_indexer_metadata_right_aligns_local_queries(start, length, ratio):
    from fsdp_turbo.ops.npu.lightning_indexer import _sequence_metadata

    query = torch.empty(1, length, 32, 128)
    cu_q, used_q, used_k, residual = _sequence_metadata(query, (start + length) // ratio, ratio, None, start)
    assert cu_q.tolist() == [0, length]
    assert used_q.tolist() == [length]
    assert used_k.tolist() == [(start + length) // ratio]
    assert used_q.dtype == used_k.dtype == cu_q.dtype == torch.int32
    if ratio == 1:
        assert residual is None
    else:
        assert residual.tolist() == [(start + length) % ratio]
