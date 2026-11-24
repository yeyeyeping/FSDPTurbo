# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Packed-TND chunk loss preserves global targets, normalization and gradients."""

from datetime import timedelta
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.utils._pytree import tree_flatten

from fsdp_turbo.distributed.context_parallel.kv_allgather.tnd import TNDRuntime, shifted_targets
from fsdp_turbo.models.deepseek.deepseek_v41.adapter import (
    DeepseekV41CausalLMOutput,
    DeepseekV41ForCausalLMAdapter,
)


class _Backbone(nn.Module):
    def __init__(self, hidden_states, dtype=torch.float32):
        super().__init__()
        self.hidden_states = hidden_states
        self.head = nn.Linear(hidden_states.size(-1), 7, bias=False).to(dtype)
        self.head.compute_dtype = dtype
        self.layers = nn.ModuleList([nn.Module()])
        self.layers[0].attn = nn.Module()

    def forward_backbone(self, *_args, **_kwargs):
        return self.hidden_states, None, None


def _runtime(monkeypatch, ends, rank=0, size=1):
    monkeypatch.setattr(dist, "get_rank", lambda group=None: rank)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: size)
    runtime = TNDRuntime(None, "halo_prefix")
    runtime.lcm = 2
    runtime.start_batch(ends)
    return runtime


@pytest.mark.parametrize("with_logits", [False, True])
def test_fsdp_can_find_loss_in_model_output(with_logits):
    loss = torch.tensor(1.0, requires_grad=True)
    logits = torch.randn(1, 2, 3, requires_grad=True) if with_logits else None
    leaves, _ = tree_flatten(DeepseekV41CausalLMOutput(loss=loss, logits=logits))
    assert any(value is loss for value in leaves)
    if with_logits:
        assert any(value is logits for value in leaves)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("ignored", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("padding", [False, True])
def test_chunk_loss_matches_full_stream_gradients(monkeypatch, rank, ignored, dtype, padding):
    torch.manual_seed(11)
    runtime = _runtime(monkeypatch, [0, 4, 14], rank, 2)
    # group=None isolates the local contribution; the denominator remains global.
    hidden = torch.randn(1, runtime.plan.local_end - runtime.plan.local_start, 4, requires_grad=True)
    backbone = _Backbone(hidden, dtype)
    model = DeepseekV41ForCausalLMAdapter(backbone, SimpleNamespace(), chunk_loss=True, chunk_loss_size=3)
    model.set_tnd_context_parallel(runtime)
    labels = torch.tensor([[0, 1, 2, 3, 4, -100, 6, 0, 1, 2, 3, 4, 5, 6]])
    if ignored:
        labels.fill_(-100)
    mask = torch.ones_like(labels)
    if padding:
        mask[:, 2:4] = 0
        mask[:, 11:] = 0
    labels = labels.masked_fill(mask == 0, -100)
    batch = runtime.split_batch(
        {
            "input_ids": torch.arange(14).reshape(1, -1),
            "labels": labels,
            "attention_mask": mask,
            "actual_seq_len": torch.tensor([4, 14]),
        }
    )
    actual = model.model.head(hidden, partial(model._cp_chunk_loss_function, group=None), batch["labels"])
    targets = shifted_targets(labels, [0, 4, 14], [0, 14], 0)
    expected = F.cross_entropy(
        F.linear(hidden.to(dtype), backbone.head.weight).float().flatten(0, 1),
        targets[:, runtime.plan.local_start : runtime.plan.local_end].flatten(),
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


@pytest.mark.parametrize("size,rank", [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("with_labels", [False, True])
def test_tnd_forward_uses_chunked_head_only_with_labels(monkeypatch, size, rank, with_labels):
    torch.manual_seed(29)
    runtime = _runtime(monkeypatch, [0, 4, 14], rank, size)
    hidden = torch.randn(1, runtime.plan.local_end - runtime.plan.local_start, 4, requires_grad=True)
    backbone = _Backbone(hidden)
    model = DeepseekV41ForCausalLMAdapter(
        backbone,
        SimpleNamespace(
            ops={"sparse_flash_mla": "ascendc"},
            compress_ratios=(2,),
            n_layers=1,
            use_fused_lightning_indexer=False,
        ),
        chunk_loss=True,
        chunk_loss_size=3,
    )
    driven = model.set_tnd_context_parallel(runtime)
    assert driven == [backbone.layers[0].attn]
    assert backbone.cp_runtime is runtime
    assert driven[0].cp_runtime is runtime
    labels = torch.arange(14).reshape(1, -1) % 7
    batch = runtime.split_batch(
        dict(
            input_ids=labels,
            attention_mask=torch.ones_like(labels),
            actual_seq_len=torch.tensor([4, 14]),
            sfa_layout="TND",
            **({"labels": labels} if with_labels else {}),
        )
    )
    output = model(**batch)
    logits = F.linear(hidden, backbone.head.weight)
    if with_labels:
        targets = shifted_targets(labels, [0, 4, 14], [0, 14], 0)
        expected = (
            F.cross_entropy(
                logits.flatten(0, 1),
                targets[:, runtime.plan.local_start : runtime.plan.local_end].flatten(),
                reduction="sum",
            )
            / targets.ne(-100).sum()
        )
        torch.testing.assert_close(output.loss, expected)
        assert output.logits is None
    else:
        assert output.loss is None
        torch.testing.assert_close(output.logits, logits)


def _distributed_chunk_loss_worker(rank, store, exchange_style, ignored):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        torch.manual_seed(31)
        runtime = TNDRuntime(dist.group.WORLD, exchange_style)
        ends = [0, 6, 46]
        total = ends[-1]
        runtime.lcm = 2
        runtime.start_batch(ends)
        full_hidden = torch.randn(1, total, 4, requires_grad=True)
        keep = slice(runtime.plan.local_start, runtime.plan.local_end)
        local_hidden = full_hidden.detach()[:, keep].clone().requires_grad_()
        backbone = _Backbone(local_hidden)
        model = DeepseekV41ForCausalLMAdapter(backbone, SimpleNamespace(), chunk_loss=True, chunk_loss_size=3)
        model.set_tnd_context_parallel(runtime)
        labels = torch.arange(total).reshape(1, -1) % 7
        labels[:, 3:6] = -100
        labels[:, -3:] = -100
        if ignored:
            labels.fill_(-100)
        actual = model.model.head(local_hidden, partial(model._cp_chunk_loss_function, group=runtime.group), labels)
        targets = shifted_targets(labels, ends, [0, total], 0)
        expected = F.cross_entropy(
            F.linear(full_hidden, backbone.head.weight).flatten(0, 1), targets.flatten(), reduction="sum"
        ) / targets.ne(-100).sum().clamp_min(1)
        torch.testing.assert_close(actual, expected)
        local_grad, weight_grad = torch.autograd.grad(actual, (local_hidden, backbone.head.weight))
        full_grad, full_weight_grad = torch.autograd.grad(expected, (full_hidden, backbone.head.weight))
        torch.testing.assert_close(local_grad / 2, full_grad[:, keep])
        dist.all_reduce(weight_grad)
        torch.testing.assert_close(weight_grad / 2, full_weight_grad)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize("exchange_style", ["halo_prefix", "full_prefix"])
@pytest.mark.parametrize("ignored", [False, True])
def test_two_rank_tnd_chunk_loss(tmp_path, exchange_style, ignored):
    torch.multiprocessing.spawn(
        _distributed_chunk_loss_worker,
        args=((tmp_path / "tnd_chunk_loss_store").as_uri(), exchange_style, ignored),
        nprocs=2,
        join=True,
    )
