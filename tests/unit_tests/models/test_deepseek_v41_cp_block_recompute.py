"""Full CP block replay preserves cross-layer gradients and releases internal activations."""

from copy import deepcopy
from datetime import timedelta
import weakref

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from fsdp_turbo.memory.recompute.recompute import RecomputePlanConfig, recompute_modules
from fsdp_turbo.models.deepseek.deepseek_v41 import context_parallel
from fsdp_turbo.models.deepseek.deepseek_v41.layers import Block, make_identity_pre_mix
from fsdp_turbo.models.deepseek.deepseek_v41.model_args import LongSequenceChunkingPlan, ModelArgs
from fsdp_turbo.models.deepseek.deepseek_v41.runtime import ContextParallelAttentionState
from fsdp_turbo.ops.lightning_indexer_v2 import lightning_indexer_v2_eager


class _Blocks(nn.Module):
    def __init__(self, tile_size, *, enabled=True, stream=True):
        super().__init__()
        args = ModelArgs(
            enable_long_sequence_chunking=enabled,
            long_sequence_chunking_plan=LongSequenceChunkingPlan(
                attention_query_tile=tile_size,
                index_query_tile=4 if stream else 0,
            ),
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
            window_size=3,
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
        self.layers = nn.ModuleList([Block(i, args).float() for i in range(args.n_layers)])
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.uniform_(-0.1, 0.1)

    def forward(self, hidden, group):
        pre_mix = make_identity_pre_mix(hidden, 4)
        state = ContextParallelAttentionState()
        for layer in self.layers:
            hidden, pre_mix, state = layer(hidden, 0, pre_mix, None, cp_group=group, cp_state=state)
        return hidden, pre_mix, state.compress_kv


@pytest.mark.parametrize(("enabled", "stream", "tile"), [(False, True, 3), (True, False, 3), (True, True, 0)])
def test_chunking_switches_select_independent_paths(monkeypatch, enabled, stream, tile):
    monkeypatch.setattr(context_parallel.dist, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(context_parallel.dist, "get_rank", lambda group=None: 0)
    score_shapes = []
    original = lightning_indexer_v2_eager.select_compressed_keys

    def trace(query, keys, weights, **kwargs):
        score_shapes.append((query.shape[1], keys.shape[1]))
        assert kwargs["selection_tiles"] is None
        return original(query, keys, weights, **kwargs)

    monkeypatch.setattr(lightning_indexer_v2_eager, "select_compressed_keys", trace)
    model = _Blocks(tile, enabled=enabled, stream=stream)
    first = model.layers[0]
    assert first.shared_expert_chunk_size == (2048 if enabled else 0)
    assert first.mhc_pre.sequence_tile_size == (2048 if enabled else 0)
    lengths = []
    first.attn.wq_b.register_forward_pre_hook(lambda _, inputs: lengths.append(inputs[0].shape[1]))
    model(torch.randn(1, 12, 4, 8), object())
    assert score_shapes and all(shape == (12, 6) for shape in score_shapes)
    assert lengths == ([3] * 4 if enabled and tile else [12])


def test_cp_block_recompute_releases_internal_hc(monkeypatch):
    monkeypatch.setattr(context_parallel.dist, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(context_parallel.dist, "get_rank", lambda group=None: 0)
    model = _Blocks(3)
    layer = model.layers[0]
    original_post = layer.hc_post
    residuals = []

    def observe_post(*args):
        result = original_post(*args)
        residuals.append(weakref.ref(result))
        return result

    monkeypatch.setattr(layer, "hc_post", observe_post)
    inputs = torch.randn(1, 12, 4, 8, requires_grad=True)
    group = object()

    def first_residual_is_alive():
        residuals.clear()
        # Keep saved tensor objects observable by weak reference while the output graph is live.
        with torch.autograd.graph.saved_tensors_hooks(lambda tensor: tensor, lambda tensor: tensor):
            outputs = model(inputs, group)
        assert outputs[0].requires_grad
        return residuals[0]() is not None

    assert first_residual_is_alive()
    recompute_modules(model, RecomputePlanConfig(apply_modules=["layers.{*}"], flatten_inputs=True, early_stop=False))
    assert not first_residual_is_alive()


def _distributed_recompute_worker(rank, init_method):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        torch.manual_seed(29)
        eager = _Blocks(3)
        replayed = deepcopy(eager)
        recompute_modules(
            replayed,
            RecomputePlanConfig(
                apply_modules=["layers.{*}"],
                flatten_inputs=True,
                early_stop=False,
            ),
        )
        # Exercise nested attention checkpoints, distinct shards and both KV source groups.
        inputs = torch.randn(1, 12, 4, 8) + rank
        results = []
        for model in (eager, replayed):
            hidden = inputs.clone().requires_grad_()
            outputs = model(hidden, dist.group.WORLD)
            gradients = torch.autograd.grad(
                sum(output.square().sum() for output in outputs),
                (hidden, *model.parameters()),
                allow_unused=True,
            )
            results.append((outputs, gradients))
        for actual, expected in zip(results[1][0], results[0][0], strict=True):
            torch.testing.assert_close(actual, expected)
        for actual, expected in zip(results[1][1], results[0][1], strict=True):
            if expected is None:
                assert actual is None
            else:
                torch.testing.assert_close(actual, expected)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires the Gloo CPU backend")
def test_cp_block_recompute_with_two_ranks(tmp_path):
    mp.spawn(_distributed_recompute_worker, args=((tmp_path / "store").as_uri(),), nprocs=2, join=True)
