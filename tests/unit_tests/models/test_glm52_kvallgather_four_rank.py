# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Four-rank CPU/gloo verification of Ulysses x KV-AllGather CP for GLM-5.2.

Runs two topologies against a single-process full-sequence reference:

- ``K=4, U=1``: flat KV-AllGather (the local shard is two macro chunks).
- ``K=2, U=2``: nested Ulysses (heads split over U) + KV-AllGather (over K).

The local shard is the micro chunk ``u`` of macro chunks ``k`` and
``2K-1-k``.  Layer-0 attention outputs, DSA top-k, logits, loss and one
parameter gradient are compared against the reference.
"""

import os
import unittest

import torch

from tests.unit_tests.fake_parallel_state import FakeParallelState, inject_parallel_state
from tests.unit_tests.models.glm52_test_utils import (
    build_config,
    force_cpu_ops,
    run_gloo_workers,
)

SEQ_LEN = 16

MODEL_KNOBS = dict(
    use_sparse_flash_attn=True,
    # The fused interface is required; on CPU it dispatches to the torch
    # implementation of the same operator.
    use_fused_lightning_indexer=True,
    indexer_loss_coeff=0.0,
    # Selecting all causal keys keeps the full-sequence and per-macro paths
    # from diverging on near-tie top-k flips; the prefix top-k arithmetic is
    # covered by the dedicated indexer unit test.
    index_topk=SEQ_LEN,
    use_grouped_expert_matmul=True,
    enable_chunk_loss=True,
    chunk_loss_size=5,
)


def _build_inputs():
    torch.manual_seed(0)
    input_ids = torch.randint(0, 128, (1, SEQ_LEN))
    attention_mask = torch.ones(1, SEQ_LEN, dtype=torch.long)
    labels = input_ids.clone()
    return input_ids, attention_mask, labels


def _make_groups(rank, world, kv_size, ulysses_size):
    import torch.distributed as dist

    ulysses_group = None
    kv_group = None
    if ulysses_size == 2:
        ulysses_01 = dist.new_group([0, 1])
        ulysses_23 = dist.new_group([2, 3])
        ulysses_group = ulysses_01 if rank < 2 else ulysses_23
    elif ulysses_size == world:
        ulysses_group = dist.group.WORLD

    if kv_size == 2:
        kv_02 = dist.new_group([0, 2])
        kv_13 = dist.new_group([1, 3])
        kv_group = kv_02 if rank % 2 == 0 else kv_13
    elif kv_size == world:
        kv_group = dist.group.WORLD
    return ulysses_group, kv_group


def _forward_capture(model, input_ids, attention_mask, position_ids):
    """Run the backbone and capture every layer/attention output."""
    captured = {}

    def _capture_attn(index):
        def hook(_m, _i, output):
            captured[f"attn{index}"] = output
            if index == 0:
                captured["attn"] = output

        return hook

    def _capture_hidden(index):
        def hook(_m, _i, output):
            captured[f"hidden{index}"] = output[0]

        return hook

    handles = []
    for index, layer in enumerate(model.model.layers):
        handles.append(layer.register_forward_hook(_capture_hidden(index)))
        handles.append(layer.self_attn.register_forward_hook(_capture_attn(index)))
    try:
        with torch.no_grad():
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
            ).logits
    finally:
        for handle in handles:
            handle.remove()
    return logits, captured


def _run_kvallgather(rank, world, kv_size, ulysses_size):
    import torch.distributed as dist

    from fsdp_turbo.distributed.context_parallel.batch import balanced_cp_indices
    from fsdp_turbo.models.glm.glm52 import Glm52ForCausalLM

    ulysses_group, kv_group = _make_groups(rank, world, kv_size, ulysses_size)

    full_ids, full_mask, full_labels = _build_inputs()
    position_ids = torch.arange(SEQ_LEN).unsqueeze(0)

    # Full-sequence single-rank reference, captured before installing the CP
    # topology (the attention reads the global parallel-state singleton).
    inject_parallel_state(FakeParallelState())
    torch.manual_seed(42)
    reference = Glm52ForCausalLM(build_config(**MODEL_KNOBS))
    reference.train()
    reference_logits, reference_caps = _forward_capture(reference, full_ids, full_mask, position_ids)
    reference_loss_tensor = reference(
        input_ids=full_ids,
        attention_mask=full_mask,
        position_ids=position_ids,
        labels=full_labels,
        use_cache=False,
    ).loss
    reference_loss = reference_loss_tensor.item()
    reference_loss_tensor.backward()

    # Same weights, now with the requested CP topology.
    inject_parallel_state(
        FakeParallelState(
            ulysses_size=ulysses_size,
            kvallgather_size=kv_size,
            ulysses_group=ulysses_group,
            kvallgather_group=kv_group,
            cp_group=dist.group.WORLD,
        )
    )
    torch.manual_seed(42)
    model = Glm52ForCausalLM(build_config(**MODEL_KNOBS))
    model.train()

    kv_rank = dist.get_rank(kv_group) if kv_group is not None else 0
    ulysses_rank = dist.get_rank(ulysses_group) if ulysses_group is not None else 0
    local_index = balanced_cp_indices(SEQ_LEN, kv_size, ulysses_size, kv_rank, ulysses_rank)
    local_ids = full_ids.index_select(1, local_index)
    local_mask = full_mask.index_select(1, local_index)
    local_positions = position_ids.index_select(1, local_index)

    outputs = model(
        input_ids=local_ids,
        attention_mask=local_mask,
        position_ids=local_positions,
        labels=full_labels,
        use_cache=False,
    )
    outputs.loss.backward()

    local_logits, local_caps = _forward_capture(model, local_ids, local_mask, local_positions)

    # DSA top-k rows are the full macro pair (S/K tokens) after the Ulysses
    # gather; compare their causal-valid sets against the full reference.
    macro_positions = balanced_cp_indices(SEQ_LEN, kv_size, 1, kv_rank, 0)
    topk_layer_mismatches = []
    for index in range(len(model.model.layers)):
        layer_local = local_caps[f"attn{index}"][2]
        layer_reference = reference_caps[f"attn{index}"][2].index_select(1, macro_positions)
        mismatches = []
        for p in range(macro_positions.numel()):
            pos = int(macro_positions[p])
            local_valid = sorted({int(j) for j in layer_local[0, p].tolist() if 0 <= j <= pos})
            reference_valid = sorted({int(j) for j in layer_reference[0, p].tolist() if 0 <= j <= pos})
            if local_valid != reference_valid:
                mismatches.append((p, pos, local_valid, reference_valid))
        if mismatches:
            topk_layer_mismatches.append((index, mismatches))
    assert not topk_layer_mismatches, (
        f"rank {rank} (k={kv_rank}, u={ulysses_rank}) per-layer top-k mismatches: {topk_layer_mismatches}"
    )

    layer_diffs = []
    for index in range(len(model.model.layers)):
        reference_hidden = reference_caps[f"hidden{index}"].index_select(1, local_index)
        local_hidden = local_caps[f"hidden{index}"]
        layer_diffs.append((index, float((local_hidden - reference_hidden).abs().max())))
    assert all(diff < 2e-2 for _, diff in layer_diffs), (
        f"rank {rank} (k={kv_rank}, u={ulysses_rank}) layer diffs: {layer_diffs}"
    )

    torch.testing.assert_close(
        local_caps["attn"][0],
        reference_caps["attn"][0].index_select(1, local_index),
        rtol=2e-2,
        atol=2e-2,
    )
    torch.testing.assert_close(local_logits, reference_logits.index_select(1, local_index), rtol=2e-2, atol=2e-2)
    assert abs(outputs.loss.item() - reference_loss) < 1e-3, (
        f"rank {rank}: CP loss {outputs.loss.item()} != reference {reference_loss}"
    )

    # The CP loss all-reduce multiplies local gradients by cp_size; the
    # average over the ranks therefore matches the reference gradient.
    parameter = model.model.layers[0].self_attn.q_a_proj.weight
    grad = parameter.grad.detach().clone()
    dist.all_reduce(grad)
    grad /= world
    reference_grad = reference.model.layers[0].self_attn.q_a_proj.weight.grad
    torch.testing.assert_close(grad, reference_grad, rtol=5e-2, atol=5e-3)


def _worker(rank, world, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    import torch.distributed as dist

    force_cpu_ops()
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        # Both topologies share one process group: K=4 (flat KV-AllGather)
        # then K=2/U=2 (nested Ulysses x KV-AllGather).
        _run_kvallgather(rank, world, kv_size=4, ulysses_size=1)
        _run_kvallgather(rank, world, kv_size=2, ulysses_size=2)
        if rank == 0:
            print("[glm52-kvallgather-4rank] BOTH TOPOLOGIES PASSED", flush=True)
    finally:
        dist.destroy_process_group()


class TestGlm52KvAllGatherFourRank(unittest.TestCase):
    def test_kvallgather_topologies(self):
        run_gloo_workers(_worker, 4)


if __name__ == "__main__":
    unittest.main()
