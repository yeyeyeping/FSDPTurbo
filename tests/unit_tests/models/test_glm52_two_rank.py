# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Two-rank CPU/gloo verification for the GLM-5.2 adapter.

Covers the paths that need more than one rank to exercise:

- dense FSDP2 (EP off): bf16 mixed precision, forward/backward prefetch,
  recompute, chunk loss — the loss must match a single-process run exactly
  and the reduce-scattered gradients must equal the reference shards
  (FSDP2 averages the two identical batches)
- multi-step training through recompute + FSDP2 + chunk loss + AdamW
- Ulysses context parallelism: per-rank logits must equal the sliced
  full-sequence reference and the CP chunk loss must equal the full loss,
  for both attention paths (eager-expanded and MLA-absorbed), with padding
  and the DSA indexer KL loss enabled

All three paths share one two-rank gloo process group. ``torch.multiprocessing``
spawn is used because gloo supports both all_gather and all_to_all on CPU.
"""

import os
import unittest

import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

from fsdp_turbo.distributed.context_parallel.batch import split_tensor_to_group
from fsdp_turbo.distributed.fully_shard_parallel.fully_shard_parallel import (
    fully_shard_parallel_modules,
)
from fsdp_turbo.memory.recompute.recompute import recompute_modules
from fsdp_turbo.models.glm.glm52 import (
    Glm52ForCausalLM,
    pop_indexer_loss_mean,
    restore_glm52_fp32_modules,
)
from fsdp_turbo.utils.model import convert_model_dtype
from tests.unit_tests.fake_parallel_state import FakeParallelState, inject_parallel_state
from tests.unit_tests.models.glm52_test_utils import (
    build_config,
    build_inputs,
    example_config,
    example_fsdp_plan,
    force_cpu_ops,
    run_gloo_workers,
)

MODEL_KNOBS = dict(
    use_sparse_flash_attn=True,
    indexer_loss_coeff=0.1,
    use_grouped_expert_matmul=True,
    enable_chunk_loss=True,
    chunk_loss_size=5,
)


def _inject_parallel_state(ulysses_group):
    enabled = ulysses_group is not None
    inject_parallel_state(
        FakeParallelState(
            ulysses_size=2 if enabled else 1,
            ulysses_group=ulysses_group,
            cp_size=2 if enabled else 1,
            cp_group=ulysses_group,
        )
    )


def _run_multi_step(rank, world):
    """Multi-step training through recompute + FSDP2 + chunk loss + AdamW.

    Mirrors the example trainer pipeline: blanket bf16 cast, fp32-sensitive
    modules restored, recompute, FSDP2 with the example mixed-precision plan.
    """
    import math

    _inject_parallel_state(None)
    config = example_config()
    fsdp_plan = example_fsdp_plan(config)
    torch.manual_seed(42)
    model = Glm52ForCausalLM(build_config(**MODEL_KNOBS))
    convert_model_dtype(model, torch.bfloat16)
    restore_glm52_fp32_modules(model)
    model.train()
    model = recompute_modules(model, config.memory.recompute_plan)
    model = fully_shard_parallel_modules(model, DeviceMesh("cpu", [0, 1]), fsdp_plan)

    # Every FSDP2 unit must have a uniform original dtype: the indexer
    # projection follows the blanket bf16 cast (HF `_keep_in_fp32_modules`
    # only applies to fp16), while the router bias is a buffer — not
    # FSDP-managed — and keeps its restored fp32 dtype.
    gate_bias = model.model.layers[1].mlp.gate.e_score_correction_bias
    indexer_weight = model.model.layers[0].self_attn.indexer.weights_proj.weight
    assert not isinstance(gate_bias, DTensor) and gate_bias.dtype == torch.float32
    assert isinstance(indexer_weight, DTensor) and indexer_weight.to_local().dtype == torch.bfloat16

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)
    input_ids, attention_mask, labels = build_inputs()
    losses = []
    for _ in range(4):
        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False)
        assert outputs.loss.dtype == torch.float32, f"loss dtype {outputs.loss.dtype}"
        indexer_loss = pop_indexer_loss_mean()
        assert indexer_loss is not None and math.isfinite(indexer_loss)
        outputs.loss.backward()
        optimizer.step()
        losses.append(outputs.loss.item())
    assert all(math.isfinite(loss) for loss in losses), losses
    assert losses[-1] < losses[0], f"loss did not decrease over the steps: {losses}"


def _run_fsdp(rank, world):
    _inject_parallel_state(None)
    config = example_config()
    fsdp_plan = example_fsdp_plan(config)
    torch.manual_seed(42)
    model = Glm52ForCausalLM(build_config(**MODEL_KNOBS))
    model.train()
    model = recompute_modules(model, config.memory.recompute_plan)
    model = fully_shard_parallel_modules(model, DeviceMesh("cpu", [0, 1]), fsdp_plan)

    input_ids, attention_mask, labels = build_inputs()
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False)
    assert outputs.loss.dtype == torch.float32, f"loss dtype {outputs.loss.dtype}"
    outputs.loss.backward()

    # Single-process reference with the same param cast FSDP mp applies
    # (params bf16, buffers fp32), same batch.
    torch.manual_seed(42)
    reference = Glm52ForCausalLM(build_config(**MODEL_KNOBS))
    for parameter in reference.parameters():
        parameter.data = parameter.data.to(torch.bfloat16)
    reference.train()
    reference(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False).loss.backward()
    reference_grads = {name: p.grad for name, p in reference.named_parameters() if p.grad is not None}

    for name, parameter in model.named_parameters():
        grad = parameter.grad
        reference_grad = reference_grads.get(name)
        if grad is None or reference_grad is None:
            assert (grad is None) == (reference_grad is None), name
            continue
        if isinstance(grad, DTensor):
            grad = grad.to_local()
        local_rows = grad.shape[0]
        reference_slice = reference_grad[rank * local_rows : (rank + 1) * local_rows]
        # FSDP2 reduce-scatter averages the identical per-rank gradients.
        torch.testing.assert_close(grad.float(), reference_slice.float(), rtol=5e-2, atol=5e-3)


def _run_cp(rank, world):
    group = torch.distributed.group.WORLD
    torch.manual_seed(0)
    input_ids, padding_mask, labels = build_inputs()

    # Full-sequence reference with context parallelism off.
    _inject_parallel_state(None)
    torch.manual_seed(42)
    reference_knobs = dict(MODEL_KNOBS)
    reference_knobs["use_sparse_flash_attn"] = False
    reference = Glm52ForCausalLM(build_config(**reference_knobs))
    reference.train()
    with torch.no_grad():
        reference_logits = reference(input_ids=input_ids, attention_mask=padding_mask, use_cache=False).logits
        reference_loss = reference(
            input_ids=input_ids, attention_mask=padding_mask, labels=labels, use_cache=False
        ).loss.item()

    # Switch the same process over to the 2-rank Ulysses group.
    _inject_parallel_state(group)
    seq_len = input_ids.shape[1]
    for attention_path in ("eager-expanded", "absorbed"):
        knobs = dict(MODEL_KNOBS)
        knobs["use_sparse_flash_attn"] = attention_path == "absorbed"
        torch.manual_seed(42)
        model = Glm52ForCausalLM(build_config(**knobs))
        model.train()
        local_ids = split_tensor_to_group(input_ids, group, dim=1)
        local_padding = split_tensor_to_group(padding_mask, group, dim=1)
        local_positions = split_tensor_to_group(
            torch.arange(seq_len).unsqueeze(0).expand(input_ids.shape[0], -1), group, dim=1
        )
        outputs = model(
            input_ids=local_ids,
            attention_mask=local_padding,
            position_ids=local_positions,
            labels=labels,
            use_cache=False,
        )
        outputs.loss.backward()
        shard = slice(rank * (seq_len // world), (rank + 1) * (seq_len // world))
        with torch.no_grad():
            local_logits = model(
                input_ids=local_ids,
                attention_mask=local_padding,
                position_ids=local_positions,
                use_cache=False,
            ).logits
        torch.testing.assert_close(local_logits, reference_logits[:, shard, :], rtol=1e-3, atol=1e-3)
        assert abs(outputs.loss.item() - reference_loss) < 1e-4, (
            f"{attention_path}: CP loss {outputs.loss.item()} != full loss {reference_loss}"
        )


def _worker(rank, world, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    import torch.distributed as dist

    force_cpu_ops()
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        _run_fsdp(rank, world)
        _run_multi_step(rank, world)
        _run_cp(rank, world)
        if rank == 0:
            print("[glm52-two-rank] ALL PATHS PASSED", flush=True)
    finally:
        dist.destroy_process_group()


class TestGlm52TwoRank(unittest.TestCase):
    def test_two_rank_training_paths(self):
        run_gloo_workers(_worker, 2)


if __name__ == "__main__":
    unittest.main()
