# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Feature-switch accuracy matrix for GLM-5.2 on a two-rank CPU/gloo rig.

Every case runs the full production pipeline (``FSDPTurbo`` with real mesh
construction, EP dispatcher, FSDP2 wrapping, recompute, prefetch) and must
reproduce the single-process full-sequence reference — toggling CP / EP /
chunkloss / recompute / the attention path / the EP dispatcher may not
change the loss, the logits (sliced per CP rank) or the gradients.

CPU test-harness patches (no effect on accelerator hardware):
- ``parallel_state.get_accelerator_name`` -> "cpu" so ParallelState can
  build gloo meshes
- ``torch.accelerator.current_device_index`` -> cpu device (used by the EP
  module to place ``expert_ids_per_ep_rank``)

Ordering constraints inside a worker:
- the reference runs BEFORE ``init_process_group`` so it cannot construct
  the ParallelState singleton (which would then ignore the per-case sizes)
- the singleton is cleared before every case (one process runs many
  configs here; production has exactly one)
- all cp=1 cases precede the cp=2 cases because the CP loss patch is
  installed globally once
"""

import os
import tempfile
import unittest

import torch

from tests.unit_tests.fake_parallel_state import clear_parallel_state
from tests.unit_tests.models.glm52_test_utils import (
    build_config,
    build_inputs,
    force_cpu_ops,
    run_gloo_workers,
)

# name, fsdp, cp, ep, chunk_loss, recompute, use_fused_ops, sparse_flash_attn.
# cp=1 cases must run before cp=2 cases (global ForCausalLMLoss patch).
CASES = [
    ("fsdp-baseline", 2, 1, 1, True, True, True, True),
    ("ep-fused-chunk-recompute", 2, 1, 2, True, True, True, True),
    ("ep-eager-dispatcher", 2, 1, 2, False, True, False, True),
    ("ep-no-recompute", 2, 1, 2, True, False, True, True),
    ("ep-eager-attention", 2, 1, 2, True, True, True, False),
    ("cp-ep-all-features", 1, 2, 2, True, True, True, True),
    ("cp-ep-chunkloss-off", 1, 2, 2, False, True, True, True),
]


def _case_yaml(fsdp, cp, ep, recompute, use_fused_ops):
    return f"""
model:
  model_name_or_path: "unused"
  torch_dtype: "fp32"

data:
  batch_size: 2
  max_seq_length: 16

distributed:
  fully_shard_parallel_size: {fsdp}
  tensor_parallel_size: 1
  ulysses_parallel_size: {cp}
  expert_parallel_size: {ep}
  expert_fully_shard_parallel_size: 1
  expert_data_parallel_size: 1

  fsdp_plan:
    ignored_modules: []
    apply_modules:
      model.layers.{{*}}:
        {{}}
      model.embed_tokens:
        {{}}
      lm_head:
        {{}}
    param_dtype: null
    reduce_dtype: null
    output_dtype: null
    cast_forward_inputs: false
    num_to_forward_prefetch: 2
    num_to_backward_prefetch: 2
    hook_modules:
      - model.layers.{{*}}
    fsdp_implementation: "native"

  tp_plan:
    colwise_parallel: []
    rowwise_parallel: []
    sequence_parallel: []

  cp_plan:
    ulysses_function_patches: []
    kv_allgather_function_patches: []
    loss_function_patches:
      - target_functions:
          - transformers.loss.loss_utils.ForCausalLMLoss
        type: causal_lm_loss

  ep_plan:
    apply_modules:
      - model.layers.{{*}}.mlp.experts
    dispatcher: "all2all"
    use_fused_ops: {str(use_fused_ops).lower()}
    apply_efsdp_modules:
      - model.layers.{{*}}.mlp.experts

memory:
  recompute: {str(recompute).lower()}
  recompute_plan:
    - model.layers.{{*}}
  chunk_batch: false
  swap_activation: false
"""


def _build_reference(Glm52ForCausalLM):
    """Ground truth: plain full-sequence run with every feature off (no dist)."""
    input_ids, attention_mask, labels = build_inputs()
    torch.manual_seed(42)
    reference = Glm52ForCausalLM(build_config(use_sparse_flash_attn=False, use_grouped_expert_matmul=False))
    reference.train()
    with torch.no_grad():
        reference_logits = reference(input_ids=input_ids, attention_mask=attention_mask).logits
        reference_loss = reference(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss.item()
    reference(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss.backward()
    reference_grads = {name: p.grad for name, p in reference.named_parameters() if p.grad is not None}
    return input_ids, attention_mask, labels, reference_logits, reference_loss, reference_grads


def _worker(rank, world, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ["LOCAL_RANK"] = str(rank)

    from fsdp_turbo.models.glm.glm52 import Glm52ForCausalLM

    force_cpu_ops()
    # Reference first, before any process group exists (see module docstring).
    reference = _build_reference(Glm52ForCausalLM)

    import torch.distributed as dist

    import fsdp_turbo.distributed.parallel_state as parallel_state_module

    # CPU test-harness patches (see module docstring).
    parallel_state_module.get_accelerator_name = lambda: "cpu"
    torch.accelerator.current_device_index = lambda: torch.device("cpu")

    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        _run_matrix(rank, reference)
        if rank == 0:
            print("[glm52-feature-matrix] ALL CASES PASSED", flush=True)
    finally:
        dist.destroy_process_group()


def _run_matrix(rank, reference):
    from fsdp_turbo.fsdp_turbo import FSDPTurbo
    from fsdp_turbo.fsdp_turbo_config import load_config_from_yaml

    from fsdp_turbo.models.glm.glm52 import Glm52ForCausalLM

    input_ids, attention_mask, labels, reference_logits, reference_loss, reference_grads = reference
    seq_len = input_ids.shape[1]

    for name, fsdp, cp, ep, chunk_loss, recompute, use_fused_ops, sparse in CASES:
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as handle:
            handle.write(_case_yaml(fsdp, cp, ep, recompute, use_fused_ops))
            yaml_path = handle.name
        try:
            config = load_config_from_yaml(yaml_path)
        finally:
            os.unlink(yaml_path)

        # One process, many configs here: drop the singleton so this case's
        # sizes take effect (production always has exactly one).
        clear_parallel_state()

        torch.manual_seed(42)
        knobs = dict(
            use_grouped_expert_matmul=True,
            enable_chunk_loss=chunk_loss,
            chunk_loss_size=5,
        )
        if sparse:
            knobs.update(use_sparse_flash_attn=True, indexer_loss_coeff=0.1)
        model = Glm52ForCausalLM(build_config(**knobs))
        model.train()
        wrapped = FSDPTurbo(config, model)

        parallel_state = wrapped.parallel_state
        assert parallel_state.fully_shard_parallel_size == fsdp, name
        assert parallel_state.ulysses_parallel_size == cp, name
        assert parallel_state.expert_parallel_size == ep, name

        fsdp_state = wrapped.model.model.layers[0]._get_fsdp_state()
        assert len(fsdp_state._states_to_forward_prefetch) == config.distributed.fsdp_plan.num_to_forward_prefetch, name
        assert len(fsdp_state._states_to_backward_prefetch) > 0, name

        batch = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
        if cp > 1:
            from fsdp_turbo.distributed.context_parallel.batch import split_sequence_batch

            batch = split_sequence_batch(batch, parallel_state.get_cp_group(), build_position_ids=True)
        batch["use_cache"] = False
        outputs = wrapped(**batch)
        outputs.loss.backward()

        assert torch.isfinite(outputs.loss), f"{name}: loss not finite"
        # EP forces the expert path to bf16 (efsdp hardcodes
        # MixedPrecisionPolicy(param_dtype=bfloat16)), so EP cases are
        # compared at bf16 tolerance; production bf16 configs see no
        # difference from that cast.
        loss_tolerance = 1e-3 if ep > 1 else 1e-5
        assert abs(outputs.loss.item() - reference_loss) < loss_tolerance, (
            f"{name}: loss {outputs.loss.item()} != reference {reference_loss}"
        )
        _check_gradients(name, rank, wrapped, reference_grads, ep)

        # Logits parity AFTER the gradient check: a forward pass can
        # re-materialize FSDP2 gradient tensors.
        if cp > 1:
            shard = slice(rank * (seq_len // cp), (rank + 1) * (seq_len // cp))
            local = wrapped.model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                position_ids=batch["position_ids"],
                use_cache=False,
            ).logits
            target = reference_logits[:, shard, :]
        else:
            local = wrapped.model(input_ids=input_ids, attention_mask=attention_mask).logits
            target = reference_logits
        logits_tolerance = 3e-3 if ep > 1 else 1e-4
        torch.testing.assert_close(local, target, rtol=logits_tolerance, atol=logits_tolerance)
        print(f"[rank{rank}] {name}: loss={outputs.loss.item():.6f} OK", flush=True)


def _plain_grad(grad):
    from torch.distributed.tensor import DTensor

    return grad.to_local() if isinstance(grad, DTensor) else grad


def _check_gradients(name, rank, wrapped, reference_grads, ep):
    """Compare gradients right after backward.

    FSDP2 leaves the gradient either as a full tensor (HSDP replicate dim,
    or after re-materialization) or as a rank-local shard; handle both.
    Expert gradients under EP cover only this rank's experts.
    """
    inner = wrapped.model
    compared = 0
    expected = 0
    for param_name, parameter in inner.named_parameters():
        reference_grad = reference_grads.get(param_name)
        if parameter.grad is None or reference_grad is None:
            continue
        expected += 1
        grad = _plain_grad(parameter.grad)
        candidates = [reference_grad]
        if ".experts." in param_name and ep > 1 and grad.shape[0] < reference_grad.shape[0]:
            local_experts = grad.shape[0]
            candidates = [reference_grad[rank * local_experts : (rank + 1) * local_experts]]
        elif grad.shape[0] < reference_grad.shape[0]:
            local_rows = grad.shape[0]
            candidates = [reference_grad[rank * local_rows : (rank + 1) * local_rows]]
        for candidate in candidates:
            if grad.shape != candidate.shape:
                continue
            tolerance = dict(rtol=5e-2, atol=5e-3) if ep > 1 else dict(rtol=2e-2, atol=2e-3)
            torch.testing.assert_close(grad.float(), candidate.float(), **tolerance)
            compared += 1
            break
    assert compared >= 10, f"{name}: only {compared} gradients were comparable"
    if ep == 1:
        assert compared == expected, f"{name}: compared {compared} of {expected} gradients"


class TestGlm52FeatureMatrix(unittest.TestCase):
    def test_feature_switch_accuracy_matrix(self):
        run_gloo_workers(_worker, 2)


if __name__ == "__main__":
    unittest.main()
