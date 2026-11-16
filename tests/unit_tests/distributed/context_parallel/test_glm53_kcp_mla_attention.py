# Copyright (c) 2026, Huawei Technologies Co., Ltd.
"""Four-rank CPU/gloo verification of the GLM-5.3 KCP MLA path.

In KCP mode the MLA/DSA layers keep a contiguous shard and all-gather only the
compressed KV latent, so rank ``r`` attends to its causal prefix ``(r+1)*l``
with the absorbed weights. The attention output and the shared KV-projection
gradient are compared against a single-process full-sequence reference. The
KDA/KCP state-parallel half needs the Ascend Triton kernels and is covered by
the NPU system test instead.
"""

import os
import socket
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as torch_mp

SEQ_LEN = 16
CP_SIZE = 4
HIDDEN = 32
MODEL_SEED = 1234
INPUT_SEED = 7


class _FakeParallelState:
    """Minimal parallel state: KCP on, Ulysses off."""

    def __init__(self, group=None):
        self.group = group

    def get_ulysses_group(self):
        return None

    def get_ulysses_group_size(self):
        return 1

    def get_ulysses_rank(self):
        return 0

    def get_kcp_group(self):
        return self.group

    def get_kcp_group_size(self):
        return 1 if self.group is None else dist.get_world_size(self.group)

    def get_kcp_rank(self):
        return 0 if self.group is None else dist.get_rank(self.group)


def _build_module():
    from fsdp_turbo.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
    from fsdp_turbo.models.glm5_next.modeling_glm5_next import Glm5NextTextAttention

    config = Glm5NextTextConfig(
        hidden_size=HIDDEN,
        num_attention_heads=2,
        num_key_value_heads=2,
        q_lora_rank=8,
        # The absorbed layout the operator accepts (kv_lora_rank = qk head dim
        # of the query it receives).
        kv_lora_rank=512,
        qk_nope_head_dim=4,
        v_head_dim=4,
        qk_rope_head_dim=0,
        num_hidden_layers=4,
        index_head_dim=4,
        index_n_heads=2,
        index_topk=SEQ_LEN,
        index_kpool=4,
    )
    config.dsa_implementation = "sfa"
    config.indexer_implementation = "eager"
    config._attn_implementation = "eager"
    config.use_npu_fused_attention = False
    torch.manual_seed(MODEL_SEED)
    # Layer 3 is a DSA layer under the default 3:1 KDA schedule.
    return Glm5NextTextAttention(config, layer_idx=3)


def _use_cpu_ops():
    """Force the registry's CPU implementations on accelerator machines."""
    torch.accelerator.current_accelerator = lambda: torch.device("cpu")


def _full_sequence_reference():
    from fsdp_turbo.distributed import parallel_state

    original_get_parallel_state = parallel_state.get_parallel_state
    original_accelerator = torch.accelerator.current_accelerator
    parallel_state.get_parallel_state = _FakeParallelState
    _use_cpu_ops()
    try:
        module = _build_module()
        torch.manual_seed(INPUT_SEED)
        hidden_states = torch.randn(1, SEQ_LEN, HIDDEN)
        attention_mask = torch.ones(1, SEQ_LEN, dtype=torch.bool)

        output, _, _ = module(hidden_states, attention_mask=attention_mask)
        output.sum().backward()
        gradient = module.kv_a_proj_with_mqa.weight.grad.detach().clone()
    finally:
        parallel_state.get_parallel_state = original_get_parallel_state
        torch.accelerator.current_accelerator = original_accelerator
    return hidden_states, output.detach(), gradient


def _worker(rank, world_size, port, hidden_states, reference_output, reference_gradient):
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )

    from fsdp_turbo.distributed import parallel_state

    original_get_parallel_state = parallel_state.get_parallel_state
    original_accelerator = torch.accelerator.current_accelerator
    parallel_state.get_parallel_state = lambda: _FakeParallelState(dist.group.WORLD)
    _use_cpu_ops()
    try:
        module = _build_module()
        local_len = SEQ_LEN // world_size
        start = rank * local_len
        local_hidden_states = hidden_states[:, start : start + local_len].clone()
        local_mask = torch.ones(1, local_len, dtype=torch.bool)

        output, _, _ = module(local_hidden_states, attention_mask=local_mask)
        output.sum().backward()

        # The autograd all-gather backward hands every rank the summed
        # contribution to its own KV shard, so summing the per-rank gradients
        # reconstructs the full-sequence gradient of the shared projection.
        gradient = module.kv_a_proj_with_mqa.weight.grad.detach().clone()
        dist.all_reduce(gradient, op=dist.ReduceOp.SUM, group=dist.group.WORLD)

        torch.testing.assert_close(
            output.detach(), reference_output[:, start : start + local_len], rtol=1e-5, atol=1e-6
        )
        torch.testing.assert_close(gradient, reference_gradient, rtol=1e-5, atol=1e-6)
    finally:
        parallel_state.get_parallel_state = original_get_parallel_state
        torch.accelerator.current_accelerator = original_accelerator
        dist.destroy_process_group()


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Glm53KcpMlaAttentionTest(unittest.TestCase):
    def test_four_rank_matches_full_sequence(self):
        hidden_states, reference_output, reference_gradient = _full_sequence_reference()
        torch_mp.spawn(
            _worker,
            args=(CP_SIZE, _free_port(), hidden_states, reference_output, reference_gradient),
            nprocs=CP_SIZE,
            join=True,
        )


if __name__ == "__main__":
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    unittest.main()
