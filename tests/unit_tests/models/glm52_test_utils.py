# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Shared fixtures for the GLM-5.2 unit tests."""

import socket
from dataclasses import replace
from pathlib import Path

import torch
import torch.multiprocessing as torch_mp
from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig

from fsdp_turbo.fsdp_turbo_config import load_config_from_yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKER_TIMEOUT_SECONDS = 240


def build_config(**overrides):
    config = GlmMoeDsaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        kv_lora_rank=32,
        q_lora_rank=32,
        qk_rope_head_dim=8,
        qk_nope_head_dim=16,
        v_head_dim=16,
        index_topk=6,
        index_head_dim=16,
        index_n_heads=2,
        first_k_dense_replace=1,
        max_position_embeddings=64,
        rms_norm_eps=1e-5,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        index_topk_pattern="FSFS",
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    # The fused interface is required; on CPU it dispatches to the torch
    # implementation of the same operator.
    config.use_fused_lightning_indexer = True
    # The example sets this before building; without it create_causal_mask
    # early-exits and returns None.
    config._attn_implementation = "eager"
    return config


def build_inputs():
    torch.manual_seed(0)
    input_ids = torch.randint(0, 128, (2, 16))
    attention_mask = torch.ones(2, 16, dtype=torch.long)
    attention_mask[1, 12:] = 0
    labels = input_ids.clone()
    labels[1, 12:] = -100
    return input_ids, attention_mask, labels


def force_cpu_ops():
    """Force the operator registry to pick the torch implementations.

    Needed on hosts where torch_npu is importable: the tests use CPU tensors.
    """
    torch.accelerator.current_accelerator = lambda *_args, **_kwargs: None


def example_config():
    """The shipped GLM-5.2 example config."""
    return load_config_from_yaml(str(REPO_ROOT / "examples" / "glm5_2" / "config.yaml"))


def example_fsdp_plan(config=None):
    """The example's FSDP plan with the experts kept inside the dense units."""
    config = config or example_config()
    return replace(config.distributed.fsdp_plan, ignored_modules=[])


def _find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def run_gloo_workers(worker, world, *args):
    """Run ``world`` gloo workers and fail if any of them hangs or crashes."""
    port = _find_free_port()
    context = torch_mp.get_context("spawn")
    processes = []
    for rank in range(world):
        process = context.Process(target=worker, args=(rank, world, *args, port))
        process.start()
        processes.append(process)
    for process in processes:
        process.join(timeout=WORKER_TIMEOUT_SECONDS)
    hung = [rank for rank, process in enumerate(processes) if process.is_alive()]
    for process in processes:
        if process.is_alive():
            process.terminate()
    failures = [rank for rank, process in enumerate(processes) if process.exitcode not in (0, None)]
    assert not hung and not failures, f"workers hung={hung} failed={failures}"
