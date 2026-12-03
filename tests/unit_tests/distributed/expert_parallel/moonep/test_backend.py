# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Unit tests for MoonEP's backend selection, alignment and locality guards.

These run on any machine: they exercise the pure-Python guards that must fail
fast *before* MoonEP allocates symmetric memory, which is where a
misconfiguration is cheap to diagnose. The device paths themselves are covered
by ``tests/system_tests/model/moonep/test_moonep.py``.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from fsdp_turbo.distributed.expert_parallel.moonep.backend import (
    get_moonep_backend,
    validate_chunk_granularity,
)

GRANULARITY = 2 * 1024 * 1024


_UDMA_OPTIONS = (
    "dispatch_use_udma",
    "combine_use_udma",
    "prefetch_use_udma",
    "grad_reduce_use_udma",
)


@pytest.mark.parametrize("enabled_option", [None, *_UDMA_OPTIONS])
def test_npu_buffer_receives_per_op_udma_config(enabled_option, tmp_path, monkeypatch):
    from fsdp_turbo.distributed.expert_parallel.moonep.backend_npu import NpuMoonEPBackend
    from fsdp_turbo.distributed.expert_parallel.moonep.settings import MoonEPSettings
    from fsdp_turbo.fsdp_turbo_config import load_config_from_yaml

    monkeypatch.setenv("WORLD_SIZE", "2")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "distributed:\n"
        "  expert_parallel_size: 2\n"
        "  ep_plan:\n"
        "    dispatcher: moonep\n" + (f"    moonep_config:\n      {enabled_option}: true\n" if enabled_option else ""),
        encoding="utf-8",
    )
    config = load_config_from_yaml(config_path)
    settings = MoonEPSettings.from_config(config.distributed.ep_plan.moonep_config)
    runtime = SimpleNamespace(config=settings, num_experts=8, size=2, prefetch_slots=4, group=object())
    buffer = Mock()
    backend = NpuMoonEPBackend.__new__(NpuMoonEPBackend)
    backend.imports = SimpleNamespace(Buffer=buffer)

    assert backend.create_buffer(runtime, tokens_per_rank=16, hidden=128, top_k=2) is buffer.return_value
    buffer.assert_called_once()
    assert {option for option in buffer.call_args.kwargs if option.endswith("_use_udma")} == set(_UDMA_OPTIONS)
    for option in _UDMA_OPTIONS:
        assert buffer.call_args.kwargs[option] is (option == enabled_option)


def test_aligned_block_is_accepted():
    # 4 experts/rank x 512 x 512 x 4 bytes = 4 MiB, two granules.
    validate_chunk_granularity("down", 4, 512, 512, torch.float32.itemsize, GRANULARITY)


def test_unaligned_block_is_rejected_with_actionable_message():
    with pytest.raises(RuntimeError) as error:
        # 2 experts/rank x 256 x 256 x 2 bytes = 256 KiB, below one granule.
        validate_chunk_granularity("gate_up", 2, 256, 256, torch.bfloat16.itemsize, GRANULARITY)
    message = str(error.value)
    assert "262144 bytes" in message
    assert str(GRANULARITY) in message
    assert "granularity aligned" in message


@pytest.mark.parametrize(
    "experts_per_rank,out_features,in_features",
    [
        (4, 1024, 512),
        (4, 512, 512),  # run_test_moonep.sh default, and 8-card arms A and B
        (8, 512, 512),  # 8-card arm C: E=16 over EP=2
    ],
)
def test_reference_test_shapes_are_aligned(experts_per_rank, out_features, in_features):
    """Every E/R the on-device scripts launch with must satisfy the contract.

    A shape that reaches the device unaligned does not produce a wrong number,
    it stops at the chunk-alignment guard, so a script and this list drifting
    apart costs a whole hardware run. Arm A used to pass E/R=2, which is absent
    here precisely because it was never aligned at 512x512.
    """
    for item_size in (torch.bfloat16.itemsize, torch.float32.itemsize):
        validate_chunk_granularity("test shape", experts_per_rank, out_features, in_features, item_size, GRANULARITY)


def test_unknown_device_type_is_rejected():
    with pytest.raises(RuntimeError, match="No MoonEP backend for device type"):
        get_moonep_backend("xpu")


def ep_group_host_count(ranks, local_world_size, monkeypatch):
    """Drive the locality probe's environment path with a stubbed process group."""
    module = pytest.importorskip("fsdp_turbo.distributed.expert_parallel.moonep.backend_npu")
    monkeypatch.setattr(module.dist, "get_process_group_ranks", lambda group: ranks, raising=False)
    if local_world_size is None:
        monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    else:
        monkeypatch.setenv("LOCAL_WORLD_SIZE", str(local_world_size))
    return module._ep_group_host_count(SimpleNamespace(group=object()))


@pytest.mark.parametrize(
    "ranks,local_world_size,expected",
    [
        # One node, EP spans it entirely.
        ([0, 1, 2, 3], 4, 1),
        # Two nodes of four; EP is confined to the second one.
        ([4, 5, 6, 7], 4, 1),
        # EP straddles the node boundary, which needs the ip/port bootstrap.
        ([2, 3, 4, 5], 4, 2),
        # Eight ranks over two nodes.
        ([0, 1, 2, 3, 4, 5, 6, 7], 4, 2),
        # One rank per node.
        ([0, 1], 1, 2),
    ],
)
def test_host_count_comes_from_the_launcher_environment(ranks, local_world_size, expected, monkeypatch):
    """Node membership must be derived without a collective.

    The first collective on a subgroup is what creates that subgroup's HCCL
    communicator, and each communicator binds an NPU socket. Deriving locality
    from the environment keeps a communicator-setup failure out of what is only
    a sanity check.
    """
    assert ep_group_host_count(ranks, local_world_size, monkeypatch) == expected


@pytest.mark.parametrize("value", ["", "0", "not-a-number"])
def test_unusable_local_world_size_falls_back_to_the_collective(value, monkeypatch):
    """A malformed environment must not be silently believed."""
    module = pytest.importorskip("fsdp_turbo.distributed.expert_parallel.moonep.backend_npu")
    monkeypatch.setattr(module.dist, "get_process_group_ranks", lambda group: [0, 1], raising=False)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", value)
    reached = {}

    def fake_all_gather(output, input_tensor, group=None):
        reached["called"] = True
        output.fill_(7)

    monkeypatch.setattr(module.dist, "all_gather_into_tensor", fake_all_gather, raising=False)
    # Keep the tensor allocation on CPU: patching ``torch.device`` itself with
    # a lambda breaks the torch_npu transfer_to_npu decorator on torch.tensor,
    # which runs isinstance(arg, torch.device) and needs a real type.
    monkeypatch.setattr(module, "get_accelerator_name", lambda: "cpu", raising=False)
    runtime_stub = SimpleNamespace(group=object(), device_module=SimpleNamespace(current_device=lambda: 0))

    assert module._ep_group_host_count(runtime_stub) == 1
    assert reached.get("called"), "the collective fallback was not used"


def test_missing_ascend_library_reports_how_to_build_it():
    """Without ``npu_patch`` the NPU backend must say what to install."""
    pytest.importorskip("fsdp_turbo.distributed.expert_parallel.moonep.backend_npu")
    try:
        import npu_patch  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="npu_patch"):
            get_moonep_backend("npu")
    else:
        pytest.skip("npu_patch is installed; the import guard cannot be exercised")
