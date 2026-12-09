# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""DCP checkpoint tests for Host Engram tables when optimizer state is skipped.

The owner-local shards use dotted ``weight.ep_shard_XXXXX_of_YYYYY`` keys, which
the generic model conversion cannot walk, so model-only saves and loads must keep
routing the table through the Engram optimizer hooks.
"""

from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.multiprocessing import spawn

from fsdp_turbo.models.deepseek.deepseek_v41.engram.engram_optimizer import ActiveRowAdam, EngramOptimizer
from fsdp_turbo.models.deepseek.deepseek_v41.engram.host_offload_engram import (
    HostOffloadEngram,
    TorchHostOffloadEngram,
)
from fsdp_turbo.training.checkpoint import Checkpointer

_EMBEDDING_DIM = 128
_NUM_EMBEDDINGS = 64
_CHECKPOINT_FIELDS = ("global_step", "consumed_samples", "dataset_fingerprint")


class _FakeEpMesh:
    """Stand-in for the one-dimensional EP mesh consumed by ``_checkpoint_suffix``."""

    def __init__(self, rank: int, size: int) -> None:
        self._rank = rank
        self._size = size

    def get_local_rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size


class _OptimizerFactory:
    """Minimal factory with the interface ``EngramOptimizer`` expects."""

    def create(self, name: str, parameters, **kwargs):
        if name == "ActiveRowAdam":
            return ActiveRowAdam(parameters, lr=kwargs["lr"], betas=kwargs["betas"], eps=kwargs["eps"])
        return torch.optim.AdamW(parameters, lr=kwargs["lr"], betas=kwargs["betas"], eps=kwargs["eps"])


class _TinyModel(nn.Module):
    """Dense embedding plus one EP-sharded Host Engram table."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(32, _EMBEDDING_DIM)
        self.table = HostOffloadEngram(
            _NUM_EMBEDDINGS,
            _EMBEDDING_DIM,
            layer_id=0,
            pin_memory=False,
        )
        # Host weights stay on the meta device until FSDPTurbo shards them over EP.
        self.table.weight = nn.Parameter(
            torch.randn(
                self.table.num_embeddings,
                _EMBEDDING_DIM,
                dtype=torch.bfloat16,
                generator=torch.Generator().manual_seed(seed),
            )
        )
        self.table.mesh = _FakeEpMesh(0, 2)


@pytest.fixture(scope="module", autouse=True)
def _single_rank_process_group(tmp_path_factory):
    """DCP requires a process group even for a single-rank save/load."""
    if dist.is_initialized():
        yield
        return
    store = dist.FileStore(str(tmp_path_factory.mktemp("dcp_store") / "store"), 1)
    dist.init_process_group(backend="gloo", store=store, rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


def _build(seed: int = 0):
    model = _TinyModel(seed)
    optimizer = EngramOptimizer(
        model,
        [model.table],
        "adamw",
        optimizer_factory=_OptimizerFactory(),
        lr=1e-3,
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    return model, optimizer


def _checkpoint_dir(root) -> str:
    candidates = [path for path in root.iterdir() if path.is_dir()]
    assert len(candidates) == 1, candidates
    return str(candidates[0])


def test_save_without_optimizer_keeps_engram_shards(tmp_path):
    """Model-only saves still route the Host table through its dedicated payload."""
    model, optimizer = _build()
    Checkpointer(str(tmp_path), save_optim=False, load_optim=False).save(model, optimizer, None, global_step=1)

    keys = set(dcp.FileSystemReader(_checkpoint_dir(tmp_path)).read_metadata().state_dict_metadata)
    assert any(key.startswith("app.engram_tables.layer_0.ep_shard_") for key in keys)
    assert any(key.startswith("app.engram_metadata.layer_0.ep_shard_") for key in keys)
    assert not any(".ep_shard_" in key and key.startswith("app.model") for key in keys)
    assert not any(key.startswith("app.optim") for key in keys)
    assert not any(key.startswith("app.engram_optimizer") for key in keys)


@pytest.mark.parametrize("save_optim", [False, True])
def test_round_trip_without_optimizer_restores_weights_only(tmp_path, save_optim):
    """``load_optim=False`` restores dense and Host weights but keeps Adam cold."""
    model, optimizer = _build(seed=0)
    with torch.no_grad():
        model.embed.weight.fill_(0.25)
        model.table.weight.fill_(0.5)
    checkpointer = Checkpointer(str(tmp_path), save_optim=save_optim, load_optim=False)
    checkpointer.save(model, optimizer, None, global_step=7)

    restored, restored_optimizer = _build(seed=1)
    buffer = Mock()
    restored.table._elastic_buffers = {8: buffer}
    metadata = checkpointer.load(_checkpoint_dir(tmp_path), restored, restored_optimizer, None, strict=True)

    for field in _CHECKPOINT_FIELDS:
        assert field in metadata
    assert metadata["global_step"] == 7
    assert torch.equal(restored.embed.weight, model.embed.weight)
    assert torch.equal(restored.table.weight, model.table.weight)
    buffer.engram_write.assert_called_once()
    (registered,) = buffer.engram_write.call_args.args
    assert registered.data_ptr() == restored.table.weight.data_ptr()
    assert torch.equal(registered, model.table.weight)
    assert not restored_optimizer.sparse_optimizer.state
    assert not restored_optimizer.dense_optimizer.state


def test_round_trip_with_optimizer_restores_engram_moments(tmp_path):
    """The optimizer-enabled schema is unchanged by the model-only fix."""
    model, optimizer = _build(seed=0)
    sparse_state = optimizer.sparse_optimizer.initialize_state(model.table.weight)
    sparse_state["exp_avg"].fill_(0.25)
    sparse_state["exp_avg_sq"].fill_(0.5)

    checkpointer = Checkpointer(str(tmp_path), save_optim=True, load_optim=True)
    checkpointer.save(model, optimizer, None, global_step=2)

    restored, restored_optimizer = _build(seed=1)
    checkpointer.load(_checkpoint_dir(tmp_path), restored, restored_optimizer, None, strict=True)

    loaded_state = restored_optimizer.sparse_optimizer.state[restored.table.weight]
    assert torch.equal(loaded_state["exp_avg"], torch.full_like(loaded_state["exp_avg"], 0.25))
    assert torch.equal(loaded_state["exp_avg_sq"], torch.full_like(loaded_state["exp_avg_sq"], 0.5))


class _LegacyCheckpointOptimizer:
    def __init__(self):
        self.marker = 0

    def dcp_state_dict(self, model):
        return {"model": model.state_dict(), "optim": {"marker": self.marker}}

    def load_dcp_state_dict(self, state_dict, model, *, strict):
        model.load_state_dict(state_dict["model"], strict=strict)
        self.marker = state_dict["optim"]["marker"]


@pytest.mark.parametrize("include_optim", [True, False])
def test_legacy_checkpoint_hooks(tmp_path, include_optim):
    model = nn.Linear(3, 2)
    source = _LegacyCheckpointOptimizer()
    source.marker = 57
    ckpt = Checkpointer(str(tmp_path), save_optim=include_optim, load_optim=include_optim)
    ckpt.save(model, source, None, global_step=1)
    target = nn.Linear(3, 2)
    restored = _LegacyCheckpointOptimizer()
    ckpt.load(_checkpoint_dir(tmp_path), target, restored, None, strict=True)
    assert restored.marker == (57 if include_optim else 0)
    for actual, expected in zip(target.parameters(), model.parameters(), strict=True):
        assert torch.equal(actual, expected)


def _check_two_owner_restore(rank, rendezvous, root):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,))
        model = nn.Module()
        model.dense = nn.Linear(2, 2)
        model.table = TorchHostOffloadEngram(2048, 4, layer_id=0, pin_memory=False)
        model.table.shard_(mesh)
        optimizer = EngramOptimizer(
            model,
            [model.table],
            "adamw",
            optimizer_factory=_OptimizerFactory(),
            lr=1e-3,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
        with torch.no_grad():
            model.dense.weight.fill_(3)
            model.dense.bias.zero_()
            model.table.weight.fill_(rank + 1)
            model.table.weight[0].fill_(rank + 4)
        expected = model.table.weight.detach().clone()
        ckpt = Checkpointer(str(root), save_optim=True, load_optim=False)
        # Give both writers the same directory, independent of wall-clock timestamps.
        ckpt._save_dcp(str(root), model, optimizer, None, 1, None, None)
        with torch.no_grad():
            model.dense.weight.zero_()
            model.table.weight.zero_()
        fresh = EngramOptimizer(
            model,
            [model.table],
            "adamw",
            optimizer_factory=_OptimizerFactory(),
            lr=1e-3,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
        ckpt.load(str(root), model, fresh, None, strict=True)
        assert torch.equal(model.table.weight, expected)
        assert torch.all(model.dense.weight == 3)
        assert not fresh.sparse_optimizer.state and not fresh.dense_optimizer.state
    finally:
        dist.destroy_process_group()


def test_two_owner_checkpoint_restores_each_shard(tmp_path):
    spawn(_check_two_owner_restore, args=((tmp_path / "store").as_uri(), tmp_path / "ckpt"), nprocs=2)
