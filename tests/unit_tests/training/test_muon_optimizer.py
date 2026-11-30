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

"""Build the optimizer from config, train a few steps and resume from a checkpoint."""

import sys
from types import ModuleType

import pytest
import torch
import torch.distributed as dist
from torch import nn

from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig, OptimizerConfig
from fsdp_turbo.optimizer.multi_optimizer import MultiOptimizer
from fsdp_turbo.training import checkpoint
from fsdp_turbo.training.trainer import BaseTrainer

NAMED_OPTIMIZERS = {"muon": {"type": "Muon", "ns_steps": 2, "enable_hsdp": False}, "adamw": {"type": "AdamW"}}


@pytest.fixture(scope="module", autouse=True)
def process_group(tmp_path_factory):
    if dist.is_initialized():
        yield
        return
    store = dist.FileStore(str(tmp_path_factory.mktemp("store") / "store"), 1)
    dist.init_process_group("gloo", store=store, rank=0, world_size=1)
    yield
    dist.destroy_process_group()


@pytest.fixture(autouse=True)
def quantization_hook(monkeypatch):
    # Keep the optional quantization stack out of the optimizer build.
    module = ModuleType("fsdp_turbo.quantization.cache")
    module.hook_optimizer_step = lambda model, optimizer: None
    monkeypatch.setitem(sys.modules, "fsdp_turbo.quantization.cache", module)


def _build(optimizer_config):
    trainer = BaseTrainer(FSDPTurboConfig(optimizer=optimizer_config))
    torch.manual_seed(0)
    trainer.model = nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4))
    trainer.optimizer = trainer.build_optimizer()
    return trainer


def _train(trainer, steps=2):
    for _ in range(steps):
        loss = trainer.model(torch.randn(3, 4)).square().mean()
        loss.backward()
        trainer.optimizer.step()
        trainer.optimizer.zero_grad()


@pytest.mark.parametrize(
    "optimizer_config, expected",
    [
        (OptimizerConfig(lr=0.01, optimizers=NAMED_OPTIMIZERS), MultiOptimizer),
        (OptimizerConfig(lr=0.01), torch.optim.AdamW),
    ],
    ids=["named_muon_adamw", "legacy_adamw"],
)
def test_build_optimizer_and_train(optimizer_config, expected):
    """
    Author: liutongtong27
    Date: 2026-11-26
    Description: Muon + AdamW named optimizers and legacy optimizer_type build from config and train two steps
    Remarks: CPU single-process gloo group, toy model, no checkpoint or dataset
    """
    trainer = _build(optimizer_config)
    # Exact class: fsdp_turbo's AdamW subclasses torch.optim.AdamW.
    assert trainer.optimizer.__class__ is expected
    before = [param.detach().clone() for param in trainer.model.parameters()]
    _train(trainer)
    for old, new in zip(before, trainer.model.parameters()):
        assert torch.isfinite(new).all()
        assert not torch.equal(old, new)


@pytest.mark.parametrize("backend", ["dcp", "torch"])
def test_checkpoint_resumes_named_optimizers(tmp_path, monkeypatch, backend):
    """
    Author: liutongtong27
    Date: 2026-11-26
    Description: Muon + AdamW MultiOptimizer saves and resumes through DCP and torch checkpoints
    Remarks: CPU single-process gloo group, checkpoint written to a pytest tmp_path
    """
    monkeypatch.setattr(checkpoint, "_HAS_DCP", backend == "dcp")
    config = OptimizerConfig(lr=0.01, optimizers=NAMED_OPTIMIZERS)
    source = _build(config)
    _train(source)
    checkpointer = checkpoint.Checkpointer(str(tmp_path))
    checkpointer.save(source.model, source.optimizer, None, 2, None, None)
    directory = next(tmp_path.iterdir())

    target = _build(config)
    path = directory if backend == "dcp" else directory / "training_state.pt"
    checkpointer.load(str(path), target.model, target.optimizer, None)

    for expected, actual in zip(source.model.parameters(), target.model.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(target.optimizer.state_dict(), source.optimizer.state_dict(), rtol=0, atol=0)
    # Same inputs after resume give the same update as the uninterrupted run.
    torch.manual_seed(1)
    _train(source, steps=1)
    torch.manual_seed(1)
    _train(target, steps=1)
    for expected, actual in zip(source.model.parameters(), target.model.parameters()):
        torch.testing.assert_close(actual, expected)
