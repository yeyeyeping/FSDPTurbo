# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

from contextlib import contextmanager
from types import SimpleNamespace

import torch
import torch.distributed._composable_state as composable_state
from torch import nn
from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState

import fsdp_turbo.distributed.expert_parallel.utils as ep_utils
from fsdp_turbo.distributed.fully_shard_parallel.fully_shard_parallel import (
    _register_backward_prefetch_on_moe_input,
    set_modules_to_prefetch,
)
from fsdp_turbo.distributed.fully_shard_parallel.prefetch import (
    PrefetchGroupSpec,
    configure_prefetch_and_a2a,
    register_backward_prefetch_on_moe_input,
)


class _DummyParamGroup:
    def __init__(self) -> None:
        self.pre_backward_calls: list[bool] = []
        self.unshard_states: list[object] = []
        self._training_state: object = None

    def pre_backward(self, default_prefetch: bool) -> None:
        self.pre_backward_calls.append(default_prefetch)

    @contextmanager
    def use_training_state(self, state: object):
        previous = self._training_state
        self._training_state = state
        try:
            yield
        finally:
            self._training_state = previous

    def unshard(self) -> None:
        self.unshard_states.append(self._training_state)


class _DummyFSDPUnit(nn.Module):
    def __init__(self, stream: object = None) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(2, 2))
        self.forward_prefetch_targets: list[nn.Module] = []
        self.backward_prefetch_targets: list[nn.Module] = []
        self._param_group = _DummyParamGroup()
        self._state = SimpleNamespace(
            _fsdp_param_group=self._param_group,
            _states_to_backward_prefetch=[],
            _comm_ctx=SimpleNamespace(all_gather_stream=stream),
        )

    def _get_fsdp_state(self) -> object:
        return self._state

    def set_modules_to_forward_prefetch(self, modules: list[nn.Module]) -> None:
        self.forward_prefetch_targets = list(modules)

    def set_modules_to_backward_prefetch(self, modules: list[nn.Module]) -> None:
        self.backward_prefetch_targets = list(modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight.sum()


def test_native_set_modules_to_prefetch_delegates_to_shared_scheduler(monkeypatch):
    '''
    Author: FSDPTurbo Team
    Date: 2026-12-10
    Description: Verify native fully_shard_parallel.set_modules_to_prefetch matches shared prefetch and MoE scheduling.
    Remarks: Pure CPU test covering forward expert ordering, experts-first MoE backward targets, and a2a wait hooks.
    '''
    waited_events: list[str] = []
    event_seq = [0]

    class _FakeStream:
        def wait_event(self, event: str) -> None:
            waited_events.append(event)

        def record_event(self) -> str:
            event_seq[0] += 1
            return f"ev_{event_seq[0]}"

    ag_stream = _FakeStream()
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: _FakeStream())
    monkeypatch.setattr(composable_state, "_get_module_state", lambda mod: getattr(mod, "_state", None))
    monkeypatch.setattr(ep_utils, "_get_module_state", lambda mod: getattr(mod, "_state", None))

    model = nn.Module()
    layers = nn.ModuleList()
    layer_expert_units: dict[nn.Module, list[nn.Module]] = {}
    layer_moe_blocks: dict[nn.Module, nn.Module] = {}
    for _ in range(3):
        layer = _DummyFSDPUnit(stream=ag_stream)
        experts = _DummyFSDPUnit(stream=ag_stream)
        moe_block = nn.Module()
        moe_block.experts = experts
        moe_block.forward = lambda t, _e=experts: _e(t)
        layer.mlp = moe_block
        layer.forward = lambda t, _m=moe_block: _m(t)
        layers.append(layer)
        layer_expert_units[layer] = [experts]
        layer_moe_blocks[layer] = moe_block
    model.layers = layers

    fsdp_modules = {layer: {} for layer in layers}
    fsdp_plan = SimpleNamespace(
        prefetch_modules=None,
        num_to_forward_prefetch=2,
        num_to_backward_prefetch=1,
        prefetch_wait_a2a=True,
        backward_prefetch_on_moe_input=True,
    )

    assert _register_backward_prefetch_on_moe_input is register_backward_prefetch_on_moe_input
    set_modules_to_prefetch(model, fsdp_modules, fsdp_plan, layer_expert_units, layer_moe_blocks)

    l0, l1, l2 = layers
    e0, e1, e2 = l0.mlp.experts, l1.mlp.experts, l2.mlp.experts
    assert l0.forward_prefetch_targets == [e0, l1, e1, l2, e2]
    assert l1.forward_prefetch_targets == [e1, l2, e2]
    assert l2.forward_prefetch_targets == [e2]
    for layer in layers:
        assert layer.backward_prefetch_targets == [layer]
        assert layer.mlp.experts.backward_prefetch_targets == [layer.mlp.experts]

    # Native FSDPTurbo records expert a2a events from ExpertParallel; layer wait hooks consume them.
    ep_utils.record_last_expert_a2a_event(e0, "native_ev_0")
    x = torch.randn(2, 2, requires_grad=True)
    out = l1(l0(x))
    assert waited_events == ["native_ev_0"]

    unshard_order: list[nn.Module] = []
    for unit in (l0, e0):
        orig_unshard = unit._param_group.unshard

        def _track(u=unit, orig=orig_unshard):
            unshard_order.append(u)
            orig()

        unit._param_group.unshard = _track

    out.sum().backward()
    # Native FSDPTurbo orders MoE backward prefetch targets as [experts, dense].
    assert unshard_order == [e0, l0]
    assert l0._param_group.unshard_states == [TrainingState.PRE_BACKWARD]
    assert e0._param_group.unshard_states == [TrainingState.PRE_BACKWARD]
    assert waited_events == ["native_ev_0", "ev_1"]
    ep_utils.record_last_expert_a2a_event(None, None)


def test_configure_prefetch_and_a2a_zero_depths_and_reversible_handles():
    '''
    Author: FSDPTurbo Team
    Date: 2026-12-10
    Description: Verify zero-depth clearing/disabling and reversible handle cleanup in configure_prefetch_and_a2a.
    Remarks: Pure CPU test.
    '''
    model = nn.Sequential(_DummyFSDPUnit(), _DummyFSDPUnit())
    b0, b1 = model[0], model[1]
    b0.set_modules_to_forward_prefetch([b1])
    group = PrefetchGroupSpec(blocks=[b0, b1])

    handles = configure_prefetch_and_a2a(
        model,
        [group],
        forward_prefetch_depth=0,
        backward_prefetch_depth=0,
    )
    assert handles == []
    assert b0.forward_prefetch_targets == []
    b0._param_group.pre_backward(True)
    b1._param_group.pre_backward(True)
    assert b0._param_group.pre_backward_calls == [False]
    assert b1._param_group.pre_backward_calls == [False]
