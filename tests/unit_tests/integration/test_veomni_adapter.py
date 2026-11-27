# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

from contextlib import contextmanager
from dataclasses import dataclass, field
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn
import torch.distributed._composable_state as composable_state
from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState

from fsdp_turbo.distributed.expert_parallel.utils import get_last_expert_a2a_event
import fsdp_turbo.distributed.fine_grained_fully_shard.param_group as fg_param_group
from fsdp_turbo.distributed.fully_shard_parallel.prefetch import (
    disable_default_backward_prefetch,
    register_backward_prefetch_on_moe_input,
)
import fsdp_turbo.integration.veomni.adapter as veomni_adapter_mod
from fsdp_turbo.integration.veomni import (
    VeOmniFSDPTurboAdapter,
    apply_fsdp_turbo_patch,
    remove_fsdp_turbo_patch,
)


@dataclass
class _TurboOpts:
    forward_prefetch_depth: int = 1
    backward_prefetch_depth: int = 1
    max_inflight_all_gathers: int = 2
    max_inflight_reductions: int = 2
    prefetch_wait_a2a: bool = False
    backward_prefetch_on_moe_input: bool = False


@dataclass
class _FSDPCfg:
    fsdp_mode: str = "turbo_fsdp2"
    reshard_after_forward: bool = True
    reshard_after_backward: bool = True
    forward_prefetch: bool = True
    extra_parallel_only: bool = False
    low_precision_reduce_scatter_comm: bool = False
    expert_weight_fp8_all_gather: bool = False
    fsdp_turbo: _TurboOpts = field(default_factory=_TurboOpts)


@dataclass
class _AccelCfg:
    init_device: str = "meta"
    ep_size: int = 1
    fsdp_config: _FSDPCfg = field(default_factory=_FSDPCfg)
    torch_compile: SimpleNamespace = field(default_factory=lambda: SimpleNamespace(enable=False))


@dataclass
class _ModelCfg:
    accelerator: _AccelCfg = field(default_factory=_AccelCfg)


class _FakeParamGroup:
    def __init__(self, mesh: object, stream: object) -> None:
        self.mesh_info = SimpleNamespace(mesh=mesh)
        self.comm_ctx = SimpleNamespace(all_gather_stream=stream)
        self.pre_backward_calls: list[bool] = []
        self.unshard_states: list[TrainingState] = []
        self._training_state = TrainingState.IDLE

    def pre_backward(self, default_prefetch: bool, *args: object, **kwargs: object) -> None:
        del args, kwargs
        self.pre_backward_calls.append(default_prefetch)

    @contextmanager
    def use_training_state(self, state: TrainingState):
        prev = self._training_state
        self._training_state = state
        try:
            yield
        finally:
            self._training_state = prev

    def unshard(self) -> None:
        self.unshard_states.append(self._training_state)


class _FakeFSDPUnit(nn.Module):
    def __init__(self, mesh: object, stream: object, device_handle: object = None) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(2, 2))
        self.forward_prefetch_targets: list[nn.Module] = []
        self.backward_prefetch_targets: list[nn.Module] = []
        self.reshard_after_backward_flag: bool | None = None
        self._param_group = _FakeParamGroup(mesh=mesh, stream=stream)
        self._state = SimpleNamespace(
            _fsdp_param_group=self._param_group,
            _comm_ctx=SimpleNamespace(all_gather_stream=stream),
            _states_to_backward_prefetch=[],
            _device_handle=device_handle,
        )

    def _get_fsdp_state(self):
        return self._state

    def set_modules_to_forward_prefetch(self, modules: list[nn.Module]) -> None:
        self.forward_prefetch_targets = list(modules)

    def set_modules_to_backward_prefetch(self, modules: list[nn.Module]) -> None:
        self.backward_prefetch_targets = list(modules)
        self._state._states_to_backward_prefetch = [
            m._get_fsdp_state() for m in modules if hasattr(m, "_get_fsdp_state")
        ]

    def set_reshard_after_backward(self, enabled: bool) -> None:
        self.reshard_after_backward_flag = enabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight


def _install_fake_veomni(monkeypatch, *, parallel_state: object, parallelize_impl=None, all_to_all_impl=None):
    veomni_pkg = ModuleType("veomni")
    dist_pkg = ModuleType("veomni.distributed")
    tp_mod = ModuleType("veomni.distributed.torch_parallelize")
    ps_mod = ModuleType("veomni.distributed.parallel_state")
    moe_pkg = ModuleType("veomni.distributed.moe")
    comm_mod = ModuleType("veomni.distributed.moe.comm")
    moe_layer_mod = ModuleType("veomni.distributed.moe.moe_layer")

    def orig_fully_shard(module: nn.Module, **kwargs: object) -> nn.Module:
        del kwargs
        return module

    def sort_fqn_by_submodule_first(fqns: list[str]) -> list[str]:
        return sorted(
            fqns,
            key=lambda name: (
                -name.count("."),
                int(name.rsplit(".", 1)[-1]) if name.rsplit(".", 1)[-1].isdigit() else 0,
                name,
            ),
        )

    def default_parallelize(
        model: nn.Module,
        weights_path: str | None = None,
        enable_reshard_after_forward: bool = True,
        extra_parallel_only: bool = False,
        expert_weight_fp8_all_gather: bool = False,
        **kwargs: object,
    ) -> nn.Module:
        del weights_path, enable_reshard_after_forward, extra_parallel_only, expert_weight_fp8_all_gather, kwargs
        return model

    def default_all_to_all(group: object, tensor: torch.Tensor, out_splits=None, in_splits=None) -> torch.Tensor:
        del group, out_splits, in_splits
        return tensor

    tp_mod.fully_shard = orig_fully_shard
    tp_mod.sort_fqn_by_submodule_first = sort_fqn_by_submodule_first
    tp_mod.parallelize_model_fsdp2 = parallelize_impl or default_parallelize
    ps_mod.get_parallel_state = lambda: parallel_state
    comm_mod.all_to_all = all_to_all_impl or default_all_to_all
    moe_layer_mod.all_to_all = comm_mod.all_to_all

    for mod in (veomni_pkg, dist_pkg, tp_mod, ps_mod, moe_pkg, comm_mod, moe_layer_mod):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)

    return tp_mod, ps_mod, comm_mod, moe_layer_mod


@pytest.fixture(autouse=True)
def _cleanup_singleton_adapter():
    remove_fsdp_turbo_patch()
    veomni_adapter_mod._ADAPTER.fsdp = True
    veomni_adapter_mod._ADAPTER.fsdp_config = None
    yield
    remove_fsdp_turbo_patch()
    veomni_adapter_mod._ADAPTER.fsdp = True
    veomni_adapter_mod._ADAPTER.fsdp_config = None


def test_param_group_inflight_capacities_are_configurable(monkeypatch):
    '''
    Author: FSDPTurbo Team
    Date: 2026-11-26
    Description: Verify FSDPParamGroup uses configured max_inflight_all_gathers and max_inflight_reductions.
    Remarks: Pure CPU unit test with stubbed PyTorchFSDPParamGroup base methods.
    '''
    recorded_ag_caps: list[int | None] = []
    recorded_rs_caps: list[int | None] = []

    class _StubQueue:
        def __init__(self, sink: list[int | None]) -> None:
            self._sink = sink

        def wait_for_capacity(self, *, capacity_bytes=None, incoming_bytes=0, max_pending=None) -> None:
            del capacity_bytes, incoming_bytes
            self._sink.append(max_pending)

        def record(self, event: object, size_bytes: int) -> None:
            del event, size_bytes

    def fake_get_queue(comm_contexts: list[object], name: str) -> _StubQueue:
        del comm_contexts
        return _StubQueue(recorded_ag_caps if name == "inflight_all_gathers" else recorded_rs_caps)

    monkeypatch.setattr(fg_param_group, "get_inflight_queue", fake_get_queue)
    monkeypatch.setattr(fg_param_group.PyTorchFSDPParamGroup, "__init__", lambda self, *a, **kw: None)
    monkeypatch.setattr(fg_param_group.PyTorchFSDPParamGroup, "unshard", lambda self, async_op=False: None)

    group = fg_param_group.FSDPParamGroup(max_inflight_all_gathers=4, max_inflight_reductions=5)
    group._all_gather_result = None
    group.mesh_info = SimpleNamespace(shard_mesh_size=2)
    group.global_comm_ctx = [SimpleNamespace()]
    monkeypatch.setattr(fg_param_group.FSDPParamGroup, "is_unsharded", property(lambda self: False))
    monkeypatch.setattr(fg_param_group.FSDPParamGroup, "_reduce_scatter_process_group", property(lambda self: None))

    group.unshard()
    assert recorded_ag_caps == [4]

    fake_param = SimpleNamespace(
        accumulate_unsharded_grad_if_needed=lambda: None,
        _unsharded_param=torch.ones(2, requires_grad=True),
        unsharded_accumulated_grad=torch.ones(2),
        unsharded_accumulated_grad_data=torch.ones(2),
    )
    comm_ctx = SimpleNamespace(
        all_reduce_state=None,
        reduce_scatter_state=None,
        all_reduce_stream=SimpleNamespace(),
        reduce_scatter_stream=SimpleNamespace(wait_event=lambda e: None),
    )
    group.fsdp_params = [fake_param]
    group.reduce_grads = True
    group.reshard_after_backward = False
    group.comm_ctx = comm_ctx
    group.global_comm_ctx = [comm_ctx]
    group.hook_module = object()
    group._wait_for_post_backward = lambda: None
    group._with_fqn = lambda s: s
    group._orig_dtype = torch.bfloat16
    group._reduce_dtype = torch.float32
    group.device = torch.device("cpu")
    group.all_reduce_grads = False
    group._partial_reduce_output = None
    monkeypatch.setattr(
        fg_param_group,
        "_call_foreach_reduce",
        lambda **kw: (torch.ones(2), SimpleNamespace(), SimpleNamespace(), None, None, None),
    )

    group.post_backward()
    assert recorded_rs_caps == [5]


def test_adapter_rebinds_and_restores_veomni_modules_reversibly(monkeypatch):
    '''
    Author: FSDPTurbo Team
    Date: 2026-11-26
    Description: Verify reversible module rebinding for fully_shard, parallelize_model_fsdp2, and optional all_to_all.
    Remarks: Pure CPU test using synthetic VeOmni modules.
    '''
    ps = SimpleNamespace(any_extra_parallel_enabled=False)
    tp_mod, _, comm_mod, moe_layer_mod = _install_fake_veomni(monkeypatch, parallel_state=ps)
    orig_shard = tp_mod.fully_shard
    orig_parallelize = tp_mod.parallelize_model_fsdp2
    orig_a2a = moe_layer_mod.all_to_all

    native_cfg = _ModelCfg(accelerator=_AccelCfg(fsdp_config=_FSDPCfg(fsdp_mode="fsdp2")))
    adapter = apply_fsdp_turbo_patch(native_cfg)
    assert not adapter.is_patched
    assert tp_mod.fully_shard is orig_shard

    turbo_cfg = _ModelCfg()
    adapter = apply_fsdp_turbo_patch(turbo_cfg)
    assert adapter.is_patched
    assert tp_mod.fully_shard is not orig_shard
    assert tp_mod.parallelize_model_fsdp2 is not orig_parallelize
    assert moe_layer_mod.all_to_all is orig_a2a

    with pytest.raises(RuntimeError, match="changing FSDP options"):
        apply_fsdp_turbo_patch(
            _ModelCfg(accelerator=_AccelCfg(fsdp_config=_FSDPCfg(fsdp_turbo=_TurboOpts(forward_prefetch_depth=3))))
        )

    remove_fsdp_turbo_patch()
    assert not adapter.is_patched
    assert tp_mod.fully_shard is orig_shard
    assert tp_mod.parallelize_model_fsdp2 is orig_parallelize

    a2a_cfg = _ModelCfg(
        accelerator=_AccelCfg(
            ep_size=2,
            fsdp_config=_FSDPCfg(fsdp_turbo=_TurboOpts(prefetch_wait_a2a=True)),
        )
    )
    with VeOmniFSDPTurboAdapter(fsdp=True, fsdp_config=a2a_cfg.accelerator.fsdp_config) as scoped:
        assert scoped.is_patched
        assert moe_layer_mod.all_to_all is not orig_a2a
        assert comm_mod.all_to_all is moe_layer_mod.all_to_all
    assert moe_layer_mod.all_to_all is orig_a2a
    assert comm_mod.all_to_all is orig_a2a


def test_sharding_wrapper_preserves_root_no_reshard_and_passes_inflight_caps(monkeypatch):
    '''
    Author: FSDPTurbo Team
    Date: 2026-11-26
    Description: Verify root fully_shard defaults reshard_after_forward=False and injects inflight capacities.
    Remarks: Pure CPU test.
    '''
    calls: list[tuple[nn.Module, dict[str, object]]] = []

    def fake_fine_grained_shard(module: nn.Module, **kwargs: object) -> nn.Module:
        calls.append((module, kwargs))
        return module

    monkeypatch.setattr(veomni_adapter_mod, "fine_grained_fully_shard", fake_fine_grained_shard)
    tp_mod, _, _, _ = _install_fake_veomni(
        monkeypatch, parallel_state=SimpleNamespace(any_extra_parallel_enabled=False)
    )

    cfg = _ModelCfg(
        accelerator=_AccelCfg(
            fsdp_config=_FSDPCfg(
                fsdp_turbo=_TurboOpts(max_inflight_all_gathers=3, max_inflight_reductions=4),
            )
        )
    )
    apply_fsdp_turbo_patch(cfg)

    layer = nn.Linear(2, 2)
    root = nn.Sequential(layer)
    tp_mod.fully_shard(layer, reshard_after_forward=True)
    tp_mod.fully_shard(root)

    assert calls[0][1]["reshard_after_forward"] is True
    assert calls[0][1]["max_inflight_all_gathers"] == 3
    assert calls[0][1]["max_inflight_reductions"] == 4
    assert calls[1][1]["reshard_after_forward"] is False
    assert calls[1][1]["max_inflight_all_gathers"] == 3
    assert calls[1][1]["max_inflight_reductions"] == 4


def test_parallelize_wrapper_configures_prefix_grouped_prefetch_and_zero_depth(monkeypatch):
    '''
    Author: FSDPTurbo Team
    Date: 2026-11-26
    Description: Verify prefix-isolated multi-depth forward/backward prefetch and zero-depth override.
    Remarks: Pure CPU test covering VLM visual + MoE language stacks and non-EP ExtraParallel exclusion.
    '''
    dense_mesh = object()
    ep_mesh = object()
    emb_mesh = object()
    ag_stream = SimpleNamespace(waited=[], wait_event=lambda ev: None)

    class _CompositeModel(_FakeFSDPUnit):
        def __init__(self) -> None:
            super().__init__(mesh=dense_mesh, stream=ag_stream)
            self.visual = nn.Module()
            self.visual.blocks = nn.ModuleList([_FakeFSDPUnit(dense_mesh, ag_stream) for _ in range(2)])
            for block in self.visual.blocks:
                block._fsdp_modules = [block]

            self.model = nn.Module()
            self.model.layers = nn.ModuleList()
            for idx in range(3):
                layer = _FakeFSDPUnit(dense_mesh, ag_stream)
                experts = _FakeFSDPUnit(ep_mesh, ag_stream)
                emb = _FakeFSDPUnit(emb_mesh, ag_stream)
                layer.mlp = nn.Module()
                layer.mlp.experts = experts
                layer.emb = emb
                layer._fsdp_modules = [experts, emb, layer] if idx > 0 else [emb, layer]
                self.model.layers.append(layer)

    composite = _CompositeModel()
    monkeypatch.setattr(composable_state, "_get_module_state", lambda mod: getattr(mod, "_state", None))
    monkeypatch.setattr(veomni_adapter_mod, "_get_module_state", lambda mod: getattr(mod, "_state", None))
    import fsdp_turbo.distributed.fully_shard_parallel.prefetch as prefetch_mod

    monkeypatch.setattr(prefetch_mod, "_get_module_state", lambda mod: getattr(mod, "_state", None))

    captured_kwargs: dict[str, object] = {}

    def fake_parallelize(
        model: nn.Module,
        weights_path: str | None = None,
        enable_reshard_after_forward: bool = True,
        extra_parallel_only: bool = False,
        expert_weight_fp8_all_gather: bool = False,
        **kwargs: object,
    ) -> nn.Module:
        del weights_path, enable_reshard_after_forward, extra_parallel_only, expert_weight_fp8_all_gather
        captured_kwargs.update(kwargs)
        return model

    ps = SimpleNamespace(
        any_extra_parallel_enabled=True,
        extra_parallel_enabled=lambda name: name in ("ep", "emb"),
        extra_parallel_fsdp_device_mesh={"ep": ep_mesh, "emb": emb_mesh},
    )
    tp_mod, _, _, _ = _install_fake_veomni(monkeypatch, parallel_state=ps, parallelize_impl=fake_parallelize)

    cfg = _ModelCfg(
        accelerator=_AccelCfg(
            ep_size=2,
            fsdp_config=_FSDPCfg(
                reshard_after_backward=False,
                forward_prefetch=True,
                fsdp_turbo=_TurboOpts(forward_prefetch_depth=2, backward_prefetch_depth=2),
            ),
        )
    )
    apply_fsdp_turbo_patch(cfg)
    tp_mod.parallelize_model_fsdp2(composite)

    assert captured_kwargs["enable_forward_prefetch"] is False
    assert composite.reshard_after_backward_flag is False

    vis0, vis1 = composite.visual.blocks[0], composite.visual.blocks[1]
    assert vis0.forward_prefetch_targets == [vis1]
    assert vis1.forward_prefetch_targets == []

    l0, l1, l2 = composite.model.layers[0], composite.model.layers[1], composite.model.layers[2]
    assert l0.forward_prefetch_targets == [l0.emb, l1, l1.emb, l1.mlp.experts, l2, l2.emb, l2.mlp.experts]
    # Trigger module on l2 is _fsdp_modules[0] == l2.mlp.experts (activation-checkpointing safe).
    assert l2.mlp.experts.backward_prefetch_targets == [l1, l1.emb, l1.mlp.experts, l0, l0.emb]

    remove_fsdp_turbo_patch()
    zero_cfg = _ModelCfg(
        accelerator=_AccelCfg(
            fsdp_config=_FSDPCfg(
                forward_prefetch=False,
                fsdp_turbo=_TurboOpts(forward_prefetch_depth=2, backward_prefetch_depth=0),
            )
        )
    )
    apply_fsdp_turbo_patch(zero_cfg)
    tp_mod.parallelize_model_fsdp2(composite)
    assert l0.forward_prefetch_targets == []
    l0._param_group.pre_backward(True)
    assert l0._param_group.pre_backward_calls == [False]


def test_moe_input_backward_prefetch_and_a2a_gating(monkeypatch):
    '''
    Author: FSDPTurbo Team
    Date: 2026-11-26
    Description: Verify backward_prefetch_on_moe_input and prefetch_wait_a2a stream event ordering.
    Remarks: Pure CPU test with fake stream/event provider.
    '''
    dense_mesh = object()
    ep_mesh = object()
    waited_events: list[str] = []
    event_seq = [0]

    class _FakeStream:
        def wait_event(self, event: str) -> None:
            waited_events.append(event)

        def record_event(self) -> str:
            event_seq[0] += 1
            return f"ev_{event_seq[0]}"

    ag_stream = _FakeStream()
    dev_handle = SimpleNamespace(current_stream=lambda: _FakeStream())

    monkeypatch.setattr(composable_state, "_get_module_state", lambda mod: getattr(mod, "_state", None))
    monkeypatch.setattr(veomni_adapter_mod, "_get_module_state", lambda mod: getattr(mod, "_state", None))
    import fsdp_turbo.distributed.expert_parallel.utils as ep_utils
    import fsdp_turbo.distributed.fully_shard_parallel.prefetch as prefetch_mod

    monkeypatch.setattr(ep_utils, "_get_module_state", lambda mod: getattr(mod, "_state", None))
    monkeypatch.setattr(prefetch_mod, "_get_module_state", lambda mod: getattr(mod, "_state", None))

    ps = SimpleNamespace(
        any_extra_parallel_enabled=True,
        extra_parallel_enabled=lambda name: name == "ep",
        extra_parallel_fsdp_device_mesh={"ep": ep_mesh},
    )
    tp_mod, _, _, moe_layer_mod = _install_fake_veomni(monkeypatch, parallel_state=ps)

    class _MoEBlock(nn.Module):
        def __init__(self, experts: _FakeFSDPUnit) -> None:
            super().__init__()
            self.experts = experts

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            dispatched = moe_layer_mod.all_to_all(None, x)
            computed = self.experts(dispatched)
            return moe_layer_mod.all_to_all(None, computed)

    class _MoEDecoder(_FakeFSDPUnit):
        def __init__(self) -> None:
            super().__init__(mesh=dense_mesh, stream=ag_stream, device_handle=dev_handle)
            experts = _FakeFSDPUnit(mesh=ep_mesh, stream=ag_stream, device_handle=dev_handle)
            # Run dispatch + combine inside experts.forward just like VeOmni's dispatch_to_ep_class.
            orig_forward = experts.forward
            experts.forward = lambda t, _orig=orig_forward: moe_layer_mod.all_to_all(
                None, _orig(moe_layer_mod.all_to_all(None, t))
            )
            self.mlp = nn.Module()
            self.mlp.experts = experts
            self.mlp.forward = lambda t: self.mlp.experts(t)
            self._fsdp_modules = [experts, self]

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.mlp(x)

    root = _FakeFSDPUnit(mesh=dense_mesh, stream=ag_stream, device_handle=dev_handle)
    root.layers = nn.ModuleList([_MoEDecoder(), _MoEDecoder()])
    root.forward = lambda x: root.layers[1](root.layers[0](x))

    cfg = _ModelCfg(
        accelerator=_AccelCfg(
            ep_size=2,
            fsdp_config=_FSDPCfg(
                fsdp_turbo=_TurboOpts(
                    forward_prefetch_depth=1,
                    backward_prefetch_depth=1,
                    prefetch_wait_a2a=True,
                    backward_prefetch_on_moe_input=True,
                ),
            ),
        )
    )
    apply_fsdp_turbo_patch(cfg)
    tp_mod.parallelize_model_fsdp2(root)

    # Both dense block and experts on MoE layers hold [self] placeholders to block default backward prefetch.
    for layer in root.layers:
        assert layer.backward_prefetch_targets == [layer]
        assert layer.mlp.experts.backward_prefetch_targets == [layer.mlp.experts]

    x = torch.randn(2, 2, requires_grad=True)
    out = root(x)
    # Layer 0 ran 2 all_to_all calls inside experts (ev_1, ev_2); layer 1 waited on ev_2 (combine A2A) at pre-forward,
    # then layer 1 ran 2 all_to_all calls (ev_3, ev_4).
    assert get_last_expert_a2a_event() == (root.layers[1].mlp.experts, "ev_4")
    assert waited_events == ["ev_2"]

    out.sum().backward()
    # Layer 1's MoE input grad hook prefetched layer 0 and layer 0's experts under PRE_BACKWARD after waiting on ev_5.
    assert waited_events == ["ev_2", "ev_5"]
    assert root.layers[0]._param_group.unshard_states == [TrainingState.PRE_BACKWARD]
    assert root.layers[0].mlp.experts._param_group.unshard_states == [TrainingState.PRE_BACKWARD]


@pytest.mark.parametrize(
    "mutator,match",
    [
        (
            lambda c: setattr(c.accelerator.fsdp_config.fsdp_turbo, "forward_prefetch_depth", True),
            "non-negative integer",
        ),
        (
            lambda c: setattr(c.accelerator.fsdp_config.fsdp_turbo, "backward_prefetch_depth", -1),
            "non-negative integer",
        ),
        (lambda c: setattr(c.accelerator.fsdp_config.fsdp_turbo, "max_inflight_all_gathers", 0), "positive integer"),
        (lambda c: setattr(c.accelerator.fsdp_config.fsdp_turbo, "max_inflight_reductions", False), "positive integer"),
        (lambda c: setattr(c.accelerator.fsdp_config.fsdp_turbo, "prefetch_wait_a2a", 1), "must be bool"),
        (
            lambda c: (
                setattr(c.accelerator, "ep_size", 2),
                setattr(c.accelerator.fsdp_config.fsdp_turbo, "backward_prefetch_depth", 0),
                setattr(c.accelerator.fsdp_config.fsdp_turbo, "backward_prefetch_on_moe_input", True),
            ),
            "backward_prefetch_depth >= 1",
        ),
        (lambda c: setattr(c.accelerator.fsdp_config.fsdp_turbo, "prefetch_wait_a2a", True), "require ep_size > 1"),
        (lambda c: setattr(c.accelerator, "init_device", "npu"), "init_device: meta"),
        (lambda c: setattr(c.accelerator.torch_compile, "enable", True), "torch_compile"),
        (lambda c: setattr(c.accelerator.fsdp_config, "extra_parallel_only", True), "extra_parallel_only"),
        (
            lambda c: setattr(c.accelerator.fsdp_config, "low_precision_reduce_scatter_comm", True),
            "low_precision_reduce_scatter_comm",
        ),
        (
            lambda c: setattr(c.accelerator.fsdp_config, "expert_weight_fp8_all_gather", True),
            "expert_weight_fp8_all_gather",
        ),
    ],
)
def test_adapter_validates_invalid_and_incompatible_configs(mutator, match):
    '''
    Author: FSDPTurbo Team
    Date: 2026-11-26
    Description: Verify fail-fast validation for all 6 FSDPTurbo knobs and mutually exclusive VeOmni options.
    Remarks: Pure CPU test.
    '''
    cfg = _ModelCfg()
    mutator(cfg)
    with pytest.raises(ValueError, match=match):
        apply_fsdp_turbo_patch(cfg)


def test_adapter_rejects_inference_and_direct_helpers():
    '''
    Author: FSDPTurbo Team
    Date: 2026-11-26
    Description: Verify inference rejection and standalone prefetch helper contracts.
    Remarks: Pure CPU test.
    '''
    with pytest.raises(ValueError, match="training only"):
        apply_fsdp_turbo_patch(_ModelCfg(), for_inference=True)

    plain = nn.Linear(2, 2)
    disable_default_backward_prefetch([plain])
    with pytest.raises(RuntimeError, match="_fsdp_param_group"):
        register_backward_prefetch_on_moe_input(plain, [plain])


def test_resolve_ep_fsdp_mesh_slices_2d_veomni_extra_parallel_mesh(monkeypatch):
    '''
    Author: FSDPTurbo Team
    Date: 2026-11-26
    Description: Verify _resolve_ep_fsdp_mesh matches VeOmni's sliced ('ep_fsdp',) sub-mesh from ('ep_fsdp', 'ep').
    Remarks: Pure CPU regression test for real VeOmni ParallelState 2D extra_parallel_fsdp_device_mesh layout.
    '''

    class _FakeSubMesh:
        def __init__(self, names: tuple[str, ...]) -> None:
            self.mesh_dim_names = names

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _FakeSubMesh) and self.mesh_dim_names == other.mesh_dim_names

    class _Fake2DMesh:
        mesh_dim_names = ("ep_fsdp", "ep")

        def __getitem__(self, names: tuple[str, ...]) -> _FakeSubMesh:
            # Return a fresh instance on every slice just like torch.distributed.DeviceMesh.__getitem__.
            return _FakeSubMesh(tuple(names))

    raw_2d_mesh = _Fake2DMesh()
    dense_mesh = object()
    ag_stream = SimpleNamespace(wait_event=lambda ev: None, record_event=lambda: "ev_slice")
    dev_handle = SimpleNamespace(current_stream=lambda: ag_stream)

    monkeypatch.setattr(composable_state, "_get_module_state", lambda mod: getattr(mod, "_state", None))
    monkeypatch.setattr(veomni_adapter_mod, "_get_module_state", lambda mod: getattr(mod, "_state", None))
    import fsdp_turbo.distributed.fully_shard_parallel.prefetch as prefetch_mod

    monkeypatch.setattr(prefetch_mod, "_get_module_state", lambda mod: getattr(mod, "_state", None))

    ps = SimpleNamespace(
        any_extra_parallel_enabled=True,
        extra_parallel_enabled=lambda name: name == "ep",
        extra_parallel_fsdp_device_mesh={"ep": raw_2d_mesh},
    )
    tp_mod, _, _, _ = _install_fake_veomni(monkeypatch, parallel_state=ps)

    root = _FakeFSDPUnit(mesh=dense_mesh, stream=ag_stream, device_handle=dev_handle)
    root.layers = nn.ModuleList()
    for _ in range(2):
        layer = _FakeFSDPUnit(mesh=dense_mesh, stream=ag_stream, device_handle=dev_handle)
        # Separate _FakeSubMesh instance matching VeOmni's para_mesh[para_mesh_dim_names[:-1]]
        experts = _FakeFSDPUnit(mesh=raw_2d_mesh[("ep_fsdp",)], stream=ag_stream, device_handle=dev_handle)
        layer.mlp = nn.Module()
        layer.mlp.experts = experts
        layer._fsdp_modules = [experts, layer]
        root.layers.append(layer)

    cfg = _ModelCfg(
        accelerator=_AccelCfg(
            ep_size=4,
            fsdp_config=_FSDPCfg(
                fsdp_turbo=_TurboOpts(
                    forward_prefetch_depth=1,
                    backward_prefetch_depth=1,
                    prefetch_wait_a2a=True,
                    backward_prefetch_on_moe_input=True,
                ),
            ),
        )
    )
    apply_fsdp_turbo_patch(cfg)
    tp_mod.parallelize_model_fsdp2(root)

    for layer in root.layers:
        assert layer.backward_prefetch_targets == [layer]
        assert layer.mlp.experts.backward_prefetch_targets == [layer.mlp.experts]
