# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

import sys
from dataclasses import dataclass, field
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import fsdp_turbo.distributed.expert_parallel.expert_parallel as expert_parallel_mod
import fsdp_turbo.integration.veomni.adapter as veomni_adapter_mod
import fsdp_turbo.integration.veomni.quant as veomni_quant_mod
from fsdp_turbo.distributed.expert_parallel.utils import DISPATCH_SPLIT_POLICY_ATTR
from fsdp_turbo.fsdp_turbo_config import QuantizeConfig
from fsdp_turbo.integration.veomni import apply_fsdp_turbo_patch, remove_fsdp_turbo_patch


@dataclass
class _TurboOpts:
    fsdp_implementation: str = "native"
    forward_prefetch_depth: int = 1
    backward_prefetch_depth: int = 1
    prefetch_wait_a2a: bool = False
    backward_prefetch_on_moe_input: bool = False
    quantization_plan: dict | None = None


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
    ops_implementation: SimpleNamespace = field(
        default_factory=lambda: SimpleNamespace(
            linear_implementation="eager",
            gated_mlp_implementation="eager",
            moe_implementation="fused_npu",
        )
    )
    lora_config: dict = field(default_factory=dict)


@pytest.fixture(autouse=True)
def _cleanup_adapter():
    remove_fsdp_turbo_patch()
    veomni_adapter_mod._ADAPTER.fsdp = True
    veomni_adapter_mod._ADAPTER.fsdp_config = None
    yield
    remove_fsdp_turbo_patch()
    veomni_adapter_mod._ADAPTER.fsdp = True
    veomni_adapter_mod._ADAPTER.fsdp_config = None


def _install_fake_veomni(monkeypatch, *, parallel_state, parallelize_impl=None):
    veomni_pkg = ModuleType("veomni")
    dist_pkg = ModuleType("veomni.distributed")
    tp_mod = ModuleType("veomni.distributed.torch_parallelize")
    ps_mod = ModuleType("veomni.distributed.parallel_state")

    def orig_fully_shard(module: nn.Module, **kwargs: object) -> nn.Module:
        del kwargs
        return module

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

    tp_mod.fully_shard = orig_fully_shard
    tp_mod.parallelize_model_fsdp2 = parallelize_impl or default_parallelize
    ps_mod.get_parallel_state = lambda: parallel_state

    for name, mod in (
        ("veomni", veomni_pkg),
        ("veomni.distributed", dist_pkg),
        ("veomni.distributed.torch_parallelize", tp_mod),
        ("veomni.distributed.parallel_state", ps_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    return tp_mod


def test_parse_quantization_plan_defaults_and_validation():
    '''
    Author: FSDPTurbo Team
    Date: 2026-12-10
    Description: Verify quantization_plan defaults LP-AG off and rejects invalid keys or options.
    Remarks: Pure CPU test.
    '''
    assert veomni_quant_mod.parse_quantization_plan(None) is None
    assert veomni_quant_mod.parse_quantization_plan({}) is None
    assert (
        veomni_quant_mod.parse_quantization_plan({"quant_recipe": None, "converters": ["quantize.linear.mx"]}) is None
    )

    plan = veomni_quant_mod.parse_quantization_plan(
        {
            "quant_recipe": "mxfp8",
            "quant_format": "E4M3",
            "converters": ["quantize.linear.mx", "quantize.moe.mx"],
            "quant_apply_modules": ["layers.{*}.*"],
        }
    )
    assert plan is not None
    assert plan.enable_fsdp_low_precision_all_gather is False
    assert plan.fsdp_world_size == 1
    assert plan.quant_gmm is False
    assert plan.gemm_gradient_accumulation_fusion is False
    assert plan._recompute_aware is False
    assert plan.block_size == 32

    # Pre-built QuantizeConfig instances have VeOmni-unsupported options clamped internally.
    clamped = veomni_quant_mod.parse_quantization_plan(
        QuantizeConfig(
            quant_recipe="mxfp8",
            quant_format="E4M3",
            converters=["quantize.linear.mx"],
            enable_fsdp_low_precision_all_gather=True,
            fsdp_world_size=8,
            quant_gmm=True,
        )
    )
    assert clamped is not None
    assert clamped.enable_fsdp_low_precision_all_gather is False
    assert clamped.fsdp_world_size == 1
    assert clamped.quant_gmm is False

    with pytest.raises(TypeError, match="must be a mapping"):
        veomni_quant_mod.parse_quantization_plan(["quantize.linear.mx"])

    for bad_plan, match in (
        (
            {
                "quant_recipe": "mxfp8",
                "converters": ["quantize.linear.mx"],
                "enable_fsdp_low_precision_all_gather": True,
            },
            "Unsupported option",
        ),
        (
            {
                "quant_recipe": "mxfp8",
                "converters": ["quantize.linear.mx"],
                "quant_gmm": True,
            },
            "Unsupported option",
        ),
        ({"quant_recipe": "w4a16", "converters": ["quantize.moe.w4a16"], "block_size": 16}, "block_size=32"),
        (
            {"quant_recipe": "w4a16", "converters": ["quantize.moe.w4a16"], "extra_args": {"weight_layout": "bad"}},
            "weight_layout",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            veomni_quant_mod.parse_quantization_plan(bad_plan)


def test_validate_veomni_quant_compatibility_rejects_conflicting_native_ops_and_lora():
    '''
    Author: FSDPTurbo Team
    Date: 2026-12-10
    Description: Verify VeOmni native low-precision ops and LoRA are rejected when Turbo quantization_plan is active.
    Remarks: Pure CPU test.
    '''
    linear_plan = {
        "quant_recipe": "mxfp8",
        "quant_format": "E4M3",
        "converters": ["quantize.linear.mx"],
    }
    moe_plan = {
        "quant_recipe": "mxfp8",
        "quant_format": "E4M3",
        "converters": ["quantize.moe.mx"],
    }

    with pytest.raises(ValueError, match="linear_implementation='eager'"):
        apply_fsdp_turbo_patch(
            _ModelCfg(
                accelerator=_AccelCfg(fsdp_config=_FSDPCfg(fsdp_turbo=_TurboOpts(quantization_plan=linear_plan))),
                ops_implementation=SimpleNamespace(
                    linear_implementation="torchao",
                    gated_mlp_implementation="eager",
                    moe_implementation="fused_npu",
                ),
            )
        )

    with pytest.raises(ValueError, match="gated_mlp_implementation='eager'"):
        apply_fsdp_turbo_patch(
            _ModelCfg(
                accelerator=_AccelCfg(fsdp_config=_FSDPCfg(fsdp_turbo=_TurboOpts(quantization_plan=linear_plan))),
                ops_implementation=SimpleNamespace(
                    linear_implementation="eager",
                    gated_mlp_implementation={"name": "eager", "overrides": [{"name": "torchao"}]},
                    moe_implementation="fused_npu",
                ),
            )
        )

    with pytest.raises(ValueError, match="quantizing moe_implementation"):
        apply_fsdp_turbo_patch(
            _ModelCfg(
                accelerator=_AccelCfg(fsdp_config=_FSDPCfg(fsdp_turbo=_TurboOpts(quantization_plan=moe_plan))),
                ops_implementation=SimpleNamespace(
                    linear_implementation="eager",
                    gated_mlp_implementation="eager",
                    moe_implementation="deepgemm",
                ),
            )
        )

    with pytest.raises(ValueError, match="lora_config"):
        apply_fsdp_turbo_patch(
            _ModelCfg(
                accelerator=_AccelCfg(fsdp_config=_FSDPCfg(fsdp_turbo=_TurboOpts(quantization_plan=moe_plan))),
                lora_config={"r": 8},
            )
        )


def test_adapter_applies_quant_plan_before_fsdp_and_installs_reversible_local_moe_forward(monkeypatch):
    '''
    Author: FSDPTurbo Team
    Date: 2026-12-10
    Description: Verify quantization_plan runs before parallelize_model_fsdp2, replaces experts.forward, and unpatches cleanly.
    Remarks: Pure CPU end-to-end test for single-rank (ep_size=1) MoE forward and backward.
    '''
    call_order: list[str] = []
    experts_forward_calls: list[tuple[torch.Tensor, torch.Tensor]] = []

    class _FakeVeOmniExperts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_experts = 2
            self.hidden_dim = 4
            self.gate_up_proj = nn.Parameter(torch.randn(2, 8, 4) * 0.1)
            self.down_proj = nn.Parameter(torch.randn(2, 4, 4) * 0.1)

        def forward(self, hidden_states, top_k_index, top_k_weights):
            raise AssertionError("VeOmni original experts.forward should be replaced while patched")

    class _FakeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.experts = _FakeVeOmniExperts()

        def set_reshard_after_backward(self, flag: bool) -> None:
            self.reshard_flag = flag

    def fake_apply_quant(model: nn.Module, plan, *, efsdp_size: int, weight_quant_fn) -> None:
        call_order.append("apply_quantization_plan")
        assert efsdp_size == 1
        assert weight_quant_fn is None
        assert plan.enable_fsdp_low_precision_all_gather is False

        def converted_experts_forward(
            hidden_states,
            split_list,
            activation_fn,
            gate_up_weight,
            down_weight,
            prepare_down_fn=None,
        ):
            del prepare_down_fn
            experts_forward_calls.append((hidden_states, split_list))
            chunks = hidden_states.split(split_list.tolist())
            outputs = []
            for idx, chunk in enumerate(chunks):
                if chunk.shape[0] == 0:
                    outputs.append(chunk.new_empty((0, down_weight.shape[1])))
                    continue
                inter = F.linear(chunk, gate_up_weight[idx])
                outputs.append(F.linear(activation_fn(inter), down_weight[idx]))
            return torch.cat(outputs, dim=0)

        model.experts._quant_config = SimpleNamespace(
            dispatch_preprocess_fn=None,
            alltoall_dispatch_fn=None,
            alltoall_combine_fn=None,
            fixed_router_fn=None,
        )
        model.experts.experts_forward = converted_experts_forward

    def fake_parallelize(model: nn.Module, **kwargs: object) -> nn.Module:
        del kwargs
        call_order.append("parallelize_model_fsdp2")
        return model

    monkeypatch.setattr(veomni_quant_mod, "apply_quantization_plan", fake_apply_quant)
    tp_mod = _install_fake_veomni(
        monkeypatch,
        parallel_state=SimpleNamespace(ep_enabled=False, extra_parallel_enabled=lambda _: False),
        parallelize_impl=fake_parallelize,
    )

    plan = {
        "quant_recipe": "mxfp8",
        "quant_format": "E4M3",
        "converters": ["quantize.moe.mx"],
        "quant_apply_modules": ["experts"],
    }
    apply_fsdp_turbo_patch(
        _ModelCfg(accelerator=_AccelCfg(fsdp_config=_FSDPCfg(fsdp_turbo=_TurboOpts(quantization_plan=plan))))
    )
    model = _FakeModel()
    tp_mod.parallelize_model_fsdp2(model)

    assert call_order == ["apply_quantization_plan", "parallelize_model_fsdp2"]
    assert model.experts._quant_config.weight_quant_fn is None
    assert model.experts._quant_config.enable_lp_all_gather is False

    x = torch.randn(3, 4, requires_grad=True)
    top_k_index = torch.tensor([[0], [1], [0]], dtype=torch.int64)
    top_k_weights = torch.tensor([[0.5], [1.0], [0.25]], requires_grad=True)
    out = model.experts(x, top_k_index, top_k_weights)
    assert out.shape == x.shape
    assert len(experts_forward_calls) == 1
    out.sum().backward()
    assert (
        x.grad is not None and model.experts.gate_up_proj.grad is not None and model.experts.down_proj.grad is not None
    )

    # Empty token batch preserves zero gradients cleanly.
    empty_x = torch.empty(0, 4, requires_grad=True)
    empty_idx = torch.empty(0, 1, dtype=torch.int64)
    empty_w = torch.empty(0, 1, requires_grad=True)
    empty_out = model.experts(empty_x, empty_idx, empty_w)
    assert empty_out.shape == (0, 4)
    empty_out.sum().backward()
    assert empty_x.grad is not None

    # Unpatching restores the original VeOmni experts.forward method.
    remove_fsdp_turbo_patch()
    with pytest.raises(AssertionError, match="VeOmni original experts.forward"):
        model.experts(x.detach(), top_k_index, top_k_weights.detach())


def test_install_turbo_moe_forwards_ep_mode_wires_veomni_ep_group(monkeypatch):
    '''
    Author: FSDPTurbo Team
    Date: 2026-12-10
    Description: Verify EP mode binds get_experts_forward_fn with VeOmni ep_group and sets expert metadata.
    Remarks: Pure CPU test with mocked distributed group.
    '''
    fake_group = object()
    captured: dict[str, object] = {}

    def fake_get_experts_forward_fn(*, ep_group, ep_plan, dispatcher, module):
        captured["ep_group"] = ep_group
        captured["ep_plan"] = ep_plan
        captured["dispatcher"] = dispatcher
        captured["module"] = module

        def ep_forward(self, hidden_states, top_k_index, top_k_weights):
            del self, top_k_index, top_k_weights
            return hidden_states + 1.0

        return ep_forward

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2 if group is fake_group else 1)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 1 if group is fake_group else 0)
    monkeypatch.setattr(expert_parallel_mod, "get_experts_forward_fn", fake_get_experts_forward_fn)

    class _EPExperts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_experts = 4
            self.gate_up_proj = nn.Parameter(torch.randn(2, 8, 4))
            self.down_proj = nn.Parameter(torch.randn(2, 4, 4))
            self._quant_config = SimpleNamespace(
                dispatch_preprocess_fn=None,
                alltoall_dispatch_fn=None,
                alltoall_combine_fn=None,
                fixed_router_fn=None,
            )

        def experts_forward(self, *args, **kwargs):
            del args, kwargs

        def forward(self, hidden_states, top_k_index, top_k_weights):
            del top_k_index, top_k_weights
            return hidden_states

    experts = _EPExperts()
    ps = SimpleNamespace(ep_enabled=True, ep_group=fake_group)
    saved = veomni_quant_mod.install_turbo_moe_forwards([experts], parallel_state=ps, reuse_dispatch_splits=True)

    assert captured["ep_group"] is fake_group
    assert captured["dispatcher"] == "all2all"
    assert captured["ep_plan"].reuse_dispatch_splits is True
    assert experts.num_global_experts == 4
    assert experts.num_local_experts == 2
    assert experts.local_expert_indices == [2, 3]
    assert experts.expert_ids_per_ep_rank.tolist() == [0, 1, 0, 1]
    assert getattr(experts, DISPATCH_SPLIT_POLICY_ATTR).enabled is True
    assert experts._quant_config.dispatch_preprocess_fn is not None

    x = torch.zeros(2, 4)
    torch.testing.assert_close(experts(x, torch.zeros(2, 1, dtype=torch.long), torch.ones(2, 1)), x + 1.0)
    veomni_quant_mod.restore_turbo_moe_forwards(saved)
    torch.testing.assert_close(experts(x, torch.zeros(2, 1, dtype=torch.long), torch.ones(2, 1)), x)


def test_apply_veomni_quantization_plan_validates_moe_matches_and_layout(monkeypatch):
    '''
    Author: FSDPTurbo Team
    Date: 2026-12-10
    Description: Verify MoE converters fail loudly when matching 0 modules or unsupported split-weight layouts.
    Remarks: Pure CPU test.
    '''
    plan = veomni_quant_mod.parse_quantization_plan(
        {"quant_recipe": "mxfp8", "quant_format": "E4M3", "converters": ["quantize.moe.mx"]}
    )
    assert plan is not None

    monkeypatch.setattr(veomni_quant_mod, "apply_quantization_plan", lambda *a, **kw: None)
    with pytest.raises(RuntimeError, match="matched 0 expert modules"):
        veomni_quant_mod.apply_veomni_quantization_plan(nn.Linear(4, 4), plan)

    class _SplitExperts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = nn.Parameter(torch.randn(2, 4, 4))
            self._quant_config = SimpleNamespace()

        def experts_forward(self, *args, **kwargs):
            del args, kwargs

    with pytest.raises(ValueError, match="merged 'gate_up_proj' and 'down_proj'"):
        veomni_quant_mod.apply_veomni_quantization_plan(_SplitExperts(), plan)


def test_resolve_compute_device_handles_cpu_offload_and_accelerator_weights(monkeypatch):
    '''
    Author: FSDPTurbo Team
    Date: 2026-12-10
    Description: Verify _resolve_compute_device preserves accelerator devices and resolves mesh device under CPU offload.
    Remarks: Pure CPU test.
    '''
    cuda_mesh_ps = SimpleNamespace(device_mesh=SimpleNamespace(device_type="cuda"))
    monkeypatch.setattr(veomni_quant_mod.torch.cuda, "is_available", lambda: False)
    assert veomni_quant_mod._resolve_compute_device(cuda_mesh_ps, torch.device("cpu")) == torch.device("cuda")
    assert veomni_quant_mod._resolve_compute_device(cuda_mesh_ps, torch.device("meta")) == torch.device("cuda")

    monkeypatch.setattr(veomni_quant_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(veomni_quant_mod.torch.cuda, "current_device", lambda: 3)
    assert veomni_quant_mod._resolve_compute_device(cuda_mesh_ps, torch.device("cpu")) == torch.device("cuda", 3)

    cpu_device = torch.device("cpu")
    npu_calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        veomni_quant_mod.torch,
        "npu",
        SimpleNamespace(is_available=lambda: True, current_device=lambda: 5),
        raising=False,
    )
    monkeypatch.setattr(veomni_quant_mod.torch, "device", lambda *args: npu_calls.append(args) or args)
    npu_mesh_ps = SimpleNamespace(device_mesh=SimpleNamespace(device_type="npu"))
    assert veomni_quant_mod._resolve_compute_device(npu_mesh_ps, cpu_device) == ("npu", 5)
    assert npu_calls == [("npu", 5)]

    monkeypatch.undo()
    assert veomni_quant_mod._resolve_compute_device(cuda_mesh_ps, torch.device("cuda", 2)) == torch.device("cuda", 2)
    assert veomni_quant_mod._resolve_compute_device(SimpleNamespace(), torch.device("cpu")) == torch.device("cpu")
