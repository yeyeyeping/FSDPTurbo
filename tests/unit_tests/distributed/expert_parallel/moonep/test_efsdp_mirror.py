# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""CPU checks for MoonEP's FSDP2-owned expert path (efsdp>1).

MoonEP no longer rejects expert FSDP. With ``fsdp_owned_weights`` the pooled
VMM home is a mirror: each layer copies the unsharded parameter in, and the
home gradient is returned unscaled so expert FSDP2 can reduce-scatter it.
These tests stub the device backend; the NPU numerical check is the
``MOONEP_EFSDP>1`` path in ``tests/system_tests/model/moonep/test_moonep.py``.
"""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from fsdp_turbo.distributed.expert_parallel.moonep.backend import _CudaProjection  # noqa: E402
from fsdp_turbo.distributed.expert_parallel.moonep.dispatcher import (  # noqa: E402
    parallelize_moonep_module,
)
from fsdp_turbo.distributed.expert_parallel.moonep.runtime import (  # noqa: E402
    MoonEPRuntime,
    MoonEPSymmetricProjection,
    _validate_projection_source,
    to_empty_keeping_vmm_home,
)


def _home_grad():
    grad = torch.arange(2 * 4 * 4, dtype=torch.float32).reshape(2, 4, 4)
    return grad + 0.5


def _projection(fsdp_owned, *, param_dtype=torch.bfloat16, factor=4.0):
    """A projection whose reduction backend returns a known FP32 home gradient."""
    home_grad = _home_grad()
    synced = []
    module = torch.nn.Module()
    module.proj = torch.nn.Parameter(torch.ones(2, 4, 4, dtype=param_dtype))
    projection = MoonEPSymmetricProjection.__new__(MoonEPSymmetricProjection)
    projection.runtime = SimpleNamespace(
        fsdp_owned_weights=fsdp_owned,
        experts_per_rank=2,
        prefetch_slots=2,
        gradient_divide_factor=factor,
        sync_replica_gradients=lambda grad: synced.append(grad.clone()) or grad,
        backend=SimpleNamespace(
            rendezvous_before_reduce=lambda *_args, **_kwargs: None,
            reduce_staged_gradient=lambda *_args, **_kwargs: home_grad,
        ),
    )
    projection.role = "down"
    projection.resources = SimpleNamespace(home_weight=torch.zeros(2, 4, 4, dtype=torch.bfloat16))
    projection._staged_dtype = torch.bfloat16
    projection._param_module = module
    projection._param_name = "proj"
    projection.parameter = module.proj
    return projection, home_grad, module, synced


def test_fsdp_owned_gradient_is_private_unscaled_and_cast():
    projection, home_grad, module, synced = _projection(True, param_dtype=torch.bfloat16, factor=8.0)
    result = projection.finish_gradient(buffer=None, plan=None)
    assert result.dtype == torch.bfloat16
    assert result.data_ptr() != home_grad.data_ptr()
    torch.testing.assert_close(result.float(), home_grad)
    assert not synced
    assert module.proj.dtype == torch.bfloat16


def test_fsdp_owned_gradient_keeps_fp32_when_the_parameter_is_fp32():
    projection, home_grad, _, synced = _projection(True, param_dtype=torch.float32)
    result = projection.finish_gradient(buffer=None, plan=None)
    assert result.dtype == torch.float32
    torch.testing.assert_close(result, home_grad)
    assert not synced


def test_owned_path_still_syncs_replicas_and_divides():
    projection, home_grad, _, synced = _projection(False, factor=4.0)
    result = projection.finish_gradient(buffer=None, plan=None)
    assert len(synced) == 1
    torch.testing.assert_close(synced[0], home_grad)
    torch.testing.assert_close(result.float(), home_grad / 4)


def test_refill_copies_the_live_parameter_including_a_swapped_attribute():
    projection, _, module, _ = _projection(True)
    fresh = torch.full((2, 4, 4), 3.0, dtype=torch.bfloat16)
    module.proj = torch.nn.Parameter(fresh)
    projection.refill_home_from_parameter()
    torch.testing.assert_close(projection.resources.home_weight.float(), fresh.float())


def test_refill_rejects_a_still_sharded_parameter():
    projection, _, module, _ = _projection(True)
    module.proj = torch.nn.Parameter(torch.zeros(2, 2, 4, dtype=torch.bfloat16))
    with pytest.raises(RuntimeError, match="does not match"):
        projection.refill_home_from_parameter()


def test_bind_follows_the_module_attribute():
    projection, _, module, _ = _projection(True)
    replacement = torch.nn.Parameter(torch.zeros(2, 4, 4, dtype=torch.bfloat16))
    projection.bind_module_parameter(module, "proj")
    module.proj = replacement
    assert projection.module_parameter() is replacement


def test_begin_expert_layer_is_a_noop_when_moonep_owns_the_weights():
    runtime = MoonEPRuntime.__new__(MoonEPRuntime)
    runtime.fsdp_owned_weights = False
    runtime.device_module = SimpleNamespace(synchronize=lambda: (_ for _ in ()).throw(AssertionError("sync")))
    gate_up = SimpleNamespace(role="gate_up")
    down = SimpleNamespace(role="down")
    MoonEPRuntime.begin_expert_layer(runtime, gate_up, down)


def _host_with_moonep_experts(efsdp_size):
    home = torch.ones(2, 4, dtype=torch.bfloat16)
    host = torch.nn.Module()
    host.config = SimpleNamespace(
        distributed=SimpleNamespace(
            expert_fully_shard_parallel_size=efsdp_size,
            ep_plan=SimpleNamespace(dispatcher="moonep"),
        )
    )
    experts = torch.nn.Module()
    down = torch.ones(2, 4, dtype=torch.bfloat16)
    experts.gate_up_proj = torch.nn.Parameter(home)
    experts.down_proj = torch.nn.Parameter(down)
    experts.bias = torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
    object.__setattr__(experts, "_moonep_gate_up", object())
    host.experts = experts
    return host, home, down


def test_to_empty_keeps_vmm_parameter_storage_for_moonep_efsdp1():
    host, home, down = _host_with_moonep_experts(1)
    bias_ptr = host.experts.bias.data_ptr()
    to_empty_keeping_vmm_home(host, device="cpu")
    assert host.experts.gate_up_proj.data_ptr() == home.data_ptr()
    assert host.experts.down_proj.data_ptr() == down.data_ptr()
    torch.testing.assert_close(host.experts.gate_up_proj, home)
    assert host.experts.bias.data_ptr() != bias_ptr


def test_to_empty_still_materializes_moonep_experts_when_efsdp_gt_1():
    host, home, _down = _host_with_moonep_experts(4)
    host.to_empty(device="cpu")
    assert host.experts.gate_up_proj.data_ptr() != home.data_ptr()


def test_begin_expert_layer_refills_gate_up_then_down():
    filled = []
    runtime = MoonEPRuntime.__new__(MoonEPRuntime)
    runtime.fsdp_owned_weights = True
    runtime.device_module = SimpleNamespace(synchronize=lambda: (_ for _ in ()).throw(AssertionError("sync")))
    gate_up = SimpleNamespace(role="gate_up", refill_home_from_parameter=lambda: filled.append("gate_up"))
    down = SimpleNamespace(role="down", refill_home_from_parameter=lambda: filled.append("down"))
    MoonEPRuntime.begin_expert_layer(runtime, gate_up, down)
    assert filled == ["gate_up", "down"]


def _stub_runtime(fsdp_owned):
    home = torch.zeros(2, 128, 128, dtype=torch.bfloat16)
    return SimpleNamespace(
        fsdp_owned_weights=fsdp_owned,
        experts_per_rank=2,
        rank=0,
        group=None,
        get_projection_pool=lambda *_args: object(),
        backend=SimpleNamespace(create_projection=lambda *_args: SimpleNamespace(home_weight=home)),
    )


def test_fsdp_owned_projection_keeps_the_source_and_skips_the_home_copy():
    source = torch.nn.Parameter(torch.ones(4, 128, 128, dtype=torch.bfloat16))
    projection = MoonEPSymmetricProjection(_stub_runtime(True), "down", source, ep_mesh=None)
    assert projection.parameter is source
    assert torch.count_nonzero(projection.resources.home_weight) == 0


def test_fp32_source_is_allowed_only_for_the_mirror():
    source = torch.zeros(4, 128, 128, dtype=torch.float32)
    _validate_projection_source("down", source, ep_size=2, device_type="cpu", allow_fp32=True)
    with pytest.raises(RuntimeError, match="BF16"):
        _validate_projection_source("down", source, ep_size=2, device_type="cpu", allow_fp32=False)
    bf16 = source.to(torch.bfloat16)
    _validate_projection_source("down", bf16, ep_size=2, device_type="cpu", allow_fp32=False)


def test_cuda_backend_rejects_the_mirror():
    runtime = SimpleNamespace(fsdp_owned_weights=True)
    with pytest.raises(RuntimeError, match="Ascend backend only"):
        _CudaProjection(None, runtime, None, 128, 128)


def test_fsdp_mirror_keeps_the_module_parameters():
    module = torch.nn.Module()
    module.gate_up_proj = torch.nn.Parameter(torch.zeros(4, 512, 512, dtype=torch.bfloat16))
    module.down_proj = torch.nn.Parameter(torch.zeros(4, 512, 256, dtype=torch.bfloat16))
    module.hidden_dim = 512
    module.num_global_experts = 4
    module.act_fn = torch.nn.SiLU()
    gate_up_param = module.gate_up_proj
    down_param = module.down_proj
    bound = []

    def distribute(role, source, _mesh, _transposed):
        projection = SimpleNamespace(
            role=role,
            parameter=source,
            bind_module_parameter=lambda owner, name, role=role: bound.append((role, owner, name)),
        )
        return projection

    runtime = SimpleNamespace(
        fsdp_owned_weights=True,
        register_hidden_size=lambda _hidden: None,
        distribute_projection=distribute,
    )
    parallelize_moonep_module(module, runtime, ep_mesh=None)
    assert module.gate_up_proj is gate_up_param
    assert module.down_proj is down_param
    assert bound == [("gate_up", module, "gate_up_proj"), ("down", module, "down_proj")]
    assert module._moonep_gate_up.parameter is gate_up_param
