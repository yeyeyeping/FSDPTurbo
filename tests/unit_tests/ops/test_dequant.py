from unittest.mock import Mock

import pytest
import torch

from fsdp_turbo.ops import registry
from fsdp_turbo.ops.mx_to_block_mx_quant import mx_to_block_mx_quant, mx_to_block_mx_quant_ascendc

torch_npu = pytest.importorskip("torch_npu")
try:
    import cann_ops_nn
except ImportError:
    cann_ops_nn = None
if cann_ops_nn is None or not hasattr(torch.ops.cann_ops_nn, "mx_to_block_mx_quant"):
    pytest.skip(
        "cann_ops_nn lacks mx_to_block_mx_quant; W4A8 unavailable on this stack",
        allow_module_level=True,
    )


def _rel_mse(a, b):
    err = (a.float().cpu() - b.float().cpu()) ** 2
    scale = a.float().mean().abs() ** 2 + 1e-12
    return torch.mean(err) / scale


@pytest.mark.parametrize(
    "backend,kernel_available", [(None, True), ("eager", True), (None, False)], ids=["ascendc", "eager", "fallback"]
)
def test_mx_to_block_mx_quant_npu_matches_cpu(backend, kernel_available, monkeypatch):
    """Check backend dispatch on NPU and parity with the CPU scale layouts."""
    monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", {})
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})
    registry.set_ops_backend_config({"mx_to_block_mx_quant": backend})
    cann_op = Mock(wraps=torch.ops.cann_ops_nn.mx_to_block_mx_quant)
    monkeypatch.setattr(torch.ops.cann_ops_nn, "mx_to_block_mx_quant", cann_op)
    if not kernel_available:
        monkeypatch.setattr(mx_to_block_mx_quant_ascendc, "import_module", Mock(side_effect=ModuleNotFoundError))

    x = torch.empty((1024, 4096), dtype=torch.bfloat16).uniform_(-0.03, 0.04).to("npu")

    weight_mxfp4, weight_mxscale_mxfp4 = torch_npu.npu_dynamic_mx_quant(
        x,
        axis=-1,
        round_mode="rint",
        dst_type=torch_npu.float4_e2m1fn_x2,
        block_size=32,
        scale_alg=0,
    )

    npu_out = mx_to_block_mx_quant(
        weight_mxfp4,
        weight_mxscale_mxfp4,
        dst_type=torch.float8_e4m3fn,
        x_type=torch_npu.float4_e2m1fn_x2,
    )
    cpu_out = mx_to_block_mx_quant(
        weight_mxfp4.clone().cpu(),
        weight_mxscale_mxfp4.clone().cpu(),
        dst_type=torch.float8_e4m3fn,
        x_type=torch_npu.float4_e2m1fn_x2,
    )

    assert cann_op.call_count == int(backend is None and kernel_available)
    for npu_tensor, cpu_tensor, name in zip(npu_out, cpu_out, ("weights", "axis -1 scale", "axis -2 scale")):
        assert npu_tensor.shape == cpu_tensor.shape, f"{name} shape mismatch"
        assert _rel_mse(npu_tensor, cpu_tensor) < 1e-4, f"{name} diverges between npu and cpu"
