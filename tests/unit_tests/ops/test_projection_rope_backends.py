"""Focused regressions for behavior affected by the operator migration."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from fsdp_turbo.ops import registry
from fsdp_turbo.ops.hf32_linear import hf32_linear
from fsdp_turbo.ops.rope import inplace_rope, partial_rope, rope_ascendc, rope_eager, rope_triton
from fsdp_turbo.ops.vision_flash_attention import (
    vision_flash_attention,
    vision_flash_attention_ascendc,
    vision_flash_attention_eager,
)


@pytest.fixture(autouse=True)
def isolated_config(monkeypatch):
    monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", {})
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_hf32_fallback_keeps_fp32_output_and_operand_gradients(dtype):
    registry.set_ops_backend_config({"hf32_linear": "eager"})
    x = torch.randn(2, 3, 8, dtype=dtype, requires_grad=True)
    weight = torch.randn(5, 8, dtype=dtype, requires_grad=True)
    reference = F.linear(x.float(), weight.float())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = hf32_linear(x, weight)
    assert output.dtype == torch.float32
    torch.testing.assert_close(output, reference, rtol=0, atol=0)
    gradient = torch.randn_like(output)
    for actual, expected in zip(
        torch.autograd.grad(output, (x, weight), gradient),
        torch.autograd.grad(reference, (x, weight), gradient),
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("rank", [3, 4])
@pytest.mark.parametrize("inverse", [False, True])
def test_triton_rotation_preserves_output_and_shared_input_gradients(monkeypatch, rank, inverse):
    monkeypatch.setitem(registry._BACKEND_REGISTRY["inplace_rope"], "triton", {"cpu": rope_triton.inplace_rope})
    registry.set_ops_backend_config({"inplace_rope": "triton"})
    calls = []

    def native_rotation(value, cos, sin):
        calls.append(value.shape)
        return value.copy_(rope_eager.inplace_rope(value, cos.unsqueeze(-2), sin.unsqueeze(-2), interleaved=True))

    monkeypatch.setattr(rope_triton, "_get_inplace_rope", lambda: native_rotation)
    shape = (2, 5, 3, 12) if rank == 4 else (2, 5, 12)
    leaf = torch.randn(shape, requires_grad=True)
    cos, sin = torch.randn(5, 4), torch.randn(5, 4)
    expected = rope_eager.inplace_rope(leaf.clone(), cos, sin, interleaved=True, inverse=inverse)
    actual = inplace_rope(leaf.clone(), cos, sin, interleaved=True, inverse=inverse, inplace=True)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad((actual + leaf).sum(), leaf)[0],
        torch.autograd.grad((expected + leaf).sum(), leaf)[0],
    )
    assert len(calls) == 2


@pytest.mark.parametrize("rotary_available", [False, True])
def test_partial_rope_missing_triton_preserves_fp32_fallback(monkeypatch, rotary_available):
    monkeypatch.setitem(registry._BACKEND_REGISTRY["partial_rope"], "triton", {"cpu": rope_triton.partial_rope})
    registry.set_ops_backend_config({"partial_rope": "triton"})

    def missing_kernel(*args, **kwargs):
        raise ModuleNotFoundError("Optional rotary kernel unavailable")

    monkeypatch.setattr(rope_triton, "_get_inplace_rope", missing_kernel)
    monkeypatch.setattr(rope_ascendc, "rope", rope_eager.rope if rotary_available else missing_kernel)
    leaf = torch.linspace(-2, 2, 320).reshape(2, 5, 2, 16).to(torch.bfloat16).requires_grad_()
    angles = torch.arange(20, dtype=torch.float32).reshape(5, 4) * 0.12345
    cos, sin = angles.cos(), angles.sin()
    expected = rope_eager.partial_rope(leaf.clone(), cos, sin, inverse=True)
    actual = partial_rope(leaf.clone(), cos, sin, inverse=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), leaf)[0],
        torch.autograd.grad(expected.sum(), leaf)[0],
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("layout", ["unbatched", "bsnd", "tnd"])
def test_vision_cached_backend_keeps_dtype_and_capacity_fallback(monkeypatch, layout):
    adapter = vision_flash_attention_ascendc
    eager = vision_flash_attention_eager.vision_flash_attention
    monkeypatch.setitem(
        registry._BACKEND_REGISTRY["vision_flash_attention"], "ascendc", {"cpu": adapter.vision_flash_attention}
    )
    registry.set_ops_backend_config({"vision_flash_attention": "ascendc"})
    validate = adapter._validate_kernel_input
    monkeypatch.setattr(
        adapter,
        "_validate_kernel_input",
        lambda tensor: validate(SimpleNamespace(device=SimpleNamespace(type="npu"), shape=tensor.shape)),
    )
    calls = []
    ends = (2, 5) if layout == "tnd" else None

    def native_attention(query, key, value, heads, **kwargs):
        calls.append((query.shape[-1], kwargs["input_layout"], heads, kwargs["actual_seq_qlen"]))
        return (eager(query, key, value, sequence_ends=kwargs["actual_seq_qlen"]),)

    monkeypatch.setattr(adapter, "_get_fusion_attention", lambda: native_attention)
    for width, dtype in (
        (512, torch.bfloat16),
        (4, torch.float32),
        (4, torch.float16),
        (513, torch.bfloat16),
        (512, torch.bfloat16),
    ):
        shape = (1, 5, 2, width) if layout == "bsnd" else (5, 2, width)
        tensors = [torch.randn(shape, dtype=dtype, requires_grad=True) for _ in range(3)]
        actual = vision_flash_attention(*tensors, sequence_ends=ends)
        expected = eager(*tensors, sequence_ends=ends)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        gradient = torch.randn_like(actual)
        for result, reference in zip(
            torch.autograd.grad(actual, tensors, gradient),
            torch.autograd.grad(expected, tensors, gradient),
        ):
            torch.testing.assert_close(result, reference, rtol=0, atol=0)
    assert calls == [(512, "TND" if layout == "tnd" else "BSND", 2, ends)] * 2
