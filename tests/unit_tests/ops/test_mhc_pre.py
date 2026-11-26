# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""CPU regression tests for the mHC pre AscendC adapter (GitCode PR 173).

The fused operator backward owns ``grad_h_pre`` and turns it into x/phi/alpha/bias
gradients. ``Block.forward`` feeds h_pre back as the next sublayer's ``pre_mix``,
so both a plain h_pre-only backward and the normal fused training path are covered.
These tests call the AscendC adapter directly on CPU, replacing the CANN
operators with an equivalent torch reference implementation.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from fsdp_turbo.ops.mhc import mhc_ascendc
from fsdp_turbo.ops.mhc.mhc_eager import _hc_split_sinkhorn

_HC_MULT = 4
_NUM_ITERS = 20
_HC_EPS = 1e-6
_NORM_EPS = 1e-6


def _reference_pre(x, phi, alpha, bias):
    """Unfused projection on CPU: the reference h_pre coefficient."""
    flat_x = x.flatten(2).float()
    inv_rms = torch.rsqrt(flat_x.square().mean(dim=-1, keepdim=True) + _NORM_EPS)
    mixes = F.linear(flat_x, phi.float()) * inv_rms
    pre, _, _ = _hc_split_sinkhorn(
        mixes,
        alpha.float(),
        bias.float(),
        hc_mult=_HC_MULT,
        sinkhorn_iters=_NUM_ITERS,
        eps=_HC_EPS,
    )
    return pre


def _reference_collapse(x, premix):
    """`Block.hc_pre` on CPU: collapse the hc copies with the given premix weights."""
    return torch.sum(premix.float().unsqueeze(-1) * x.float(), dim=2).to(x.dtype)


class _CpuMhcOps:
    """Torch stand-in for the CANN premix forward/backward operator pair."""

    def __init__(self):
        self._config = None
        self.grad_h_pre = None

    @staticmethod
    def _forward_math(x, phi, alpha, bias, premix, hc_mult, num_iters, hc_eps, norm_eps):
        hc = hc_mult
        flat_x = x.flatten(-2).float()
        inv_rms = torch.rsqrt(flat_x.square().mean(dim=-1, keepdim=True) + norm_eps)
        mixes = F.linear(flat_x, phi.float()) * inv_rms
        pre_w, post_w, comb_w = mixes.split([hc, hc, hc * hc], dim=-1)
        pre_b, post_b, comb_b = bias.float().split([hc, hc, hc * hc])
        pre_scale, post_scale, comb_scale = alpha.float().unbind(0)
        h_pre = torch.sigmoid(pre_w * pre_scale + pre_b) + hc_eps
        h_post = 2 * torch.sigmoid(post_w * post_scale + post_b)
        comb_logits = comb_w.view(*comb_w.shape[:-1], hc, hc) * comb_scale + comb_b.view(hc, hc)
        comb = torch.softmax(comb_logits, dim=-1) + hc_eps
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
        for _ in range(num_iters - 1):
            comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_eps)
            comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
        h_in = _reference_collapse(x, h_pre if premix is None else premix)
        return h_in, h_post, comb.flatten(-2), h_pre

    def pre(self, x, phi, alpha, bias, premix, hc_mult, num_iters, hc_eps, norm_eps, is_training):
        self._config = (hc_mult, num_iters, hc_eps, norm_eps)
        h_in, h_post, h_res, h_pre = self._forward_math(
            x, phi, alpha, bias, premix, hc_mult, num_iters, hc_eps, norm_eps
        )
        flat_x = x.flatten(-2).float()
        inv_rms = torch.rsqrt(flat_x.square().mean(dim=-1, keepdim=True) + norm_eps)
        return h_in, h_post, h_res, h_pre, flat_x, inv_rms, flat_x.sum(-1), flat_x.square().sum(-1)

    def pre_backward(
        self,
        grad_h_in,
        grad_h_post,
        grad_h_res,
        x,
        phi,
        alpha,
        bias,
        h_pre,
        hc_before_norm,
        inv_rms,
        sum_out,
        norm_out,
        premix,
        grad_h_pre,
        hc_eps,
    ):
        self.grad_h_pre = grad_h_pre
        hc_mult, num_iters, _, norm_eps = self._config
        with torch.enable_grad():
            inputs = [tensor.detach().clone().requires_grad_(True) for tensor in (x, phi, alpha, bias, premix)]
            h_in, h_post, h_res, h_pre_out = self._forward_math(*inputs, hc_mult, num_iters, hc_eps, norm_eps)
            return torch.autograd.grad(
                (h_in, h_post, h_res, h_pre_out),
                tuple(inputs),
                grad_outputs=(grad_h_in, grad_h_post, grad_h_res.flatten(-2), grad_h_pre),
            )


@pytest.fixture(name="cpu_mhc_ops")
def fixture_cpu_mhc_ops(monkeypatch):
    """Swap the CANN operators and the NPU-only input validation for CPU stand-ins."""
    ops = _CpuMhcOps()
    monkeypatch.setattr(mhc_ascendc, "_get_mhc_ops", lambda name: (ops.pre, ops.pre_backward))
    monkeypatch.setattr(mhc_ascendc, "_validate_pre_inputs", lambda *args, **kwargs: None)
    return ops


def _make_inputs(seed, batch=2, seq=3, head_dim=8):
    generator = torch.Generator().manual_seed(seed)
    mix_dim = _HC_MULT * _HC_MULT + 2 * _HC_MULT
    return (
        torch.randn(batch, seq, _HC_MULT, head_dim, generator=generator),
        torch.randn(mix_dim, _HC_MULT * head_dim, generator=generator),
        torch.randn(3, generator=generator),
        torch.randn(mix_dim, generator=generator),
        torch.randn(batch, seq, _HC_MULT, generator=generator),
    )


def _clone_with_grad(tensors):
    return [tensor.detach().clone().requires_grad_(True) for tensor in tensors]


def _fused_pre(inputs, tile_size=2048):
    return mhc_ascendc.mhc_pre_sinkhorn_premix(
        *inputs,
        sequence_tile_size=tile_size,
        hc_mult=_HC_MULT,
        num_iters=_NUM_ITERS,
        hc_eps=_HC_EPS,
        norm_eps=_NORM_EPS,
    )


def _assert_gradient_matches_reference(name, fused_grad, reference_grad):
    assert fused_grad is not None, f"{name} received no gradient"
    reference_norm = reference_grad.norm()
    relative_error = (fused_grad - reference_grad).norm() / reference_norm
    # A doubled operator + eager path gives relative_error ~= 1.0; a correct single path stays near fp32 noise.
    assert relative_error < 1e-5, (
        f"{name} gradient differs from the unfused reference (relative error {relative_error:.3e}); "
        "the h_pre gradient is being back-propagated more than once"
    )


def test_mhc_pre_ascendc_h_pre_gradient_is_not_counted_twice(cpu_mhc_ops):
    x, phi, alpha, bias, premix = _make_inputs(seed=0)

    fused_inputs = _clone_with_grad((x, phi, alpha, bias, premix))
    *_, h_pre = _fused_pre(fused_inputs)
    h_pre.sum().backward()
    assert cpu_mhc_ops.grad_h_pre is not None
    torch.testing.assert_close(cpu_mhc_ops.grad_h_pre, torch.ones_like(h_pre))

    reference_inputs = _clone_with_grad((x, phi, alpha, bias, premix))
    _reference_pre(*reference_inputs[:4]).sum().backward()

    for name, fused_tensor, reference_tensor in zip(
        ("x", "phi", "alpha", "bias"), fused_inputs[:4], reference_inputs[:4]
    ):
        _assert_gradient_matches_reference(name, fused_tensor.grad, reference_tensor.grad)


def test_mhc_pre_ascendc_no_grad_matches_grad_forward(cpu_mhc_ops):
    x, phi, alpha, bias, premix = _make_inputs(seed=1)

    with torch.no_grad():
        *_, h_pre_no_grad = _fused_pre((x, phi, alpha, bias, premix))

    fused_inputs = _clone_with_grad((x, phi, alpha, bias, premix))
    *_, h_pre_grad_mode = _fused_pre(fused_inputs)

    assert torch.equal(h_pre_no_grad, h_pre_grad_mode)
    torch.testing.assert_close(h_pre_no_grad, _reference_pre(x, phi, alpha, bias), rtol=1e-6, atol=1e-7)


def test_mhc_pre_ascendc_cross_layer_gradient_is_not_counted_twice(cpu_mhc_ops):
    """`Block.forward` hands this sublayer's h_pre to the next one as its `pre_mix`."""
    fused_first = _clone_with_grad(_make_inputs(seed=2))
    second_phi, second_alpha, second_bias = _clone_with_grad(_make_inputs(seed=3)[1:4])

    h_in_first, _, _, h_pre_first = _fused_pre(fused_first)
    next_stream = h_in_first.unsqueeze(-2).expand(-1, -1, _HC_MULT, -1)
    h_in_second, _, _, _ = _fused_pre([next_stream, second_phi, second_alpha, second_bias, h_pre_first])
    h_in_second.sum().backward()

    reference_first = _clone_with_grad(_make_inputs(seed=2))
    reference_h_in_first = _reference_collapse(reference_first[0], reference_first[4])
    reference_next_stream = reference_h_in_first.unsqueeze(-2).expand(-1, -1, _HC_MULT, -1)
    reference_pre_first = _reference_pre(*reference_first[:4])
    _reference_collapse(reference_next_stream, reference_pre_first).sum().backward()

    for name, fused_tensor, reference_tensor in zip(
        ("x", "phi", "alpha", "bias", "premix"), fused_first, reference_first
    ):
        _assert_gradient_matches_reference(name, fused_tensor.grad, reference_tensor.grad)


def test_mhc_pre_ascendc_tiled_matches_full_forward_and_backward(cpu_mhc_ops):
    inputs = _make_inputs(seed=4, batch=2, seq=5)
    full_inputs = _clone_with_grad(inputs)
    full_outputs = _fused_pre(full_inputs, tile_size=0)
    upstream = tuple(torch.ones_like(output) * (index + 1) for index, output in enumerate(full_outputs))
    full_gradients = torch.autograd.grad(full_outputs, full_inputs, grad_outputs=upstream)

    tiled_inputs = _clone_with_grad(inputs)
    tiled_outputs = _fused_pre(tiled_inputs, tile_size=2)
    tiled_gradients = torch.autograd.grad(tiled_outputs, tiled_inputs, grad_outputs=upstream)

    for actual, expected in zip(tiled_outputs, full_outputs, strict=True):
        torch.testing.assert_close(actual, expected)
    for actual, expected in zip(tiled_gradients, full_gradients, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_mhc_pre_ascendc_tiled_supports_outer_recompute(cpu_mhc_ops):
    inputs = _clone_with_grad(_make_inputs(seed=5, batch=1, seq=5))
    h_pre = checkpoint(lambda *tensors: _fused_pre(tensors, tile_size=2)[-1], *inputs, use_reentrant=False)
    h_pre.sum().backward()

    reference_inputs = _clone_with_grad(_make_inputs(seed=5, batch=1, seq=5))
    _reference_pre(*reference_inputs[:4]).sum().backward()
    for actual, expected in zip(inputs[:4], reference_inputs[:4], strict=True):
        torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-5, atol=1e-5)


class _CpuSinkhornOps:
    """Stand-in for the standard CANN current-pre forward/backward schemas."""

    def __init__(self):
        self._config = None
        self.grad_h_in = None

    def pre(self, x, phi, alpha, bias, hc_mult, num_iters, hc_eps, norm_eps, is_training):
        assert is_training
        self._config = (hc_mult, num_iters, hc_eps, norm_eps)
        h_in, h_post, h_res, h_pre = _CpuMhcOps._forward_math(
            x, phi, alpha, bias, None, hc_mult, num_iters, hc_eps, norm_eps
        )
        flat_x = x.flatten(-2).float()
        inv_rms = torch.rsqrt(flat_x.square().mean(dim=-1, keepdim=True) + norm_eps)
        return h_in, h_post, h_res, h_pre, flat_x, inv_rms, flat_x.sum(-1), flat_x.square().sum(-1)

    def pre_backward(
        self,
        grad_h_in,
        grad_h_post,
        grad_h_res,
        x,
        phi,
        alpha,
        bias,
        h_pre,
        hc_before_norm,
        inv_rms,
        sum_out,
        norm_out,
        hc_eps,
    ):
        self.grad_h_in = grad_h_in
        hc_mult, num_iters, _, norm_eps = self._config
        with torch.enable_grad():
            inputs = [tensor.detach().clone().requires_grad_(True) for tensor in (x, phi, alpha, bias)]
            outputs = _CpuMhcOps._forward_math(*inputs, None, hc_mult, num_iters, hc_eps, norm_eps)[:3]
            return torch.autograd.grad(outputs, inputs, (grad_h_in, grad_h_post, grad_h_res.flatten(-2)))


@pytest.fixture(name="cpu_sinkhorn_ops")
def fixture_cpu_sinkhorn_ops(monkeypatch):
    ops = _CpuSinkhornOps()

    def get_ops(name):
        assert name == "mhc_pre_sinkhorn"
        return ops.pre, ops.pre_backward

    monkeypatch.setattr(mhc_ascendc, "_get_mhc_ops", get_ops)
    monkeypatch.setattr(mhc_ascendc, "_validate_pre_inputs", lambda *args, **kwargs: None)
    return ops


@pytest.mark.parametrize("tile_size", [0, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_v4_current_pre_collapse_backpropagates_through_native_adapter(cpu_sinkhorn_ops, monkeypatch, tile_size, dtype):
    """V4 uses the standard pre operator's collapsed output and native backward."""
    from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
    from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4HyperConnection

    from fsdp_turbo.models.deepseek.deepseek_v4 import modeling

    def native_pre(*args, **kwargs):
        assert len(args) == 4
        return mhc_ascendc.mhc_pre_sinkhorn(*args, sequence_tile_size=tile_size, **kwargs)

    monkeypatch.setattr(modeling, "mhc_pre_sinkhorn", native_pre)
    torch.manual_seed(9)
    config = DeepseekV4Config(hidden_size=8, hc_mult=4, hc_sinkhorn_iters=20)
    reference = DeepseekV4HyperConnection(config).to(dtype)
    for parameter in reference.parameters():
        torch.nn.init.uniform_(parameter, -0.5, 0.5)
    fused = modeling.DeepseekV4HyperConnection(config).to(dtype)
    fused.load_state_dict(reference.state_dict())
    inputs = torch.randn(1, 5, 4, 8, dtype=dtype, requires_grad=True)
    reference_inputs = inputs.detach().clone().requires_grad_()
    actual = fused(inputs)
    expected = reference(reference_inputs)
    with torch.no_grad():
        inference_outputs = fused(inputs)
    for output, inference_output in zip(actual, inference_outputs, strict=True):
        torch.testing.assert_close(output, inference_output, rtol=0, atol=0)
    upstream = tuple(torch.randn_like(output) for output in actual)
    actual_gradients = torch.autograd.grad(actual, (inputs, *fused.parameters()), upstream)
    expected_gradients = torch.autograd.grad(expected, (reference_inputs, *reference.parameters()), upstream)
    assert cpu_sinkhorn_ops.grad_h_in is not None and cpu_sinkhorn_ops.grad_h_in.norm() > 0
    tolerance = 1e-2 if dtype == torch.bfloat16 else 2e-5
    for output, reference_output in zip(actual, expected, strict=True):
        torch.testing.assert_close(output, reference_output, rtol=2e-5, atol=2e-6)
    for gradient, reference_gradient in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(gradient, reference_gradient, rtol=tolerance, atol=tolerance * 0.1)


@pytest.mark.parametrize("output_index", [0, 1, 2])
@pytest.mark.parametrize("tile_size", [0, 2])
def test_standard_pre_unused_outputs_and_outer_recompute(cpu_sinkhorn_ops, output_index, tile_size):
    inputs = _clone_with_grad(_make_inputs(seed=13, batch=1, seq=5)[:4])
    output = checkpoint(
        lambda *tensors: mhc_ascendc.mhc_pre_sinkhorn(*tensors, sequence_tile_size=tile_size)[output_index],
        *inputs,
        use_reentrant=False,
    )
    upstream = torch.randn_like(output)
    actual = torch.autograd.grad(output, inputs, upstream)
    reference_inputs = _clone_with_grad(_make_inputs(seed=13, batch=1, seq=5)[:4])
    from fsdp_turbo.ops.mhc.mhc_eager import mhc_pre_sinkhorn

    expected_output = mhc_pre_sinkhorn(*reference_inputs)[output_index]
    expected = torch.autograd.grad(expected_output, reference_inputs, upstream)
    torch.testing.assert_close(output, expected_output)
    for gradient, reference_gradient in zip(actual, expected, strict=True):
        torch.testing.assert_close(gradient, reference_gradient, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("operator_name", ["mhc_pre_sinkhorn", "mhc_pre_sinkhorn_premix", "mhc_post"])
def test_native_loader_resolves_only_requested_operator_pair(monkeypatch, operator_name):
    forward, backward = object(), object()
    names = (operator_name, f"{operator_name}_backward")
    namespace = SimpleNamespace(**{name: SimpleNamespace(default=op) for name, op in zip(names, (forward, backward))})
    monkeypatch.setattr(torch.ops, "cann_ops_transformer", namespace)
    requested = []

    class Exports:
        def __getattr__(self, name):
            requested.append(name)
            if name not in names:
                raise AttributeError(name)
            return object()

    def import_package(name):
        if name == "cann_ops_transformer":
            return object()
        if name == "cann_ops_transformer.ops":
            return Exports()
        raise ImportError(name)

    monkeypatch.setattr(mhc_ascendc, "import_module", import_package)
    mhc_ascendc._get_mhc_ops.cache_clear()
    try:
        assert mhc_ascendc._get_mhc_ops(operator_name) == (forward, backward)
        assert requested == list(names)
    finally:
        mhc_ascendc._get_mhc_ops.cache_clear()
