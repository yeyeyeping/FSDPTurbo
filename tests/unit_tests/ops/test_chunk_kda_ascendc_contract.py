# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
# Copyright c) 2026 Tianjin University Ltd.
"""CPU contract checks for the public AscendC KDA adapter, without NPU kernels."""

import importlib.util
import math
import sys
import types
from pathlib import Path
from unittest import mock

import pytest
import torch


@pytest.fixture(name="fused_adapter")
def build_fused_adapter(monkeypatch):
    calls = []

    def forward(
        q,
        k,
        v,
        g,
        beta,
        scale,
        chunk_size=64,
        *,
        layout="BSND",
        initial_state=None,
        output_final_state=False,
        cu_seqlens=None,
        chunk_indices=None,
        safe_gate=False,
        lower_bound=None,
        use_gate_in_kernel=False,
        A_log=None,
        dt_bias=None,
        disable_recompute=False,
        return_intermediate_states=False,
        state_v_first=False,
        epsilon=1e-6,
        use_qk_l2norm_in_kernel=False,
        use_beta_sigmoid_in_kernel=False,
        allow_neg_eigval=False,
        use_exp2=True,
        q_hat_out=None,
        k_hat_out=None,
        q_rstd_out=None,
        k_rstd_out=None,
        beta_eff_out=None,
    ):
        calls.append(("forward", use_beta_sigmoid_in_kernel, disable_recompute))
        assert chunk_size == 64 and layout == "BSND"
        assert initial_state is None and not output_final_state
        assert safe_gate and use_gate_in_kernel and use_exp2 and not state_v_first
        assert lower_bound == -5.0
        normalized = []
        for tensor, hat, inverse in ((q, q_hat_out, q_rstd_out), (k, k_hat_out, k_rstd_out)):
            if use_qk_l2norm_in_kernel:
                rstd = torch.rsqrt(tensor.float().square().sum(-1) + epsilon)
                unit = (tensor.float() * rstd[..., None]).to(tensor.dtype)
                hat.copy_(unit.transpose(1, 2))
                inverse.copy_(rstd.transpose(1, 2))
                normalized.append(unit)
            else:
                assert hat is None and inverse is None
                normalized.append(tensor)
        effective = beta
        if use_beta_sigmoid_in_kernel:
            effective = beta.float().sigmoid() * (2 if allow_neg_eigval else 1)
            beta_eff_out.copy_(effective.transpose(1, 2))
        else:
            assert beta_eff_out is None and not allow_neg_eigval
        output = normalized[0] + normalized[1] + v + g.to(v.dtype) / 4 + effective[..., None].to(v.dtype) / 128
        head = q.transpose(1, 2).contiguous()
        batch, heads, tokens, dim = head.shape
        chunks = (
            math.ceil(tokens / 64)
            if cu_seqlens is None
            else sum(math.ceil((end - start) / 64) for start, end in zip(cu_seqlens[:-1], cu_seqlens[1:]))
        )
        state = q.new_zeros(batch, chunks, heads, dim, dim)
        aqk = q.new_zeros(batch, heads, tokens, 64)
        saved = (head.float(), head, head, head, head, state) if disable_recompute else (None,) * 6
        gk, w, qg, kg, v_new, h = saved
        if return_intermediate_states:
            h = state
        return output, None, gk, aqk, aqk, w, None, qg, kg, v_new, h, None

    def backward(
        q,
        k,
        v,
        beta,
        gk,
        Aqk,
        Akk,
        w,
        qg,
        kg,
        v_new,
        h,
        d_o,
        scale,
        *,
        raw_g=None,
        A_log=None,
        dt_bias=None,
        initial_state=None,
        dht=None,
        cu_seqlens=None,
        chunk_indices=None,
        chunk_size=64,
        safe_gate=True,
        lower_bound=-5.0,
        use_gate_in_kernel=True,
        disable_recompute=True,
        use_exp2=True,
        state_v_first=False,
        implementation="auto",
        q_rstd=None,
        k_rstd=None,
        layout="BNSD",
        use_beta_sigmoid_in_kernel=False,
        allow_neg_eigval=False,
        beta_eff=None,
    ):
        calls.append(("backward", use_beta_sigmoid_in_kernel, disable_recompute))
        packed = cu_seqlens is not None
        head_layout = layout in ("NTD", "BNSD")
        assert layout in (("TND", "NTD") if packed else ("BSND", "BNSD"))
        assert implementation == ("optimized" if head_layout else "auto") and chunk_size == 64
        assert safe_gate and use_gate_in_kernel and lower_bound == -5.0
        token_value = (v.transpose(0, 1) if packed else v.transpose(1, 2)) if head_layout else v
        assert d_o.shape == raw_g.shape == token_value.shape
        assert beta.shape == token_value.shape[:-1]
        head_shape = token_value.transpose(0, 1).shape if packed else token_value.transpose(1, 2).shape
        assert q.shape == k.shape == (head_shape if q_rstd is not None else v.shape)
        assert Aqk.shape == Akk.shape == (*head_shape[:-1], 64)
        caches = (gk, w, qg, kg, v_new, h)
        if disable_recompute:
            assert all(tensor is not None for tensor in caches)
            assert all(tensor.shape == head_shape for tensor in caches[:-1])
        else:
            assert all(tensor is None for tensor in caches)
        gradients = []
        for tensor, rstd in ((q, q_rstd), (k, k_rstd)):
            if rstd is not None:
                assert rstd.shape == head_shape[:-1] and rstd.dtype == torch.float32
                unit = tensor.transpose(0, 1) if packed else tensor.transpose(1, 2)
                inverse = rstd.transpose(0, 1) if packed else rstd.transpose(1, 2)
                gradient = inverse[..., None] * (
                    d_o.float() - unit.float() * (unit.float() * d_o).sum(-1, keepdim=True)
                )
                gradient = gradient.to(v.dtype)
                gradients.append(
                    (gradient.transpose(0, 1) if packed else gradient.transpose(1, 2)).contiguous()
                    if head_layout
                    else gradient
                )
            else:
                gradients.append(
                    (d_o.transpose(0, 1) if packed else d_o.transpose(1, 2)).contiguous()
                    if head_layout
                    else d_o.clone()
                )
        db = d_o.float().sum(-1) / 128
        if use_beta_sigmoid_in_kernel:
            assert beta_eff.dtype == torch.float32 and beta_eff.shape == head_shape[:-1]
            effective = beta_eff.transpose(0, 1) if packed else beta_eff.transpose(1, 2)
            multiplier = 2 if allow_neg_eigval else 1
            probability = effective / multiplier
            db = db * multiplier * probability * (1 - probability)
        else:
            assert beta_eff is None and not allow_neg_eigval
        return (
            *gradients,
            (d_o.transpose(0, 1) if packed else d_o.transpose(1, 2)).contiguous() if head_layout else d_o.clone(),
            db.to(beta.dtype),
            (d_o.float() / 4).to(raw_g.dtype),
            None,
            torch.zeros_like(A_log),
            None if dt_bias is None else torch.zeros_like(dt_bias),
        )

    native = types.ModuleType("fla_npu.ops.ascendc")
    native.chunk_kda_fwd, native.chunk_kda_bwd = forward, backward
    path = Path(__file__).resolve().parents[3] / "fsdp_turbo/ops/kda/chunk_kda_ascendc.py"
    spec = importlib.util.spec_from_file_location("_kda_fused_contract", path)
    adapter = importlib.util.module_from_spec(spec)
    triton = types.SimpleNamespace(
        chunk_kda_fwd=mock.Mock(side_effect=AssertionError("Unexpected Triton forward")),
        chunk_kda_bwd=mock.Mock(side_effect=AssertionError("Unexpected Triton backward")),
        l2norm_fwd=mock.Mock(side_effect=AssertionError("Unexpected external normalization")),
        l2norm_bwd=mock.Mock(side_effect=AssertionError("Unexpected external normalization backward")),
        prepare_chunk_indices=mock.Mock(side_effect=AssertionError("Unexpected Triton metadata")),
        autocast_custom_fwd=lambda function: function,
        autocast_custom_bwd=lambda function: function,
        input_guard=lambda function: function,
    )
    with monkeypatch.context() as modules:
        modules.setitem(
            sys.modules,
            "fsdp_turbo.ops.registry",
            types.SimpleNamespace(
                register_op=lambda *args, **kwargs: lambda function: function,
            ),
        )
        modules.setitem(sys.modules, "fla_npu.ops.ascendc", native)
        modules.setitem(sys.modules, "triton_ascend_kernels.attention.fla.kda.chunk", triton)
        spec.loader.exec_module(adapter)
    return adapter, calls


@pytest.mark.parametrize("platform", ["a2a3", "a5"])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("disable_recompute", [False, True])
@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("sigmoid,negative", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("scalar_dtype", [torch.float32, torch.bfloat16])
def test_fused_layout_caches_and_gradients(
    fused_adapter, platform, packed, disable_recompute, normalize, sigmoid, negative, scalar_dtype
):
    adapter, calls = fused_adapter
    shape = (1 if packed else 2, 7, 8, 128)
    q, k, v = [torch.randn(shape, dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
    gate = torch.randn(shape, dtype=scalar_dtype, requires_grad=True)
    beta = torch.randn(shape[:-1], dtype=scalar_dtype, requires_grad=True)
    a_log = torch.zeros(shape[2], requires_grad=True)
    bias = torch.zeros(shape[2] * shape[3], requires_grad=True)
    with mock.patch.object(adapter, "_ascend_platform", return_value=platform):
        output, final = adapter.chunk_kda_ascendc(
            q,
            k,
            v,
            gate,
            beta,
            A_log=a_log,
            dt_bias=bias,
            safe_gate=True,
            lower_bound=-5.0,
            use_gate_in_kernel=True,
            use_qk_l2norm_in_kernel=normalize,
            use_beta_sigmoid_in_kernel=sigmoid,
            allow_neg_eigval=negative,
            disable_recompute=disable_recompute,
            cu_seqlens=torch.tensor([0, 3, 3, 7]) if packed else None,
            output_final_state=True,
            transpose_state_layout=True,
        )
        output.float().sum().backward()
    assert final is None
    assert calls == [
        ("forward", sigmoid and platform == "a2a3", disable_recompute),
        ("backward", sigmoid and platform == "a2a3", disable_recompute),
    ]
    probability = beta.float().sigmoid()
    expected_beta = (
        ((2 if negative else 1) * probability * (1 - probability)).to(beta.dtype) if sigmoid else torch.ones_like(beta)
    )
    torch.testing.assert_close(beta.grad, expected_beta)
    torch.testing.assert_close(v.grad, torch.ones_like(v))
    torch.testing.assert_close(gate.grad, torch.full_like(gate, 0.25))
    for tensor in (q, k):
        assert tensor.grad.shape == shape and torch.isfinite(tensor.grad).all()
        if normalize:
            inverse = torch.rsqrt(tensor.float().square().sum(-1) + 1e-6)
            unit = (tensor.float() * inverse[..., None]).to(tensor.dtype).float()
            expected = inverse[..., None] * (1 - unit * unit.sum(-1, keepdim=True))
            torch.testing.assert_close(tensor.grad, expected.to(tensor.dtype))
        else:
            torch.testing.assert_close(tensor.grad, torch.ones_like(tensor))
    torch.testing.assert_close(a_log.grad, torch.zeros_like(a_log))
    torch.testing.assert_close(bias.grad, torch.zeros_like(bias))


def test_inference_states_with_cpu_metadata(fused_adapter):
    adapter, calls = fused_adapter
    q = torch.randn(1, 7, 8, 128, dtype=torch.bfloat16)
    with mock.patch.object(adapter, "_ascend_platform", return_value="a2a3"), torch.inference_mode():
        output, final, states = adapter.chunk_kda_ascendc(
            q,
            q,
            q,
            q,
            q[..., 0],
            safe_gate=True,
            lower_bound=-5,
            use_gate_in_kernel=True,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            A_log=torch.zeros(8),
            return_intermediate_states=True,
            disable_recompute=False,
            cu_seqlens_cpu=torch.tensor([0, 3, 3, 7]),
        )
    assert output.shape == q.shape and final is None
    assert states.shape == (1, 2, 8, 128, 128)
    assert calls == [("forward", True, False)]


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("disable_recompute", [False, True])
def test_pre_layout_wheel_keeps_legacy_path(fused_adapter, monkeypatch, packed, disable_recompute):
    adapter, calls = fused_adapter
    shape = (1, 7, 8, 128)
    q, k, v = [torch.randn(shape, dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
    gate = torch.randn(shape, requires_grad=True)
    beta = torch.randn(shape[:-1], requires_grad=True)
    head = q.transpose(1, 2).contiguous()
    state = q.new_zeros(1, 2 if packed else 1, 8, 128, 128)
    chunk = q.new_zeros(1, 8, 7, 64)

    def old_forward(query, key, value, gate, effective, *args, **kwargs):
        assert "q_hat_out" not in kwargs and "use_beta_sigmoid_in_kernel" not in kwargs
        torch.testing.assert_close(effective, beta.sigmoid())
        return query + key + value, None, head.float(), chunk, chunk, head, None, head, head, head, state, None

    def old_backward(
        q,
        k,
        v,
        beta,
        gk,
        Aqk,
        Akk,
        w,
        qg,
        kg,
        v_new,
        h,
        d_o,
        scale,
        *,
        raw_g=None,
        A_log=None,
        dt_bias=None,
        initial_state=None,
        dht=None,
        cu_seqlens=None,
        chunk_indices=None,
        chunk_size=64,
        safe_gate=True,
        lower_bound=-5,
        use_gate_in_kernel=True,
        disable_recompute=True,
        use_exp2=True,
        state_v_first=False,
    ):
        expected = (8, 7, 128) if packed else (1, 8, 7, 128)
        assert q.shape == k.shape == v.shape == raw_g.shape == d_o.shape == expected
        assert beta.shape == expected[:-1]
        assert disable_recompute
        calls.append(("legacy backward",))
        return (
            torch.ones_like(q),
            torch.ones_like(k),
            torch.ones_like(v),
            torch.ones_like(beta),
            torch.ones_like(raw_g),
            None,
            torch.zeros_like(A_log),
            None,
        )

    monkeypatch.setattr(adapter, "ascendc_chunk_kda_fwd", old_forward)
    monkeypatch.setattr(adapter, "ascendc_chunk_kda_bwd", old_backward)
    monkeypatch.setattr(adapter, "_ascend_platform", lambda device: "a2a3")
    monkeypatch.setattr(adapter, "l2norm_fwd", mock.Mock(side_effect=lambda x: (x, torch.ones_like(x[..., 0]))))
    monkeypatch.setattr(adapter, "l2norm_bwd", mock.Mock(side_effect=lambda x, rstd, gradient: gradient))
    recompute = mock.Mock(return_value=(head.float(), head, head, head, head, state))
    monkeypatch.setattr(adapter, "_a2a3_recompute", recompute)
    output, _ = adapter.chunk_kda_ascendc(
        q,
        k,
        v,
        gate,
        beta,
        safe_gate=True,
        lower_bound=-5,
        use_gate_in_kernel=True,
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        A_log=torch.zeros(8),
        disable_recompute=disable_recompute,
        cu_seqlens=torch.tensor([0, 3, 7]) if packed else None,
    )
    output.float().sum().backward()
    assert calls == [("legacy backward",)]
    assert recompute.call_count == int(not disable_recompute)
    assert adapter.l2norm_fwd.call_count == adapter.l2norm_bwd.call_count == 2
    torch.testing.assert_close(beta.grad, beta.sigmoid() * (1 - beta.sigmoid()))
    for value in (q, k, v, gate):
        torch.testing.assert_close(value.grad, torch.ones_like(value))


def test_chunk32_keeps_triton_forward_and_backward(fused_adapter, monkeypatch):
    adapter, calls = fused_adapter
    q, k, v, gate = [torch.randn(1, 5, 2, 4, requires_grad=True) for _ in range(4)]
    beta = torch.randn(1, 5, 2, requires_grad=True)
    forward = mock.Mock(return_value=(q + k + v, None, gate, gate, gate, gate, gate, gate, gate, gate, gate, None))
    backward = mock.Mock(
        return_value=(
            torch.ones_like(q),
            torch.ones_like(k),
            torch.ones_like(v),
            torch.ones_like(beta),
            torch.ones_like(gate),
            None,
            None,
            None,
        )
    )
    monkeypatch.setattr(adapter, "chunk_kda_fwd", forward)
    monkeypatch.setattr(adapter, "triton_chunk_kda_bwd", backward)
    output, _ = adapter.chunk_kda_ascendc(q, k, v, gate, beta, chunk_size=32)
    output.sum().backward()
    assert forward.call_args.kwargs["chunk_size"] == backward.call_args.kwargs["chunk_size"] == 32
    assert calls == []
    for value in (q, k, v, gate, beta):
        torch.testing.assert_close(value.grad, torch.ones_like(value))


def test_cp_context_keeps_existing_forwarding(fused_adapter, monkeypatch):
    adapter, calls = fused_adapter
    adapter.__package__ = "_kda_cp_contract"
    package = types.ModuleType(adapter.__package__)
    package.__path__ = []
    forward = mock.Mock(return_value=("cp output", None))
    monkeypatch.setitem(sys.modules, adapter.__package__, package)
    monkeypatch.setitem(
        sys.modules, adapter.__package__ + ".chunk_kda_triton", types.SimpleNamespace(chunk_kda_triton=forward)
    )
    context = object()
    inputs = tuple(object() for _ in range(5))
    result = adapter.chunk_kda_ascendc(*inputs, cp_context=context, chunk_size=32, disable_recompute=False)
    assert result == ("cp output", None) and calls == []
    assert forward.call_args.args == inputs
    assert forward.call_args.kwargs["cp_context"] is context
    assert forward.call_args.kwargs["chunk_size"] == 32
    assert forward.call_args.kwargs["disable_recompute"] is False
