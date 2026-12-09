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

"""Step5 operator registration and backend selection contracts."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace

import pytest
import torch

from fsdp_turbo.ops import registry
from fsdp_turbo.ops.config import OpsConfig
from fsdp_turbo.ops.block_sparse_attention import block_sparse_attention
from fsdp_turbo.ops.select_indexer_regions import select_indexer_regions


def _block_sparse_tnd(query, key, value, indices, counts, cu_q, cu_kv, scale, **kwargs):
    return block_sparse_attention(
        query,
        key,
        value,
        indices,
        scale,
        block_size=8,
        layout="TND",
        counts=counts,
        cu_seqlens=(cu_q, cu_kv),
        **kwargs,
    )


@pytest.fixture(name="isolated_registry")
def _isolate_registry_cache(monkeypatch):
    monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", OpsConfig())
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})


def test_indexer_cpu_input_skips_npu_binding(isolated_registry):
    registry.set_ops_backend_config(
        {"select_indexer_regions": "ascendc", "config": {"enable_fallback": ["select_indexer_regions"]}}
    )
    query = torch.ones(2, 1, 1, 2)
    weights = torch.ones(2, 1, 1)
    key_summary = torch.tensor([[1.0, 1.0], [2.0, 2.0], [4.0, 4.0]])
    selected = select_indexer_regions(query, weights, key_summary, query_start=4, region_size=2, topk=3)
    torch.testing.assert_close(selected, torch.tensor([[[0, 1, -1], [0, 1, -1]]], dtype=torch.int32))


@pytest.mark.parametrize("operator", ["block_sparse_attention_tnd", "select_indexer_regions"])
def test_native_region_python_extension_import_error_falls_back(monkeypatch, isolated_registry, operator):
    module_name = "block_sparse_attention" if operator == "block_sparse_attention_tnd" else operator
    backend_name = f"{module_name}_ascendc"
    implementation = import_module(f"fsdp_turbo.ops.{module_name}.{backend_name}")

    attempted = []

    def missing_extension(name):
        attempted.append(name)
        raise ImportError(f"Unable to load {name}")

    if operator == "block_sparse_attention_tnd":
        native = implementation.block_sparse_attention_tnd_ascendc
        implementation._load_tnd_bindings.cache_clear()
        implementation._load_cann_ops_transformer.cache_clear()
        monkeypatch.setattr(implementation, "importlib", SimpleNamespace(import_module=missing_extension))
        query = torch.ones(2, 64, 192, dtype=torch.bfloat16)
        key, value = torch.ones(2, 9, 4, 192, dtype=torch.bfloat16).unbind()
        indices = torch.zeros(4, 2, 513, dtype=torch.int32)
        counts = torch.ones(4, 2, dtype=torch.int32)
        call = partial(
            _block_sparse_tnd,
            query,
            key,
            value,
            indices,
            counts,
            torch.tensor([0, 2]),
            torch.tensor([0, 9]),
            192**-0.5,
        )
    else:
        native = implementation.select_indexer_regions_ascendc
        implementation._load_indexer_region_score.cache_clear()
        monkeypatch.setattr(implementation, "import_module", missing_extension)
        query = torch.ones(1, 1, 1, 1, dtype=torch.bfloat16)
        weights = torch.ones(1, 1, 1)
        key_summary = torch.tensor([[1.0], [2.0]])
        call = partial(select_indexer_regions, query, weights, key_summary, 4, 2, 1)

    monkeypatch.setitem(registry._BACKEND_REGISTRY[operator], "ascendc", {"cpu": native})
    registry.set_ops_backend_config({operator: "eager"})
    expected = call()
    registry.set_ops_backend_config({operator: "ascendc", "config": {"enable_fallback": [operator]}})
    torch.testing.assert_close(call(), expected)
    assert attempted == ["cann_ops_transformer"]


@pytest.mark.parametrize("scores", [(1.0, 1.001), (1.0, 1.0)])
def test_indexer_missing_native_preserves_eager_selection(monkeypatch, isolated_registry, scores):
    calls = []

    def missing_backend(*args):
        calls.append(args)
        raise ModuleNotFoundError("test native indexer binding")

    operator = "select_indexer_regions"
    monkeypatch.setitem(registry._BACKEND_REGISTRY[operator], "ascendc", {"cpu": missing_backend})
    registry.set_ops_backend_config({operator: "ascendc", "config": {"enable_fallback": [operator]}})
    query = torch.ones(1, 1, 1, 1, dtype=torch.bfloat16)
    weights = torch.ones(1, 1, 1)
    summaries = torch.tensor(scores).reshape(2, 1)
    args = (query, weights, summaries, 4, 2, 1)
    expected = summaries[:, 0].topk(1, sorted=False).indices.to(torch.int32).reshape(1, 1, 1)
    torch.testing.assert_close(select_indexer_regions(*args, force_eager=True), expected)
    assert not calls
    for _ in range(2):
        torch.testing.assert_close(select_indexer_regions(*args), expected)
    assert len(calls) == 1


def test_tnd_fallback_keeps_bnsd_native_backend_cached(monkeypatch, isolated_registry):
    name = "block_sparse_attention"
    calls = []

    def native_bnsd(query, *args, **kwargs):
        calls.append("BNSD")
        return query.transpose(1, 2).contiguous()

    def missing_tnd(*args, **kwargs):
        calls.append("TND")
        raise ModuleNotFoundError("test TND binding")

    monkeypatch.setitem(registry._BACKEND_REGISTRY[name], "ascendc", {"cpu": native_bnsd})
    monkeypatch.setitem(registry._BACKEND_REGISTRY["block_sparse_attention_tnd"], "ascendc", {"cpu": missing_tnd})
    registry.set_ops_backend_config(
        {
            name: "ascendc",
            "block_sparse_attention_tnd": "ascendc",
            "config": {"enable_fallback": ["block_sparse_attention_tnd"]},
        }
    )
    query = torch.ones(1, 2, 3, 4)
    key = value = torch.ones(1, 1, 3, 4)
    indices = torch.zeros(1, 3, 1, dtype=torch.int32)
    for _ in range(2):
        output, _ = _block_sparse_tnd(
            query[0].transpose(0, 1),
            key[0].transpose(0, 1),
            value[0].transpose(0, 1),
            indices,
            torch.ones(1, 3, dtype=torch.int32),
            torch.tensor([0, 3]),
            torch.tensor([0, 3]),
            0.5,
        )
        torch.testing.assert_close(output, torch.ones_like(output))
        bnsd_output = block_sparse_attention(query, key, value, indices, 0.5, 2, 1)
        torch.testing.assert_close(bnsd_output, query.transpose(1, 2))
    assert calls == ["TND", "BNSD", "BNSD"]


def test_gbsa_eager_packed_samples_and_backward_layout(isolated_registry):
    registry.set_ops_backend_config({"block_sparse_attention_tnd": "eager"})
    generator = torch.Generator().manual_seed(17)
    query = torch.randn((3, 2, 4), generator=generator).requires_grad_()
    key = torch.randn((19, 1, 4), generator=generator).requires_grad_()
    value = torch.randn((19, 1, 4), generator=generator).requires_grad_()
    cu_q, cu_kv = torch.tensor([0, 2, 3]), torch.tensor([0, 10, 19])
    indices = torch.zeros((1, 3, 1), dtype=torch.int32)
    counts = torch.ones((1, 3), dtype=torch.int32)
    reference_segments = []
    for q_start, q_stop, kv_start, kv_stop in ((0, 2, 0, 10), (2, 3, 10, 19)):
        sample_query = query[q_start:q_stop].transpose(0, 1)
        sample_key = key[kv_start:kv_stop].transpose(0, 1).expand(2, -1, -1)
        sample_value = value[kv_start:kv_stop].transpose(0, 1).expand_as(sample_key)
        visible = torch.arange(kv_stop - kv_start) <= torch.arange(8, 8 + q_stop - q_start)[:, None]
        reference_segments.append(
            torch.nn.functional.scaled_dot_product_attention(
                sample_query, sample_key, sample_value, attn_mask=visible, scale=0.5
            ).transpose(0, 1)
        )
    expected = torch.cat(reference_segments)
    padded_indices = torch.zeros((2, 1, 2, 1), dtype=torch.int32)
    padded_counts = torch.tensor([[[1, 1]], [[1, 0]]], dtype=torch.int32)
    grad_output = torch.randn(expected.shape, generator=generator)
    reference_gradients = torch.autograd.grad(expected, (query, key, value), grad_output)

    actual, lse = _block_sparse_tnd(query, key, value, indices, counts, cu_q, cu_kv, 0.5)
    torch.testing.assert_close(actual, expected)
    gradients = _block_sparse_tnd(
        query,
        key,
        value,
        padded_indices,
        padded_counts,
        cu_q,
        cu_kv,
        0.5,
        backward=(grad_output, actual, lse),
    )
    for gradient, reference in zip(gradients, reference_gradients):
        torch.testing.assert_close(gradient, reference)

    with pytest.raises(ValueError, match="maximum sequence lengths"):
        _block_sparse_tnd(query, key, value, indices, counts, cu_q, cu_kv, 0.5, max_seqlen_q=1)
    with pytest.raises(ValueError, match="cumulative lengths"):
        _block_sparse_tnd(query, key, value, indices, counts, torch.tensor([0, 4, 3]), cu_kv, 0.5)
    with pytest.raises(ValueError, match="backward indices/counts"):
        _block_sparse_tnd(
            query,
            key,
            value,
            padded_indices,
            padded_counts[..., :1],
            cu_q,
            cu_kv,
            0.5,
            backward=(grad_output, actual, lse),
        )


def test_tnd_ascendc_contract_passes_distinct_forward_and_gradient_patterns(monkeypatch, isolated_registry):
    name = "block_sparse_attention_tnd"
    backend = import_module("fsdp_turbo.ops.block_sparse_attention.block_sparse_attention_ascendc")
    seen = {}

    def metadata(indices, counts, *args, **kwargs):
        seen["metadata"] = (indices, counts, args, kwargs)
        return "current metadata"

    def forward(query, key, value, indices, counts, block_shape, **kwargs):
        seen["forward"] = (indices, counts, block_shape, kwargs)
        return query, torch.zeros(query.shape[:2])

    def grad(query, key, value, grad_output, output, lse, indices, counts, block_shape, **kwargs):
        seen["backward"] = (indices, counts, block_shape, kwargs)
        return query, key, value

    def top_level_grad(*args, **kwargs):
        pytest.fail("TND should use the same CANN gradient module as BNSD")

    provider = SimpleNamespace(
        generic_block_sparse_attention_metadata=metadata,
        generic_block_sparse_attention=forward,
        generic_block_sparse_attention_grad=top_level_grad,
    )
    grad_module = SimpleNamespace(generic_block_sparse_attention_grad=grad)
    imported = []

    def import_cann_binding(module_name):
        imported.append(module_name)
        if module_name == "cann_ops_transformer":
            return provider
        if module_name == (
            "cann_ops_transformer.ops.attention.generic_block_sparse_attention_grad.generic_block_sparse_attention_grad"
        ):
            return grad_module
        raise AssertionError(f"Unexpected CANN module: {module_name}")

    for loader in (
        backend._load_cann_ops_transformer,
        backend._load_block_sparse_attention_grad_module,
        backend._load_tnd_bindings,
    ):
        monkeypatch.setattr(backend, loader.__name__, loader.__wrapped__)
    monkeypatch.setattr(backend, "importlib", SimpleNamespace(import_module=import_cann_binding))
    monkeypatch.setitem(
        registry._BACKEND_REGISTRY[name], "ascendc", {"cpu": backend.block_sparse_attention_tnd_ascendc}
    )
    registry.set_ops_backend_config({name: "ascendc"})

    query = torch.zeros(3, 2, 4)
    key, value = torch.zeros(2, 19, 1, 4).unbind()
    cu_q, cu_kv = torch.tensor([0, 2, 3]), torch.tensor([0, 10, 19])
    indices = torch.zeros(1, 3, 1, dtype=torch.int32)
    counts = torch.ones(1, 3, dtype=torch.int32)
    padded_indices = torch.zeros(2, 1, 2, 1, dtype=torch.int32)
    padded_counts = torch.tensor([[[1, 1]], [[1, 0]]], dtype=torch.int32)
    output, lse = _block_sparse_tnd(query, key, value, indices, counts, cu_q, cu_kv, 0.5)
    _block_sparse_tnd(
        query,
        key,
        value,
        padded_indices,
        padded_counts,
        cu_q,
        cu_kv,
        0.5,
        backward=(query, output, lse),
    )

    assert (
        imported
        == [
            "cann_ops_transformer",
            "cann_ops_transformer.ops.attention.generic_block_sparse_attention_grad.generic_block_sparse_attention_grad",
        ]
        * 2
    )
    _, _, _, metadata_kwargs = seen["metadata"]
    assert (metadata_kwargs["max_seqlen_q"], metadata_kwargs["max_seqlen_kv"]) == (2, 10)
    forward_indices, _, forward_block, forward_kwargs = seen["forward"]
    assert forward_indices.shape == (1, 3, 1) and forward_block == [1, 8]
    assert (forward_kwargs["layout_q"], forward_kwargs["layout_sparse_pattern"]) == ("TND", 4)
    assert forward_kwargs["metadata"] == "current metadata"
    grad_indices, _, grad_block, grad_kwargs = seen["backward"]
    assert grad_indices.shape == (2, 1, 2, 1) and grad_block == forward_block
    assert (grad_kwargs["layout_q"], grad_kwargs["layout_sparse_pattern"]) == ("TND", 0)
    assert grad_kwargs["metadata"] is None
