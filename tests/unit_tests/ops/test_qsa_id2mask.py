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
import pytest
import torch
from fsdp_turbo.ops.qsa_id2mask import qsa_id2mask
from fsdp_turbo.ops.qsa_id2mask.qsa_id2mask_eager import qsa_id2mask_eager
from fsdp_turbo.ops.registry import set_ops_backend_config
from fsdp_turbo.utils.device import set_accelerator_compatible

try:
    set_accelerator_compatible()
except RuntimeError:
    pass
acc = torch.accelerator.current_accelerator()
requires_npu = pytest.mark.skipif(acc is None or acc.type != "npu", reason="requires NPU")


def test_eager_invalid_id_does_not_clear_zero_block():
    selected = torch.tensor([[[0, -1]]], dtype=torch.int32)
    mask = qsa_id2mask_eager(
        selected,
        query_length=1,
        kv_length=12,
        token_budget=8,
        compress_ratio=4,
        dtype=torch.bool,
    )
    assert mask[0, 0, 0, :4].all()


@requires_npu
@pytest.mark.parametrize("dtype", [torch.bool, torch.bfloat16])
@pytest.mark.parametrize("cache_offset", [0, 3, 16])
def test_triton_matches_eager(dtype, cache_offset):
    set_ops_backend_config({})
    query_length, kv_length, budget, ratio = 12, 12 + cache_offset, 8, 4
    prefix = min(query_length, max(0, budget + ratio - 1 - cache_offset))
    rows = query_length - prefix
    blocks = (kv_length + ratio - 1) // ratio
    selected = torch.randint(-1, blocks, (2, rows, 2), dtype=torch.int32, device=acc.type)
    actual = qsa_id2mask(
        selected,
        query_length=query_length,
        kv_length=kv_length,
        token_budget=budget,
        compress_ratio=ratio,
        dtype=dtype,
    )
    expected = qsa_id2mask_eager(
        selected,
        query_length=query_length,
        kv_length=kv_length,
        token_budget=budget,
        compress_ratio=ratio,
        dtype=dtype,
    )
    torch.testing.assert_close(actual, expected)


def test_packed16_launcher_retries_with_smaller_tiles(monkeypatch):
    from types import SimpleNamespace
    from fsdp_turbo.ops.qsa_id2mask import qsa_id2mask_triton as mod

    attempts = []

    class FakeKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                attempts.append(args[-2])
                if len(attempts) < 3:
                    raise RuntimeError("HIVM PlanMemory")

            return launch

    monkeypatch.setattr(mod, "_qsa_id2mask_block_table_to_mask_packed16_kernel", FakeKernel())
    monkeypatch.setattr(mod, "_device_tile", lambda: 4096, raising=False)
    monkeypatch.setattr(mod, "_PACKED16_TILE", None, raising=False)
    monkeypatch.setattr(mod, "_PACKED16_DISABLED", False, raising=False)
    output = SimpleNamespace(view=lambda dtype: object())
    launched = mod._launch_packed16(
        object(),
        output,
        programs=1,
        batch=1,
        query_length=1,
        kv_length=8,
        prefix=0,
        sparse_rows=1,
        compress_ratio=4,
        blocks=2,
        table_stride=32,
        masked_bits=0,
    )
    assert launched is True
    assert attempts == [4096, 2048, 1024]


def test_vector_num_uses_explicit_input_device(monkeypatch):
    from fsdp_turbo.ops.qsa_id2mask import qsa_id2mask_triton as mod

    seen = []
    monkeypatch.setattr(mod, "_get_vector_num_for_device", lambda index: seen.append(index) or 48, raising=False)
    assert mod.get_vector_num(torch.device("npu:3")) == 48
    assert seen == [3]


@requires_npu
def test_packed16_failure_falls_back_to_unpacked(monkeypatch):
    from fsdp_turbo.ops.qsa_id2mask import qsa_id2mask_triton as mod

    unpacked_calls = []

    class FailingPackedKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                raise RuntimeError("HIVM PlanMemory")

            return launch

    class FakeUnpackedKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                unpacked_calls.append(grid)

            return launch

    monkeypatch.setattr(mod, "_qsa_id2mask_block_table_to_mask_packed16_kernel", FailingPackedKernel())
    monkeypatch.setattr(mod, "_qsa_id2mask_block_table_to_mask_kernel", FakeUnpackedKernel())
    monkeypatch.setattr(mod, "_launch_packed16", lambda *args, **kwargs: False, raising=False)
    monkeypatch.setattr(mod, "is_arch35", lambda: False)
    selected = torch.empty((1, 0, 3), dtype=torch.int32, device=acc.type)
    mod._qsa_id2mask_forward(
        selected,
        query_length=12,
        kv_length=12,
        token_budget=12,
        compress_ratio=4,
        dtype=torch.bfloat16,
    )
    assert unpacked_calls
