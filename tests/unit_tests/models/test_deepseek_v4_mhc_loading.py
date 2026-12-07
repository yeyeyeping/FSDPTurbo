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

"""Resolve CANN backward exports across supported wheel layouts."""

from types import SimpleNamespace

import pytest

from fsdp_turbo.ops.mhc import mhc_ascendc


@pytest.mark.parametrize('layout', ['flat', 'nested'])
def test_backward_registration_without_top_level_exports(monkeypatch, request, layout):
    namespace = SimpleNamespace()
    forward, backward = object(), object()
    symbols = {'mhc_post': forward, 'mhc_post_backward': backward}
    prefix = 'cann_ops_transformer.ops.' + ('mhc.' if layout == 'nested' else '')

    def import_module(name):
        if name in ('cann_ops_transformer', 'cann_ops_transformer.ops'):
            return SimpleNamespace()
        for symbol, function in symbols.items():
            if name == prefix + symbol:
                setattr(namespace, symbol, SimpleNamespace(default=function))
                return SimpleNamespace()
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(mhc_ascendc, 'import_module', import_module)
    monkeypatch.setattr(mhc_ascendc, 'torch', SimpleNamespace(ops=SimpleNamespace(cann_ops_transformer=namespace)))
    mhc_ascendc._get_mhc_ops.cache_clear()
    request.addfinalizer(mhc_ascendc._get_mhc_ops.cache_clear)
    assert mhc_ascendc._get_mhc_ops('mhc_post') == (forward, backward)
