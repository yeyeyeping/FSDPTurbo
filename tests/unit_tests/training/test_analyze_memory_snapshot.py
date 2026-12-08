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

"""Tests for offline allocator snapshot analysis."""

import importlib.util
import pickle
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[3] / "tools" / "analyze_memory_snapshot.py"
SPEC = importlib.util.spec_from_file_location("analyze_memory_snapshot", SCRIPT)
analyzer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analyzer)


def _write_marker(path):
    Path(path).write_text("executed", encoding="utf-8")


class _ExecutablePayload:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return _write_marker, (str(self.marker),)


class _LargeAllocationPayload:
    def __reduce__(self):
        return bytes, (1_000_000,)


@pytest.mark.parametrize("protocol", [4, 5])
def test_analyze_allocator_snapshot(tmp_path, capsys, protocol):
    path = tmp_path / "snapshot.pkl"
    snapshot = {
        "segments": [
            {
                "device": 0,
                "total_size": 1024,
                "blocks": [
                    {
                        "state": "active_allocated",
                        "size": 256,
                        "history": [{"frames": [{"name": "forward", "filename": "model.py", "line": 12}]}],
                    }
                ],
            }
        ],
        "device_traces": [[{"action": "oom", "size": 512, "frames": []}]],
    }
    path.write_bytes(pickle.dumps(snapshot, protocol=protocol))

    analyzer.analyze(path, 1)

    output = capsys.readouterr().out
    assert "[device 0] segments=1" in output
    assert "[OOM] requested 512.00 B" in output
    assert "forward (model.py:12)" in output


def test_rejects_executable_pickle_without_running_it(tmp_path):
    marker = tmp_path / "executed"
    path = tmp_path / "untrusted.pkl"
    path.write_bytes(pickle.dumps(_ExecutablePayload(marker), protocol=5))

    with pytest.raises(pickle.UnpicklingError, match="not allowed"):
        analyzer.analyze(path, 1)

    assert not marker.exists()


def test_rejects_builtin_constructor_payload(tmp_path):
    path = tmp_path / "allocation.pkl"
    path.write_bytes(pickle.dumps(_LargeAllocationPayload(), protocol=5))

    with pytest.raises(pickle.UnpicklingError, match="not allowed"):
        analyzer.analyze(path, 1)
