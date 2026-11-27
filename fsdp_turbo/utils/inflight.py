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

"""Bound host submission without retaining asynchronous tensor payloads."""

from collections import deque
from typing import Protocol


class CompletionEvent(Protocol):
    """Device completion interface used by the submission queue."""

    def query(self) -> bool:
        """Return whether previously recorded work has completed."""

    def synchronize(self) -> None:
        """Wait on the host until previously recorded work completes."""


class InflightQueue:
    """FIFO completions and byte accounting; entries never own tensors.

    Call admission before submitting new work, and record after its final
    consumer. Limits bound submitted work, not externally retained tensors.
    Shared by activation restoration and distributed collective submission.
    """

    def __init__(self) -> None:
        self._entries: deque[tuple[CompletionEvent, int]] = deque()
        self.pending_bytes = 0

    def record(self, event: CompletionEvent, size_bytes: int) -> None:
        """Register completion covering all uses of this submitted payload."""
        self._entries.append((event, size_bytes))
        self.pending_bytes += size_bytes

    def wait_for_capacity(
        self, *, capacity_bytes: int | None = None, incoming_bytes: int = 0, max_pending: int | None = None
    ) -> None:
        """Reap ready entries, waiting only until another operation fits.

        An oversized individual operation is allowed once older work is done.
        None disables that limit; max_pending includes the incoming operation.
        Host waiting is intentional: a device event wait orders stream work but
        cannot stop the CPU from submitting more allocations and collectives.
        """
        while self._entries and self._entries[0][0].query():
            self.pending_bytes -= self._entries.popleft()[1]
        while self._entries and (
            (capacity_bytes is not None and self.pending_bytes + incoming_bytes > capacity_bytes)
            or (max_pending is not None and len(self._entries) >= max_pending)
        ):
            event, size = self._entries.popleft()
            event.synchronize()
            self.pending_bytes -= size
