# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Shared ``ParallelState`` stand-in for unit tests."""

from typing import Optional

import torch.distributed as dist


class FakeParallelState:
    """In-process ``ParallelState`` replacement for CPU unit tests.

    Context parallelism is disabled by default: every size is 1 and every
    group is ``None``.  An explicit rank wins; otherwise the rank is read from
    the group when distributed is initialized, falling back to 0.  Tests that
    only need a subset of the accessors get harmless defaults for the rest.
    """

    def __init__(
        self,
        *,
        ulysses_size: int = 1,
        kvallgather_size: int = 1,
        cp_size: Optional[int] = None,
        ulysses_group=None,
        kvallgather_group=None,
        cp_group=None,
        ulysses_rank: Optional[int] = None,
        kvallgather_rank: Optional[int] = None,
        data_size: int = 1,
        data_rank: int = 0,
    ) -> None:
        self.ulysses_size = ulysses_size
        self.kvallgather_size = kvallgather_size
        self.cp_size = ulysses_size * kvallgather_size if cp_size is None else cp_size
        self.ulysses_group = ulysses_group
        self.kvallgather_group = kvallgather_group
        self.cp_group = cp_group
        self._ulysses_rank = ulysses_rank
        self._kvallgather_rank = kvallgather_rank
        self.data_size = data_size
        self.data_rank = data_rank

    @staticmethod
    def _rank_of(group, explicit: Optional[int]) -> int:
        if explicit is not None:
            return explicit
        if group is not None and dist.is_available() and dist.is_initialized():
            return dist.get_rank(group)
        return 0

    def get_ulysses_group_size(self) -> int:
        return self.ulysses_size

    def get_ulysses_group(self):
        return self.ulysses_group

    def get_ulysses_rank(self) -> int:
        return self._rank_of(self.ulysses_group, self._ulysses_rank)

    def get_kvallgather_group_size(self) -> int:
        return self.kvallgather_size

    def get_kvallgather_group(self):
        return self.kvallgather_group

    def get_kvallgather_rank(self) -> int:
        return self._rank_of(self.kvallgather_group, self._kvallgather_rank)

    def get_cp_group_size(self) -> int:
        return self.cp_size

    def get_cp_group(self):
        if self.cp_group is not None:
            return self.cp_group
        if self.ulysses_size > 1:
            return self.ulysses_group
        if self.kvallgather_size > 1:
            return self.kvallgather_group
        return None

    def is_group_enable(self, name: str) -> bool:
        if name == "cp":
            return self.cp_size > 1
        if name == "ulysses":
            return self.ulysses_size > 1
        if name == "kvallgather":
            return self.kvallgather_size > 1
        return False

    def get_data_group_size(self) -> int:
        return self.data_size

    def get_data_rank(self) -> int:
        return self.data_rank


def inject_parallel_state(state: FakeParallelState) -> None:
    """Install ``state`` as the process-wide parallel-state singleton."""
    from fsdp_turbo.distributed.parallel_state import ParallelState

    ParallelState._instances[ParallelState] = state


def clear_parallel_state() -> None:
    """Drop the process-wide parallel-state singleton."""
    from fsdp_turbo.distributed.parallel_state import ParallelState

    ParallelState._instances.pop(ParallelState, None)
