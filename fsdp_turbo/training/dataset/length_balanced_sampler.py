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

"""Length-aware assignment of samples to data replicas within a microbatch."""

from array import array
from collections.abc import Callable, Iterator
from heapq import heapify, heappop, heappush
from operator import index as integer_index

import torch
from torch.utils.data import Dataset, DistributedSampler


class LengthBalancedDistributedSampler(DistributedSampler):
    """Redistribute each global microbatch while preserving its samples and size.

    All replicas use the same shuffle seed, epoch and sample lengths. Longer
    samples go to the least loaded replica with capacity. The ordinary strided
    assignment is retained if this does not improve the token load.

    Args:
        dataset: Map-style dataset with a consistent index order on all ranks.
        measure: Returns a non-negative token count for one dataset index.
            Measurements are cached for the lifetime of the sampler.
        batch_size: Number of samples per data replica per microbatch.
        num_replicas: Number of ranks in the data mesh.
        rank: This process's rank in the data mesh.
        shuffle: Whether to shuffle the global sample order each epoch.
        seed: Common shuffle seed across the data mesh.
        dataset_digest: Identity of the ordered dataset, required for checkpointing.
    """

    def __init__(
        self,
        dataset: Dataset,
        measure: Callable[[int], int],
        *,
        batch_size: int,
        num_replicas: int,
        rank: int,
        shuffle: bool = True,
        seed: int = 0,
        dataset_digest: str | None = None,
    ) -> None:
        super().__init__(dataset, num_replicas=num_replicas, rank=rank, shuffle=shuffle, seed=seed)
        self.batch_size = batch_size
        self.dataset_digest = dataset_digest
        self._measure = measure
        self._lengths = array("q", [-1]) * len(dataset)

    def _length(self, sample: int) -> int:
        length = self._lengths[sample]
        if length >= 0:
            return length
        value = self._measure(sample)
        try:
            length = integer_index(value)
        except TypeError as error:
            raise ValueError(f"Sample {sample} must have an integer token length, got {value!r}.") from error
        if length < 0 or isinstance(value, bool):
            raise ValueError(f"Sample {sample} must have a non-negative integer token length, got {value!r}.")
        self._lengths[sample] = length
        return length

    @staticmethod
    def _load_score(loads: list[int]) -> tuple[int, int]:
        # Minimize the critical rank first, then the variance at fixed total load.
        return max(loads), sum(load * load for load in loads)

    def __iter__(self) -> Iterator[int]:
        """Yield this replica's indices in local batch order."""
        # Match DistributedSampler's global shuffle and tail padding.
        size = len(self.dataset)
        if self.shuffle:
            generator = torch.Generator().manual_seed(self.seed + self.epoch)
            indices = torch.randperm(size, generator=generator).tolist()
        else:
            indices = list(range(size))
        indices.extend(indices[position % size] for position in range(self.total_size - size))

        replicas = self.num_replicas
        global_batch_size = self.batch_size * replicas
        for start in range(0, self.total_size, global_batch_size):
            batch = indices[start : start + global_batch_size]
            capacity = len(batch) // replicas
            baseline = batch[self.rank :: replicas]
            if capacity == 1:
                yield from baseline
                continue

            lengths = [self._length(sample) for sample in batch]
            baseline_loads = [sum(lengths[rank::replicas]) for rank in range(replicas)]
            if min(baseline_loads) == max(baseline_loads):
                yield from baseline
                continue

            # Use original positions to distinguish repeated indices in a padded tail.
            queues = [[] for _ in range(replicas)]
            loads = [0] * replicas
            available = [(0, 0, rank) for rank in range(replicas)]
            heapify(available)
            for position in sorted(range(len(batch)), key=lengths.__getitem__, reverse=True):
                load, count, rank = heappop(available)
                queues[rank].append(position)
                loads[rank] = load + lengths[position]
                if count + 1 < capacity:
                    heappush(available, (loads[rank], count + 1, rank))

            if self._load_score(loads) < self._load_score(baseline_loads):
                yield from (batch[position] for position in sorted(queues[self.rank]))
            else:
                yield from baseline
