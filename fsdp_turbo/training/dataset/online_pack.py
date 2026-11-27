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

"""Online packing dataset for TND training.

Builds one immutable pack plan from ``source`` and ``measure`` at construction,
then serves each pack as ``{"documents": [...], "sfa_layout": "TND"}`` for the
existing TND collator. The plan comes from
:func:`build_pack_plan`; this module only adapts a source object to it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import torch

from .packing import PackConfig, PackingError, build_pack_plan


class OnlinePackDataset(torch.utils.data.Dataset):
    """Serve precomputed document packs as TND dataset rows.

    Args:
        source: any object with ``len()`` and integer indexing; rows are passed
            through unchanged, so they may be HF Dataset rows or plain dicts.
        measure: returns the unaligned token count of ``source[index]``; called
            exactly once per index while planning.
        config: budget, document cap, ``min_units``, lcm and policies.
        fingerprint_context: data/tokenizer/model identity, see
            :meth:`PackConfig.fingerprint`; hashed into :attr:`fingerprint`.
        transform: applied to every document when a pack is served; use it when
            ``source`` holds raw records that the collator expects rendered. It
            runs on each access and never affects the plan or :attr:`fingerprint`.

    Raises:
        PackingError: the plan is invalid, or ``source`` changes size while planning.
    """

    def __init__(
        self,
        source: Sequence[object],
        measure: Callable[[int], int],
        config: PackConfig,
        *,
        fingerprint_context: Mapping[str, object],
        transform: Callable[[object], object] | None = None,
    ):
        self.source = source
        source_size = len(source)
        plan = build_pack_plan(source_size, measure, config, fingerprint_context=fingerprint_context)
        if len(source) != source_size:
            raise PackingError(
                f"source changed size while planning ({source_size} -> {len(source)}); "
                "build the dataset before filtering or selecting records"
            )
        self.plan = plan.plan
        self.stats = plan.stats
        self.fingerprint = plan.fingerprint
        self.transform = transform

    def __len__(self) -> int:
        """Number of packs, not documents."""
        return len(self.plan)

    def __getitem__(self, index: int) -> dict[str, object]:
        """Return one pack: its documents in order plus the TND layout."""
        documents = [self.source[document] for document in self.plan[index]]
        if self.transform is not None:
            documents = [self.transform(document) for document in documents]
        return {"documents": documents, "sfa_layout": "TND"}
