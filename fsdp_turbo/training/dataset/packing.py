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

"""Online packing primitives (plan v6).

Zero dependencies beyond the standard library: shared by the training path and
the standalone data-preparation CLI. Lengths are rounded up to the active
compression lcm; longer documents follow ``oversized_policy`` (``error``,
``skip`` or ``truncate``). The greedy pass mirrors the offline flush rule
(``examples/deepseek_v41/data_process/pack_deepseek_v41_tnd.py:128-147``): no
sorting, flush when ``current + length > budget`` or the per-pack document cap
is reached. A pack with ``tokens // lcm < min_units`` is never dropped, merged,
reordered or padded: it rejects the plan with a :class:`PackingError` naming
every short pack.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields

OVERSIZED_POLICIES = ("error", "skip", "truncate")
FINGERPRINT_CONTEXT_FIELDS = ("data_hash", "tokenizer_id", "transformers_version", "model_fields", "cp_size")


class PackingError(ValueError):
    """Raised when a configuration or a source cannot produce a valid plan."""


@dataclass(frozen=True)
class PackConfig:
    """Inputs that fully determine a packing plan.

    Attributes:
        budget: ``data.max_seq_length``; a pack never holds more tokens.
        max_docs: ``max_documents_per_pack``; 0 means unlimited.
        min_units: smallest acceptable pack size in lcm-units (the CP degree
            expressed in lcm units).
        lcm: the active compression-ratio LCM (``tnd.active_lcm``).
        oversized_policy: ``error`` raises on a document longer than ``budget``,
            ``skip`` counts it and leaves it out of the plan, ``truncate``
            records it and clamps its length to ``budget`` (rounded down to a
            whole lcm); the collator cuts the tokens with the same budget.
        algorithm_version: stamped into stats and fingerprints.
    """

    budget: int
    max_docs: int = 0
    min_units: int = 1
    lcm: int = 1
    oversized_policy: str = "error"
    algorithm_version: str = "v6"

    def __post_init__(self) -> None:
        for name, minimum in (("budget", 1), ("min_units", 1), ("lcm", 1), ("max_docs", 0)):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise PackingError(f"{name} must be an integer >= {minimum}, got {value!r}")
        if self.oversized_policy not in OVERSIZED_POLICIES:
            raise PackingError(f"oversized_policy must be one of {OVERSIZED_POLICIES}, got {self.oversized_policy!r}")
        if not isinstance(self.algorithm_version, str) or not self.algorithm_version:
            raise PackingError(f"algorithm_version must be a non-empty string, got {self.algorithm_version!r}")
        if self.budget // self.lcm < self.min_units:
            raise PackingError(
                f"budget={self.budget} fits {self.budget // self.lcm} lcm-units (lcm={self.lcm}) "
                f"but min_units={self.min_units}; no pack can satisfy the CP split, "
                "raise max_seq_length or lower the CP degree"
            )

    def fingerprint(
        self,
        *,
        data_hash: str,
        tokenizer_id: str,
        transformers_version: str,
        model_fields: Mapping[str, object] | Sequence[tuple[str, object]],
        cp_size: int,
    ) -> str:
        """Hash everything that can change the measured lengths or the plan.

        The five keyword arguments are required on purpose: an incomplete
        identity fails loudly instead of matching a different plan.

        Args:
            data_hash: digest of the source records (order included).
            tokenizer_id: tokenizer name/version string.
            transformers_version: ``transformers.__version__`` at plan time.
            model_fields: model arguments that affect sequence length; a mapping
                or ``(key, value)`` pairs, stringified and sorted.
            cp_size: context-parallel degree the plan is built for.

        Returns:
            ``"<algorithm_version>:<sha256>"``.
        """
        payload = {
            **self._identity(),
            "data_hash": str(data_hash),
            "tokenizer_id": str(tokenizer_id),
            "transformers_version": str(transformers_version),
            "model_fields": _normalize_fields(model_fields),
            "cp_size": int(cp_size),
        }
        return f"{self.algorithm_version}:{_digest(payload)}"

    def _identity(self) -> dict[str, object]:
        """Config fields that change the plan, in a hashable shape."""
        return {field.name: getattr(self, field.name) for field in fields(self)}


@dataclass(frozen=True)
class PackPlan:
    """A pack plan plus the accounting needed by the run ledger.

    Attributes:
        plan: source document indices per pack, in original order.
        stats: counts and totals for the ledger.
        fingerprint: digest of the config, the fingerprint context and the plan.
    """

    plan: tuple[tuple[int, ...], ...]
    stats: dict[str, object]
    fingerprint: str


def _digest(payload: dict) -> str:
    """Stable sha256 over a JSON payload with sorted keys."""
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _normalize_fields(model_fields: Mapping[str, object] | Sequence[tuple[str, object]]) -> dict[str, str]:
    items = model_fields.items() if isinstance(model_fields, Mapping) else model_fields
    return {str(key): str(value) for key, value in items}


def _validate_fingerprint_context(context: Mapping[str, object]) -> None:
    """Reject a context that is missing a field, extra or mistyped."""
    if not isinstance(context, Mapping):
        raise PackingError(f"fingerprint_context must be a mapping, got {type(context).__name__}")
    missing = [name for name in FINGERPRINT_CONTEXT_FIELDS if name not in context]
    unexpected = [name for name in context if name not in FINGERPRINT_CONTEXT_FIELDS]
    if missing or unexpected:
        raise PackingError(
            f"fingerprint_context must have exactly {FINGERPRINT_CONTEXT_FIELDS}; "
            f"missing={missing}, unexpected={unexpected}"
        )
    for name in ("data_hash", "tokenizer_id", "transformers_version"):
        if not isinstance(context[name], str):
            raise PackingError(f"fingerprint_context[{name!r}] must be a string")
    model_fields = context["model_fields"]
    if not isinstance(model_fields, Mapping) and not (
        isinstance(model_fields, Sequence)
        and not isinstance(model_fields, str)
        and all(isinstance(pair, Sequence) and not isinstance(pair, str) and len(pair) == 2 for pair in model_fields)
    ):
        raise PackingError("fingerprint_context['model_fields'] must be a mapping or a sequence of (key, value) pairs")
    cp_size = context["cp_size"]
    if not isinstance(cp_size, int) or isinstance(cp_size, bool) or cp_size <= 0:
        raise PackingError(f"fingerprint_context['cp_size'] must be a positive integer, got {cp_size!r}")


def _short_pack_message(short_packs: Sequence[tuple[int, int, list[int], int]], config: PackConfig) -> str:
    """One locatable message for every short pack, first five with details."""
    entries = [
        f"pack {position} has {units} units < min_units {config.min_units} (lcm={config.lcm}); "
        f"documents [{documents[0]}..{documents[-1]}], tokens {tokens}"
        for position, units, documents, tokens in short_packs[:5]
    ]
    if len(short_packs) == 1:
        return f"{entries[0]}; adjust the data or the CP degree"
    omitted = "; ..." if len(short_packs) > 5 else ""
    return f"{len(short_packs)} short packs: {'; '.join(entries)}{omitted}; adjust the data or the CP degree"


def build_pack_plan(
    source_size: int,
    measure: Callable[[int], int],
    config: PackConfig,
    *,
    fingerprint_context: Mapping[str, object],
) -> PackPlan:
    """Measure every source document, pack it greedily, reject short packs.

    Args:
        source_size: number of records; ``measure`` runs once per index in order.
        measure: unaligned token count of one document; non-positive counts are
            rejected.
        config: budget, document cap, ``min_units``, lcm and policies.
        fingerprint_context: exactly ``data_hash``, ``tokenizer_id``,
            ``transformers_version``, ``model_fields`` and ``cp_size``, hashed
            into the plan fingerprint.

    Returns:
        A :class:`PackPlan` holding every non-skipped index exactly once, in
        original order, with no padding; ``stats`` carries the ledger counts.
        Under ``truncate`` an oversized document keeps its index with a length
        clamped to ``budget``.

    Raises:
        PackingError: empty source, bad ``fingerprint_context``, non-positive
            or oversized document, dataset total below ``min_units``, or any
            short pack.
    """

    if source_size <= 0:
        raise PackingError("source is empty")
    _validate_fingerprint_context(fingerprint_context)

    aligned: list[tuple[int, int]] = []
    skipped: list[tuple[int, int]] = []
    truncated: list[tuple[int, int]] = []
    for index in range(source_size):
        measured = measure(index)
        if measured <= 0:
            raise PackingError(f"document {index} measures {measured} tokens; measure() must return a positive count")
        length = -(-measured // config.lcm) * config.lcm
        if length > config.budget:
            if config.oversized_policy == "truncate":
                length = config.budget - config.budget % config.lcm
                truncated.append((index, measured))
            elif config.oversized_policy == "skip":
                skipped.append((index, measured))
                continue
            else:
                raise PackingError(
                    f"document {index} measures {measured} tokens "
                    f"({length} after lcm={config.lcm} alignment), above budget={config.budget}; "
                    "raise max_seq_length or set oversized_policy='skip'/'truncate'"
                )
        aligned.append((index, length))

    total_tokens = sum(length for _, length in aligned)
    total_units = total_tokens // config.lcm
    if total_units < config.min_units:
        raise PackingError(
            f"dataset has {total_units} lcm-units in total after alignment, "
            f"below min_units={config.min_units} (lcm={config.lcm}, "
            f"packed_documents={len(aligned)}, skipped_oversized={len(skipped)})"
        )

    pack_documents: list[list[int]] = []
    current: list[int] = []
    current_tokens = 0
    for index, length in aligned:
        at_document_cap = config.max_docs > 0 and len(current) >= config.max_docs
        if current and (current_tokens + length > config.budget or at_document_cap):
            pack_documents.append(current)
            current = []
            current_tokens = 0
        current.append(index)
        current_tokens += length
    if current:
        pack_documents.append(current)

    length_by_index = dict(aligned)
    pack_tokens = [sum(length_by_index[index] for index in pack) for pack in pack_documents]
    short_packs = [
        (position, tokens // config.lcm, documents, tokens)
        for position, (documents, tokens) in enumerate(zip(pack_documents, pack_tokens))
        if tokens // config.lcm < config.min_units
    ]
    if short_packs:
        raise PackingError(_short_pack_message(short_packs, config))

    stats = {
        "packed_document_count": len(aligned),
        "skipped_oversized_count": len(skipped),
        "skipped_oversized_documents": tuple(skipped),
        "truncated_oversized_count": len(truncated),
        "truncated_oversized_documents": tuple(truncated),
        "pack_count": len(pack_documents),
        "total_tokens": total_tokens,
    }
    plan = tuple(tuple(pack) for pack in pack_documents)
    plan_fingerprint = _digest(
        {
            "config": config.fingerprint(**fingerprint_context),
            "source_size": source_size,
            "plan": plan,
            "pack_tokens": pack_tokens,
            "skipped_documents": skipped,
            "truncated_documents": truncated,
        }
    )
    return PackPlan(plan=plan, stats=stats, fingerprint=f"{config.algorithm_version}-plan:{plan_fingerprint}")
