"""CPU tests for the online-packing primitive (plan v6).

One pass over the contract: an empty source, a budget below ``min_units`` and a
pack below ``min_units`` are hard errors that name what went wrong, oversized
documents follow the policy, and every document is measured once, in order.
Mass parity suites live on the ``tnd-cp-merged`` branch under
``agent-workspace/dsv4-tnd-cp/50-verify/unit_tests/``.
"""

from __future__ import annotations

import pytest

from typing import get_args, get_type_hints

from fsdp_turbo.fsdp_turbo_config import DataConfig
from fsdp_turbo.training.dataset.packing import OVERSIZED_POLICIES, PackConfig, PackingError, build_pack_plan

FINGERPRINT_CONTEXT = {
    "data_hash": "sha256:abc",
    "tokenizer_id": "deepseek-v41",
    "transformers_version": "5.17.0",
    "model_fields": {"compress_ratios": [4, 2], "max_seq_len": 4096},
    "cp_size": 8,
}


def build(lengths, config):
    calls = []

    def measure(index: int) -> int:
        calls.append(index)
        return lengths[index]

    return build_pack_plan(len(lengths), measure, config, fingerprint_context=FINGERPRINT_CONTEXT), calls


def test_empty_source_and_budget_below_min_units_are_rejected():
    with pytest.raises(PackingError, match="^source is empty$"):
        build_pack_plan(0, lambda index: 10, PackConfig(budget=100), fingerprint_context=FINGERPRINT_CONTEXT)
    with pytest.raises(PackingError) as info:
        PackConfig(budget=40, min_units=5, lcm=10)
    assert "budget=40" in str(info.value) and "min_units=5" in str(info.value)


def test_short_pack_is_reported_with_its_location():
    with pytest.raises(PackingError) as info:
        build([30, 30, 30, 20], PackConfig(budget=100, min_units=5, lcm=10))

    message = str(info.value)
    assert "pack 1 has 2 units < min_units 5" in message
    assert "documents [3..3], tokens 20" in message


def test_oversized_documents_follow_the_policy():
    lengths = [10, 150, 20, 250, 30]

    # skip: the plan leaves them out and records them; measure runs once per index.
    skipped, calls = build(lengths, PackConfig(budget=100, lcm=10, oversized_policy="skip"))
    assert calls == [0, 1, 2, 3, 4]
    assert skipped.plan == ((0, 2, 4),)
    assert skipped.stats["skipped_oversized_documents"] == ((1, 150), (3, 250))

    # error: the first oversized document stops the scan and names its length.
    with pytest.raises(PackingError, match="document 1 measures 150 tokens"):
        build(lengths, PackConfig(budget=100, lcm=10))

    # truncate: every document survives, clamped to the lcm-floored budget.
    truncated, _ = build(lengths, PackConfig(budget=100, lcm=10, oversized_policy="truncate"))
    assert truncated.plan == ((0,), (1,), (2,), (3,), (4,))
    assert truncated.stats["truncated_oversized_documents"] == ((1, 150), (3, 250))


def test_oversized_policies_match_the_config_literal():
    # The config documents the allowed values as a Literal; the planner keeps its
    # own tuple so it stays importable without the config module. Keep them equal.
    literal = get_type_hints(DataConfig)["pack_oversized_policy"]
    assert tuple(get_args(literal)) == OVERSIZED_POLICIES
