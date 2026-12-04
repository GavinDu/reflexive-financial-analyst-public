"""Regression tests for contradictory stage evidence; no native engine execution."""
import pytest

from scripts.rfa_replit_v2_pytest_evidence import (
    COUNTS,
    parse_summary,
    stage_claim_matches,
)


def claims(name):
    raw = b".... [100%]\n4 passed in 0.03s\n"
    item = dict.fromkeys(COUNTS, 0) | {"passed": 4, "status": "REVIEW_ONLY"}
    legacy = (item | {"status": "passed"} if name == "pytest" else
              {"status": "passed", "actual_import": True, "executed": 4})
    return raw, item, legacy


@pytest.mark.parametrize("name", ["pytest", "nautilus", "comparison"])
def test_matching_summary_and_counts_are_review_only(name):
    raw, item, legacy = claims(name)
    assert parse_summary(raw)["passed"] == 4
    assert stage_claim_matches(raw, item, legacy, name)


@pytest.mark.parametrize("name", ["pytest", "nautilus", "comparison"])
@pytest.mark.parametrize("raw", [
    b"synthetic success", b"4 passed, 1 skipped in 0.03s\n",
    b"4 passed, 1 warning in 0.03s\n", b"5 passed in 0.03s\n",
    b"4 passed in 0.03s\n4 passed in 0.03s\n", b"\xff",
])
def test_contradictory_or_ambiguous_raw_summary_blocks(name, raw):
    _, item, legacy = claims(name)
    assert not stage_claim_matches(raw, item, legacy, name)


@pytest.mark.parametrize("name", ["pytest", "nautilus", "comparison", "ruff", "install"])
def test_collector_blocked_status_is_never_review_only(name):
    raw, item, legacy = claims(name)
    assert not stage_claim_matches(raw, item | {"status": "BLOCKED"}, legacy, name)
    del item["status"]
    assert not stage_claim_matches(raw, item, legacy, name)


@pytest.mark.parametrize("name", ["pytest", "nautilus", "comparison"])
def test_stage_and_legacy_counters_must_both_match(name):
    raw, item, legacy = claims(name)
    assert not stage_claim_matches(raw, item | {"passed": 5}, legacy, name)
    assert not stage_claim_matches(raw, item | {"failed": False}, legacy, name)
    key = "passed" if name == "pytest" else "executed"
    assert not stage_claim_matches(raw, item, legacy | {key: 5}, name)
    assert not stage_claim_matches(raw, item, legacy | {key: True}, name)


def test_full_stage_requires_all_counters_and_non_authorizing_status():
    raw, item, legacy = claims("pytest")
    del item["errors"]
    assert not stage_claim_matches(raw, item, legacy, "pytest")
    item["errors"] = 0
    assert not stage_claim_matches(raw, item, legacy | {"warnings": 1}, "pytest")
    assert not stage_claim_matches(raw, item, legacy | {"status": "blocked"}, "pytest")
