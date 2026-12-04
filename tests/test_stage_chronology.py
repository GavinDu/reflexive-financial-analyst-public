"""Synthetic receipts exercise stage causality, not real native execution."""
from copy import deepcopy

import pytest

from test_rfa_replit_stage_receipts import receipt, report

START = "2026-11-29T12:00:00Z"
INSTALL_END = "2026-11-29T12:00:10Z"
CHECK_END = "2026-11-29T12:00:20Z"
END = "2026-11-29T12:01:00Z"
DOWNSTREAM = ("pytest", "ruff", "vectorbt_native", "nautilus_native")


def ordered_receipt():
    value = receipt()
    stages = value["tests"]["stages"]
    stages["dependency_install"].update(started_utc=START, finished_utc=INSTALL_END)
    stages["pip_check"].update(started_utc=INSTALL_END, finished_utc=CHECK_END)
    for name in DOWNSTREAM:
        stages[name].update(started_utc=CHECK_END, finished_utc=END)
    return value


def test_ordered_receipt_allows_parallel_downstream_review_only():
    value = ordered_receipt()
    before = deepcopy(value)
    result = report(value)
    assert result["status"] == "REVIEW_UNTRUSTED_RECEIPT"
    assert result["issues"] == []
    assert not result["merge_permitted"]
    assert not result["e2e_independently_verified"]
    assert not result["broker_execution_allowed"]
    assert value == before


@pytest.mark.parametrize("start", [START, "2026-11-29T12:00:09.999999Z"])
def test_pip_check_before_install_finishes(start):
    value = ordered_receipt()
    value["tests"]["stages"]["pip_check"]["started_utc"] = start
    result = report(value)
    assert result["status"] == "BLOCKED"
    assert "STAGE_PIP_CHECK_BEFORE_DEPENDENCY_INSTALL_FINISH" in result["issues"]


@pytest.mark.parametrize("name", DOWNSTREAM)
@pytest.mark.parametrize("start", [START, "2026-11-29T12:00:19.999999Z"])
def test_downstream_before_pip_check_finishes(name, start):
    value = ordered_receipt()
    value["tests"]["stages"][name]["started_utc"] = start
    result = report(value)
    assert result["status"] == "BLOCKED"
    assert f"STAGE_{name.upper()}_BEFORE_PIP_CHECK_FINISH" in result["issues"]


def test_identical_windows_are_not_a_valid_pipeline():
    value = ordered_receipt()
    for stage in value["tests"]["stages"].values():
        stage.update(started_utc=START, finished_utc=END)
    result = report(value)
    assert result["status"] == "BLOCKED"
    assert "STAGE_PIP_CHECK_BEFORE_DEPENDENCY_INSTALL_FINISH" in result["issues"]
    assert all(f"STAGE_{name.upper()}_BEFORE_PIP_CHECK_FINISH" in result["issues"] for name in DOWNSTREAM)


def test_equivalent_utc_offsets_and_exact_boundary_allowed():
    value = ordered_receipt()
    stages = value["tests"]["stages"]
    stages["dependency_install"]["finished_utc"] = INSTALL_END.replace("Z", "+00:00")
    stages["pip_check"]["finished_utc"] = CHECK_END.replace("Z", ".000000Z")
    assert report(value)["issues"] == []


def test_stage_mapping_order_is_irrelevant():
    value = ordered_receipt()
    stages = value["tests"]["stages"]
    value["tests"]["stages"] = dict(reversed(list(stages.items())))
    assert report(value)["issues"] == []


@pytest.mark.parametrize("name", ["dependency_install", "pip_check"])
@pytest.mark.parametrize("invalid", [None, "2026-11-29T12:00:20+01:00", "not-a-time"])
def test_invalid_prerequisite_window_remains_blocked(name, invalid):
    value = ordered_receipt()
    value["tests"]["stages"][name]["finished_utc"] = invalid
    result = report(value)
    assert result["status"] == "BLOCKED"
    assert f"STAGE_{name.upper()}_INVALID" in result["issues"]


@pytest.mark.parametrize("name", ["dependency_install", "pip_check"])
def test_failed_prerequisite_remains_blocked(name):
    value = ordered_receipt()
    value["tests"]["stages"][name]["exit_code"] = 1
    result = report(value)
    assert result["status"] == "BLOCKED"
    assert f"STAGE_{name.upper()}_INVALID" in result["issues"]
