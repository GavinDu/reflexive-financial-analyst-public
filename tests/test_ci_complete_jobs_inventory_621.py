"""GitHub Actions total_count must prove the supplied jobs list is complete."""
from copy import deepcopy

import pytest
from test_ci_job_identity_617 import HEAD, _good

from rfa.ci_job_evidence import inspect_exact_head_ci


@pytest.mark.parametrize("count", [
    None, True, 4.0, "4", -1, 0, 3, 5, 1000,
])
def test_missing_or_invalid_total_count_cannot_claim_complete_ci(count):
    run, payload = _good()
    if count is None:
        payload.pop("total_count", None)
    else:
        payload["total_count"] = count
    prior = deepcopy(payload)
    result = inspect_exact_head_ci(run, payload, expected_head_sha=HEAD)
    assert result["recorded_ci_execution_metadata_complete"] is False
    assert "invalid_actions_job_inventory" in result["reason_codes"]
    assert result["full_pytest_log_attested"] is False
    assert result["promotion_authorized"] is False
    assert payload == prior


def test_valid_complete_four_job_count_is_accepted_only_as_metadata():
    run, payload = _good()
    report = inspect_exact_head_ci(run, payload, expected_head_sha=HEAD)
    assert report["recorded_ci_execution_metadata_complete"] is True
    assert report["nautilus_trader_2_0_0rc10_installed_attested"] is False


def test_extra_nonrequired_job_counted_but_no_native_attestation():
    run, payload = _good()
    payload["jobs"].append({"name": "optional telemetry"})
    payload["total_count"] = len(payload["jobs"])
    report = inspect_exact_head_ci(run, payload, expected_head_sha=HEAD)
    # Extra jobs may not be claimed complete without their own run, runner,
    # outcome and step metadata, even if all required jobs are successful.
    assert report["recorded_ci_execution_metadata_complete"] is False
    assert "invalid_or_unfinished_optional_job" in report["reason_codes"]
    assert report["full_pytest_log_attested"] is False
    assert report["broker_execution_allowed"] is False


def test_truncated_jobs_page_with_accurate_total_count_fails():
    run, payload = _good()
    payload["total_count"] = len(payload["jobs"]) + 1
    report = inspect_exact_head_ci(run, payload, expected_head_sha=HEAD)
    assert report["recorded_ci_execution_metadata_complete"] is False
    assert "invalid_actions_job_inventory" in report["reason_codes"]
