"""A successful CI job must not hide unfinished or invalid extra step evidence."""
from copy import deepcopy

import pytest
from test_ci_job_identity_617 import HEAD, _good

from rfa.ci_job_evidence import inspect_exact_head_ci


@pytest.mark.parametrize("status,conclusion", [
    ("completed", "cancelled"),
    ("completed", "timed_out"),
    ("in_progress", None),
    ("completed", None),
])
@pytest.mark.parametrize("job_ix", [0, 1, 2])
def test_unverified_optional_step_fails_closed(status, conclusion, job_ix):
    run, jobs = _good()
    name = jobs["jobs"][job_ix]["name"]
    jobs["jobs"][job_ix]["steps"].append({
        "name": "Unrelated optional integration check",
        "status": status, "conclusion": conclusion,
    })
    saved = deepcopy(jobs)
    report = inspect_exact_head_ci(run, jobs, expected_head_sha=HEAD)
    assert report["recorded_ci_execution_metadata_complete"] is False
    assert f"recorded_unfinished_or_non_successful_step:{name}" in report["reason_codes"]
    assert report["full_pytest_log_attested"] is False
    assert report["promotion_authorized"] is False
    assert jobs == saved


def test_legitimate_completed_skipped_optional_step_is_not_release_evidence():
    run, jobs = _good()
    jobs["jobs"][0]["steps"].append({
        "name": "Optional skipped diagnostic",
        "status": "completed", "conclusion": "skipped",
    })
    report = inspect_exact_head_ci(run, jobs, expected_head_sha=HEAD)
    assert report["recorded_ci_execution_metadata_complete"] is True
    assert report["full_pytest_log_attested"] is False
    assert report["promotion_authorized"] is False


def test_unknown_step_with_actual_success_still_accepted():
    run, jobs = _good()
    jobs["jobs"][2]["steps"].append({
        "name": "Optional post-run diagnostic",
        "status": "completed", "conclusion": "success",
    })
    report = inspect_exact_head_ci(run, jobs, expected_head_sha=HEAD)
    assert report["recorded_ci_execution_metadata_complete"] is True
    assert report["nautilus_trader_2_0_0rc10_installed_attested"] is False
