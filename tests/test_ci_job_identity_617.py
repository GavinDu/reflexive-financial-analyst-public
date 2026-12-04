"""Exact-head CI job linkage must never accept numeric or Boolean coercion."""
from copy import deepcopy

import pytest

from rfa.ci_job_evidence import JOBS, inspect_exact_head_ci

HEAD = "a" * 40


def _good():
    run = {"id": 1, "run_attempt": 1, "head_sha": HEAD,
           "status": "completed", "conclusion": "success"}
    jobs = []
    for i, (name, action_names) in enumerate(JOBS.items(), 1):
        jobs.append({
            "name": name, "head_sha": HEAD, "run_id": 1, "run_attempt": 1,
            "runner_name": f"github-runner-{i}", "runner_id": i,
            "status": "completed", "conclusion": "success",
            "steps": [{"name": n, "status": "completed", "conclusion": "success"}
                      for n in ("Run actions/checkout@v4",
                                "Run actions/setup-python@v5", *action_names)],
        })
    return run, {"jobs": jobs, "total_count": len(jobs)}


@pytest.mark.parametrize("field, forged", [
    ("run_id", True), ("run_id", 1.0),
    ("run_attempt", True), ("run_attempt", 1.0),
])
@pytest.mark.parametrize("job_ix", [0, 1, 2])
def test_forged_job_int_identity_never_matches_exact_run(field, forged, job_ix):
    run, jobs = _good()
    jobs["jobs"][job_ix][field] = forged
    precheck = deepcopy(jobs)
    report = inspect_exact_head_ci(run, jobs, expected_head_sha=HEAD)
    name = jobs["jobs"][job_ix]["name"]
    assert report["recorded_ci_execution_metadata_complete"] is False
    assert f"job_run_head_or_result_mismatch:{name}" in report["reason_codes"]
    assert report["full_pytest_log_attested"] is False
    assert report["broker_execution_allowed"] is False
    # In Python, True == 1 and 1.0 == 1. Value equality cannot prove
    # whether a forged JSON scalar changed its original type.
    assert type(jobs["jobs"][job_ix][field]) is type(forged)
    assert jobs == precheck


def test_plain_positive_integer_job_run_id_and_attempt_are_allowed():
    run, jobs = _good()
    result = inspect_exact_head_ci(run, jobs, expected_head_sha=HEAD)
    assert result["recorded_ci_execution_metadata_complete"] is True
    assert result["promotion_authorized"] is False


def test_strict_run_id_and_attempt_linking_does_not_change_inputs():
    run, jobs = _good()
    original_run, original_jobs = deepcopy(run), deepcopy(jobs)
    inspect_exact_head_ci(run, jobs, expected_head_sha=HEAD)
    assert (run, jobs) == (original_run, original_jobs)
