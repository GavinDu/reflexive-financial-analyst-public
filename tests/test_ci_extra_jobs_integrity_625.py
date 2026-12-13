"""A complete exact-head CI inventory cannot ignore any extra job's failure.

Extra jobs are genuine run evidence, not an opportunity to omit unsuccessful
runs while the 3 required jobs report success. No native E2E is claimed.
"""
from copy import deepcopy

import pytest
from test_ci_job_identity_617 import HEAD, _good

from rfa.ci_job_evidence import inspect_exact_head_ci


def extra(*, name="optional audit", status="completed", conclusion="success"):
    return {
        "name": name, "run_id": 1, "run_attempt": 1, "head_sha": HEAD,
        "status": status, "conclusion": conclusion,
        "runner_name": "verified-runner", "runner_id": 91,
        "steps": [{"name": "Run extra audit", "status": "completed", "conclusion": "success"}],
    }


def inspect(extra_job):
    run, payload = _good()
    payload["jobs"].append(extra_job)
    payload["total_count"] = len(payload["jobs"])
    before = deepcopy((run, payload))
    result = inspect_exact_head_ci(run, payload, expected_head_sha=HEAD)
    assert (run, payload) == before
    assert result["promotion_authorized"] is False
    assert result["broker_execution_allowed"] is False
    assert result["full_pytest_log_attested"] is False
    return result


@pytest.mark.parametrize("status,conclusion", [
    ("completed", "failure"), ("completed", "cancelled"),
    ("in_progress", None), ("queued", None),
    ("completed", None), ("completed", "timed_out"),
])
def test_unrequired_failed_or_unfinished_job_cannot_claim_complete(status, conclusion):
    result = inspect(extra(status=status, conclusion=conclusion))
    assert result["recorded_ci_execution_metadata_complete"] is False
    assert "invalid_or_unfinished_optional_job" in result["reason_codes"]


@pytest.mark.parametrize("field,value", [
    ("run_id", 2), ("run_attempt", 2), ("head_sha", "b" * 40),
    ("run_id", True), ("run_attempt", 1.0),
])
def test_unrequired_stale_or_forged_run_identity_cannot_pass(field, value):
    job = extra()
    job[field] = value
    result = inspect(job)
    assert result["recorded_ci_execution_metadata_complete"] is False
    assert "invalid_or_unfinished_optional_job" in result["reason_codes"]


@pytest.mark.parametrize("mutate", [
    lambda job: job.pop("steps"),
    lambda job: job["steps"].clear(),
    lambda job: job.__setitem__("runner_name", ""),
    lambda job: job.__setitem__("runner_id", 0),
    lambda job: job["steps"][0].__setitem__("conclusion", "failure"),
    lambda job: job["steps"][0].__setitem__("status", "in_progress"),
    lambda job: job["steps"].append(dict(job["steps"][0])),
])
def test_optional_job_runner_or_steps_must_be_auditable(mutate):
    job = extra()
    mutate(job)
    result = inspect(job)
    assert result["recorded_ci_execution_metadata_complete"] is False
    assert "invalid_or_unfinished_optional_job" in result["reason_codes"]


def test_valid_extra_success_job_is_metadata_not_native_execution():
    result = inspect(extra())
    assert result["recorded_ci_execution_metadata_complete"] is True
    assert result["nautilus_trader_2_0_0rc10_installed_attested"] is False


def test_legitimate_skipped_optional_job_needs_link_but_no_runner():
    job = extra(status="completed", conclusion="skipped")
    job.update(runner_name=None, runner_id=None, steps=[])
    result = inspect(job)
    assert result["recorded_ci_execution_metadata_complete"] is True
    assert result["vectorbt_1_2_1_installed_attested"] is False


def test_unrecognized_minimal_job_is_no_longer_metadata_evidence():
    result = inspect({"name": "optional telemetry"})
    assert result["recorded_ci_execution_metadata_complete"] is False
    assert "invalid_or_unfinished_optional_job" in result["reason_codes"]
