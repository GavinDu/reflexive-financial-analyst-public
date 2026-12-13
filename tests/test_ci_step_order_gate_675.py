"""#675: the real required-job CI metadata gate must reject reordered steps."""
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from rfa.ci_job_evidence import CHECKOUT_STEPS, JOBS, inspect_exact_head_ci
from rfa.ci_step_order import required_steps_in_order

HEAD = "a" * 40


def _valid():
    run = {"id": 123, "run_attempt": 2, "head_sha": HEAD,
           "status": "completed", "conclusion": "success"}
    jobs = []
    for name, sequence in JOBS.items():
        jobs.append({
            "name": name, "head_sha": HEAD, "run_id": 123, "run_attempt": 2,
            "runner_name": "github-hosted-runner",
            "runner_id": len(jobs) + 1000,
            "status": "completed", "conclusion": "success",
            "steps": [{"name": label, "status": "completed", "conclusion": "success"}
                      for label in ("Run actions/checkout@v6",
                                    "Run actions/setup-python@v7", *sequence)],
        })
    return run, {"jobs": jobs, "total_count": len(jobs)}


def _report(run, jobs):
    return inspect_exact_head_ci(run, jobs, expected_head_sha=HEAD)


def test_complete_in_source_workflow_order_is_only_metadata_success():
    run, jobs = _valid()
    old = deepcopy(jobs)
    report = _report(run, jobs)
    assert report["recorded_ci_execution_metadata_complete"] is True
    assert report["full_pytest_log_attested"] is False
    assert report["nautilus_trader_2_0_0rc10_installed_attested"] is False
    assert report["vectorbt_1_2_1_installed_attested"] is False
    assert report["broker_execution_allowed"] is False
    assert jobs == old


@pytest.mark.parametrize("job_name", tuple(JOBS))
@pytest.mark.parametrize("swap", [(0, 1), (0, 3), (2, 3), (-2, -1)])
def test_each_required_job_rejects_shuffled_completed_success_steps(job_name, swap):
    run, jobs = _valid()
    job = next(j for j in jobs["jobs"] if j["name"] == job_name)
    first, second = swap
    job["steps"][first], job["steps"][second] = (
        job["steps"][second], job["steps"][first])
    report = _report(run, jobs)
    assert report["recorded_ci_execution_metadata_complete"] is False
    assert f"required_step_order_mismatch:{job_name}" in report["reason_codes"]
    assert report["promotion_authorized"] is False


def test_optional_completed_step_interleaved_does_not_fail_required_order():
    run, jobs = _valid()
    for job in jobs["jobs"]:
        job["steps"].insert(3, {"name": "optional cache", "status": "completed",
                                "conclusion": "skipped"})
    assert _report(run, jobs)["recorded_ci_execution_metadata_complete"] is True


def test_required_steps_match_main_workflow_in_order():
    """JOBS must name real jobs and steps of the workflow, in source order."""
    workflow = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / ".github/workflows/tests.yml")
        .read_text(encoding="utf-8"))
    by_name = {job["name"]: job for job in workflow["jobs"].values()}
    for name, required in JOBS.items():
        assert name in by_name
        source = [
            (step.get("name") or f"Run {step['uses']}").strip().casefold()
            for step in by_name[name]["steps"]
        ]
        assert required_steps_in_order(
            [{"name": label} for label in source],
            (*CHECKOUT_STEPS, *required),
        )
