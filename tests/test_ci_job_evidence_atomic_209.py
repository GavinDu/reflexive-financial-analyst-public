"""#209: exact-head actual-runner CI metadata, never inferred CI success."""
from __future__ import annotations

import json
import os
from copy import deepcopy

import pytest

from rfa.ci_job_evidence import JOBS, inspect_exact_head_ci, main

HEAD = "a" * 40


def _snapshot():
    run = {"id": 123, "run_attempt": 2, "head_sha": HEAD,
           "status": "completed", "conclusion": "success"}
    jobs = []
    for name, action_names in JOBS.items():
        steps = ["Run actions/checkout@v6", "Run actions/setup-python@v7",
                 *action_names]
        jobs.append({
            "name": name, "head_sha": HEAD, "run_id": 123, "run_attempt": 2,
            "runner_name": f"github-hosted-runner-{name}",
            "runner_id": 1000 + len(jobs),
            "status": "completed", "conclusion": "success",
            "steps": [{"name": step, "status": "completed", "conclusion": "success"}
                      for step in steps],
        })
    return run, {"jobs": jobs, "total_count": len(jobs)}


def test_structurally_complete_metadata_never_claims_native_or_pit_attestation():
    run, jobs = _snapshot()
    old_run, old_jobs = deepcopy(run), deepcopy(jobs)
    result = inspect_exact_head_ci(run, jobs, expected_head_sha=HEAD)
    assert result["recorded_ci_execution_metadata_complete"] is True
    assert result["reason_codes"] == ["metadata_complete_log_verification_still_required"]
    assert result["full_pytest_log_attested"] is False
    assert result["nautilus_trader_2_0_0rc10_installed_attested"] is False
    assert result["vectorbt_1_2_1_installed_attested"] is False
    assert result["broker_execution_allowed"] is False
    assert result["promotion_authorized"] is False
    assert run == old_run
    assert jobs == old_jobs


@pytest.mark.parametrize("issue", [
    "zero_step", "no_runner", "wrong_job_sha", "wrong_run_sha",
    "failed_step", "missing_checkout", "missing_test", "pending_job",
    "wrong_attempt", "wrong_run_id", "duplicate_job", "missing_job",
    "failed_run", "pending_run", "empty_jobs", "missing_steps",
])
def test_each_synthetic_ci_spoof_is_rejected(issue):
    run, jobs = _snapshot()
    item = jobs["jobs"][0]
    if issue == "zero_step":
        for job in jobs["jobs"]:
            job["runner_name"] = ""
            job["steps"] = []
    elif issue == "no_runner":
        item["runner_name"] = ""
    elif issue == "wrong_job_sha":
        item["head_sha"] = "b" * 40
    elif issue == "wrong_run_sha":
        run["head_sha"] = "b" * 40
    elif issue == "failed_step":
        item["steps"][-1]["conclusion"] = "failure"
    elif issue == "missing_checkout":
        item["steps"].pop(0)
    elif issue == "missing_test":
        item["steps"].pop(-1)
    elif issue == "pending_job":
        item["status"] = "queued"
    elif issue == "wrong_attempt":
        item["run_attempt"] = 1
    elif issue == "wrong_run_id":
        item["run_id"] = 321
    elif issue == "duplicate_job":
        jobs["jobs"].append(deepcopy(item))
    elif issue == "missing_job":
        jobs["jobs"].pop(0)
    elif issue == "failed_run":
        run["conclusion"] = "failure"
    elif issue == "pending_run":
        run["status"] = "in_progress"
    elif issue == "empty_jobs":
        jobs["jobs"] = []
    elif issue == "missing_steps":
        item.pop("steps")
    result = inspect_exact_head_ci(run, jobs, expected_head_sha=HEAD)
    assert result["recorded_ci_execution_metadata_complete"] is False
    assert result["reason_codes"]
    assert result["broker_execution_allowed"] is False


@pytest.mark.parametrize("head", ["", "bad", "A" * 40, True, None, "0" * 39])
def test_invalid_requested_sha_never_attests_anything(head):
    run, jobs = _snapshot()
    with pytest.raises(ValueError, match="full lowercase SHA-1"):
        inspect_exact_head_ci(run, jobs, expected_head_sha=head)


def test_no_runner_zero_steps_reports_exact_fail_closed_diagnostics():
    run, jobs = _snapshot()
    run["conclusion"] = "failure"
    for job in jobs["jobs"]:
        job["conclusion"] = "failure"
        job["runner_name"] = ""
        job["steps"] = []
    result = inspect_exact_head_ci(run, jobs, expected_head_sha=HEAD)
    assert result["recorded_ci_execution_metadata_complete"] is False
    assert "invalid_or_unfinished_exact_head_run" in result["reason_codes"]
    for name in JOBS:
        assert f"runner_not_assigned:{name}" in result["reason_codes"]
        assert f"no_executed_steps:{name}" in result["reason_codes"]
    assert result["source_pit_attested"] is False
    assert result["independent_human_release_attested"] is False


@pytest.mark.parametrize("invalid", [["pytest"], 123, True, None, {}])
def test_unhashable_or_untyped_job_name_is_rejected_not_crash(invalid):
    run, jobs = _snapshot()
    jobs["jobs"][0]["name"] = invalid
    report = inspect_exact_head_ci(run, jobs, expected_head_sha=HEAD)
    assert report["recorded_ci_execution_metadata_complete"] is False
    assert "invalid_actions_job_inventory" in report["reason_codes"]


def test_oversized_direct_api_step_inventory_fails_closed():
    run, jobs = _snapshot()
    jobs["jobs"][0]["steps"] += [
        {"name": f"fake-extra-{i}", "status": "completed",
         "conclusion": "success"} for i in range(513)
    ]
    report = inspect_exact_head_ci(run, jobs, expected_head_sha=HEAD)
    assert report["recorded_ci_execution_metadata_complete"] is False
    assert "oversized_step_inventory:Full original pytest suite (warnings are errors)" in report["reason_codes"]


def test_extra_failed_step_cannot_hide_behind_successful_required_steps():
    run, jobs = _snapshot()
    jobs["jobs"][0]["steps"].append({
        "name": "background cleanup", "status": "completed",
        "conclusion": "failure",
    })
    result = inspect_exact_head_ci(run, jobs, expected_head_sha=HEAD)
    assert result["recorded_ci_execution_metadata_complete"] is False
    assert "recorded_failing_step:Full original pytest suite (warnings are errors)" in result["reason_codes"]


@pytest.mark.parametrize("broken", ["no_runner", "incomplete_steps", "stale_head"])
def test_installed_cli_reports_incomplete_actual_run_json(tmp_path, capsys, broken):
    run, jobs = _snapshot()
    if broken == "no_runner":
        jobs["jobs"][0]["runner_name"] = ""
    elif broken == "incomplete_steps":
        jobs["jobs"][0]["steps"] = []
    else:
        run["head_sha"] = "b" * 40
    run_path, job_path = tmp_path / "run.json", tmp_path / "jobs.json"
    run_path.write_text(json.dumps(run))
    job_path.write_text(json.dumps(jobs))
    code = main([
        "--run", str(run_path), "--jobs", str(job_path), "--head", HEAD,
    ])
    assert code == 1
    result = json.loads(capsys.readouterr().out)
    assert result["recorded_ci_execution_metadata_complete"] is False
    assert result["broker_execution_allowed"] is False


def test_cli_complete_metadata_returns_zero_but_not_native_log_attestation(tmp_path, capsys):
    run, jobs = _snapshot()
    run_path, job_path = tmp_path / "run.json", tmp_path / "jobs.json"
    run_path.write_text(json.dumps(run))
    job_path.write_text(json.dumps(jobs))
    code = main([
        "--run", str(run_path), "--jobs", str(job_path), "--head", HEAD,
    ])
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["recorded_ci_execution_metadata_complete"] is True
    assert report["full_pytest_log_attested"] is False
    assert report["promotion_authorized"] is False


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="symlink support required")
def test_local_ci_json_symlink_never_passes_as_source_custody(tmp_path):
    run, jobs = _snapshot()
    run_path, job_path = tmp_path / "run.json", tmp_path / "jobs.json"
    actual = tmp_path / "unverified-run.json"
    actual.write_text(json.dumps(run))
    run_path.symlink_to(actual)
    job_path.write_text(json.dumps(jobs))
    with pytest.raises(SystemExit) as error:
        main(["--run", str(run_path), "--jobs", str(job_path), "--head", HEAD])
    assert error.value.code == 2


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO support required")
def test_local_ci_json_fifo_does_not_block_waiting_for_writer(tmp_path):
    run, _ = _snapshot()
    run_path, pipe_path = tmp_path / "run.json", tmp_path / "jobs.json"
    run_path.write_text(json.dumps(run))
    os.mkfifo(pipe_path)
    with pytest.raises(SystemExit) as error:
        main(["--run", str(run_path), "--jobs", str(pipe_path), "--head", HEAD])
    assert error.value.code == 2


def test_local_ci_json_beyond_four_megabytes_fails_before_parse(tmp_path):
    run, _ = _snapshot()
    run_path, huge_path = tmp_path / "run.json", tmp_path / "jobs.json"
    run_path.write_text(json.dumps(run))
    with huge_path.open("wb") as file:
        file.truncate(4 * 1024 * 1024 + 1)
    with pytest.raises(SystemExit) as error:
        main(["--run", str(run_path), "--jobs", str(huge_path), "--head", HEAD])
    assert error.value.code == 2


@pytest.mark.parametrize("job_name,missing_step", [
    ("Full original pytest suite (warnings are errors)", "verify exact cpython interpreter"),
    ("Native NautilusTrader 2.0.0rc10", "verify exact native engine version"),
    ("Cross-engine comparison on identical synthetic inputs", "verify exact native engine versions"),
])
def test_runtime_and_native_version_verification_steps_are_mandatory(job_name, missing_step):
    """Version checks must exist as executed steps, not only CI job names."""
    run, jobs = _snapshot()
    job = next(item for item in jobs["jobs"] if item["name"] == job_name)
    job["steps"] = [
        step for step in job["steps"]
        if step["name"].casefold() != missing_step
    ]
    report = inspect_exact_head_ci(run, jobs, expected_head_sha=HEAD)
    assert report["recorded_ci_execution_metadata_complete"] is False
    assert f"required_step_missing:{job_name}:{missing_step}" in report["reason_codes"]
    assert report["broker_execution_allowed"] is False


def test_genuine_step_names_without_log_attestation_never_certify_python_or_engines():
    """The offline checker deliberately cannot attest what actually ran."""
    run, jobs = _snapshot()
    report = inspect_exact_head_ci(run, jobs, expected_head_sha=HEAD)
    assert report["recorded_ci_execution_metadata_complete"] is True
    assert report["full_pytest_log_attested"] is False
    assert report["nautilus_trader_2_0_0rc10_installed_attested"] is False
    assert report["vectorbt_1_2_1_installed_attested"] is False
    assert report["promotion_authorized"] is False


@pytest.mark.parametrize("spoofed_runner_id", [None, 0, -1, True, False, "123", 1.5])
def test_fake_runner_name_cannot_mask_zero_or_untyped_runner_id(spoofed_runner_id):
    run, jobs = _snapshot()
    job = jobs["jobs"][0]
    assert job["runner_name"]
    job["runner_id"] = spoofed_runner_id
    report = inspect_exact_head_ci(run, jobs, expected_head_sha=HEAD)
    assert report["recorded_ci_execution_metadata_complete"] is False
    assert f"invalid_runner_id:{job['name']}" in report["reason_codes"]
    assert report["broker_execution_allowed"] is False


def test_positive_runner_identity_required_on_every_native_and_core_job():
    run, jobs = _snapshot()
    assert inspect_exact_head_ci(
        run, jobs, expected_head_sha=HEAD,
    )["recorded_ci_execution_metadata_complete"] is True
    for job in jobs["jobs"]:
        broken = deepcopy(jobs)
        candidate = next(item for item in broken["jobs"] if item["name"] == job["name"])
        candidate.pop("runner_id")
        report = inspect_exact_head_ci(run, broken, expected_head_sha=HEAD)
        assert report["recorded_ci_execution_metadata_complete"] is False
        assert f"invalid_runner_id:{job['name']}" in report["reason_codes"]


def test_missing_core_test_step_never_counts_as_complete_ci():
    run, jobs = _snapshot()
    core = next(job for job in jobs["jobs"] if job["name"] == "Full original pytest suite (warnings are errors)")
    core["steps"] = [step for step in core["steps"] if
                     step["name"] != "run complete test suite without warning suppression"]
    report = inspect_exact_head_ci(run, jobs, expected_head_sha=HEAD)
    assert report["recorded_ci_execution_metadata_complete"] is False
    assert ("required_step_missing:Full original pytest suite (warnings are errors):"
            "run complete test suite without warning suppression"
            in report["reason_codes"])
