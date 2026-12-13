"""Offline GitHub Actions metadata integrity gate; never a release approval.

Real GitHub API run/jobs JSON is an input to this checker, not a security
signature. A successful headline without an assigned runner and completed
checkout/setup/install/test steps is *not* executed CI evidence. Native package
versions and the full pytest transcript require separate immutable job logs.
"""
from __future__ import annotations

import json
from typing import Any

from rfa.ci_step_order import required_steps_in_order
from rfa.source_files import read_regular_source

# Require metadata for the *version verification steps*, not merely an
# installation that could silently resolve a different Python/engine build.
# A passing step name is still only self-reported metadata: independent
# immutable logs are mandatory before calling interpreter/native installs
# attested. Keys are the job display names GitHub reports for main's
# .github/workflows/tests.yml; tests keep this table in step with that file.
JOBS = {
    "Full original pytest suite (warnings are errors)": (
        "verify exact cpython interpreter",
        "install application and test dependencies",
        "run complete test suite without warning suppression",
    ),
    "Native VectorBT 1.2.1": (
        "verify exact cpython interpreter",
        "install native vectorbt",
        "verify exact native engine version",
        "execute actual vectorbt order and fill path",
    ),
    "Native NautilusTrader 2.0.0rc10": (
        "verify exact cpython interpreter",
        "install native nautilustrader 2.x",
        "verify exact native engine version",
        "execute native v2 engine, clock, order, fee and accounting tests",
    ),
    "Cross-engine comparison on identical synthetic inputs": (
        "verify exact cpython interpreter",
        "install all native comparison engines",
        "verify exact native engine versions",
        "run same-input cross-engine comparisons",
    ),
}
CHECKOUT_STEPS = ("run actions/checkout@v6", "run actions/setup-python@v7")
_MAX_JSON_BYTES = 4 * 1024 * 1024


def _complete_optional_job(job: dict, *, head: str, run_id: int,
                           attempt: int) -> bool:
    """Require real run linkage and successful/intentional skipped extra jobs.

    Unrecognized jobs may not contradict a reported complete successful run.
    A skipped job has no mandatory runner or executed steps, while a successful
    extra job must provide genuine recorded runner assignment and step states.
    This is self-reported metadata, never proof of native execution.
    """
    name = job.get("name")
    if (type(name) is not str or not 0 < len(name) <= 256
            or type(job.get("head_sha")) is not str
            or job.get("head_sha") != head
            or type(job.get("run_id")) is not int or job.get("run_id") != run_id
            or type(job.get("run_attempt")) is not int
            or job.get("run_attempt") != attempt
            or type(job.get("status")) is not str
            or job.get("status") != "completed"
            or type(job.get("conclusion")) is not str
            or job.get("conclusion") not in ("success", "skipped")):
        return False
    successful = job["conclusion"] == "success"
    steps = job.get("steps", [] if not successful else None)
    if type(steps) is not list or len(steps) > 512 or (successful and not steps):
        return False
    if successful and (type(job.get("runner_name")) is not str
                       or not job["runner_name"].strip()
                       or type(job.get("runner_id")) is not int
                       or job["runner_id"] <= 0):
        return False
    seen: set[str] = set()
    for step in steps:
        if type(step) is not dict or type(step.get("name")) is not str:
            return False
        name = step["name"].strip().casefold()
        if not name or len(name) > 256 or name in seen:
            return False
        seen.add(name)
        if (type(step.get("status")) is not str
                or step["status"] != "completed"
                or type(step.get("conclusion")) is not str
                or step["conclusion"] not in ("success", "skipped")):
            return False
    return True


def inspect_exact_head_ci(
    run: dict[str, Any], jobs_payload: dict[str, Any], *, expected_head_sha: str,
) -> dict[str, Any]:
    """Check completeness of recorded execution metadata on a *single* HEAD.

    Even a passing result only establishes **self-reported metadata**. Neither
    installed package versions nor source-truth or model-risk approval follows.
    """
    failures: list[str] = []
    if (type(expected_head_sha) is not str or len(expected_head_sha) != 40
            or any(char not in "0123456789abcdef" for char in expected_head_sha)):
        raise ValueError("expected HEAD must be a full lowercase SHA-1")
    if type(run) is not dict or type(jobs_payload) is not dict:
        raise ValueError("GitHub run and jobs payloads must be plain builtin dicts")
    attempt = run.get("run_attempt")
    run_id = run.get("id")
    if (type(run.get("head_sha")) is not str
            or run.get("head_sha") != expected_head_sha
            or type(run.get("status")) is not str or run.get("status") != "completed"
            or type(run.get("conclusion")) is not str
            or run.get("conclusion") != "success"
            or type(attempt) is not int or attempt < 1
            or type(run_id) is not int or run_id < 1):
        failures.append("invalid_or_unfinished_exact_head_run")
    raw_jobs = jobs_payload.get("jobs")
    # GitHub's job listing is paginated. Without a trusted exact integer
    # total_count matching the supplied jobs, a partial page can falsely
    # attest the required jobs while omitting other recorded run attempts.
    count = jobs_payload.get("total_count")
    if (type(raw_jobs) is not list or len(raw_jobs) > 500
            or type(count) is not int or count != len(raw_jobs)):
        failures.append("invalid_actions_job_inventory")
        raw_jobs = []
    by_name: dict[str, list[dict]] = {name: [] for name in JOBS}
    for job in raw_jobs:
        if type(job) is not dict:
            failures.append("invalid_actions_job_inventory")
        else:
            label = job.get("name")
            if type(label) is not str:
                failures.append("invalid_actions_job_inventory")
            elif label in by_name:
                by_name[label].append(job)
            elif not _complete_optional_job(
                    job, head=expected_head_sha, run_id=run_id,
                    attempt=attempt):
                failures.append("invalid_or_unfinished_optional_job")
    for name, required_names in JOBS.items():
        matched = by_name[name]
        if len(matched) != 1:
            failures.append(f"missing_or_duplicate_job:{name}")
            continue
        job = matched[0]
        # Python considers True == 1 and 1.0 == 1. Exact numeric identity
        # from GitHub must not be satisfied by bool or float JSON tokens.
        if (type(job.get("head_sha")) is not str
                or job.get("head_sha") != expected_head_sha
                or type(job.get("run_id")) is not int
                or job.get("run_id") != run_id
                or type(job.get("run_attempt")) is not int
                or job.get("run_attempt") != attempt
                or type(job.get("status")) is not str or job.get("status") != "completed"
                or type(job.get("conclusion")) is not str
                or job.get("conclusion") != "success"):
            failures.append(f"job_run_head_or_result_mismatch:{name}")
        runner = job.get("runner_name")
        if type(runner) is not str or not runner.strip():
            failures.append(f"runner_not_assigned:{name}")
        # GitHub-hosted runners have a positive assigned runner_id. A
        # decorative runner_name beside runner_id=0/null is not assignment.
        assigned_id = job.get("runner_id")
        if type(assigned_id) is not int or assigned_id <= 0:
            failures.append(f"invalid_runner_id:{name}")
        raw_steps = job.get("steps")
        if type(raw_steps) is not list or not raw_steps:
            failures.append(f"no_executed_steps:{name}")
            continue
        if len(raw_steps) > 512:
            failures.append(f"oversized_step_inventory:{name}")
            continue
        steps: dict[str, dict] = {}
        for step in raw_steps:
            if type(step) is not dict or type(step.get("name")) is not str:
                failures.append(f"malformed_step:{name}")
                continue
            key = step["name"].strip().casefold()
            if key in steps:
                failures.append(f"duplicate_step_name:{name}")
            # A successful job headline must not hide a cancelled, timed-out
            # or unfinished recorded step. A genuinely skipped *optional*
            # step is allowed; required steps are separately checked for
            # completed success below.
            if (type(step.get("status")) is not str
                    or type(step.get("conclusion")) is not str):
                failures.append(f"recorded_unfinished_or_non_successful_step:{name}")
            elif step.get("conclusion") == "failure":
                failures.append(f"recorded_failing_step:{name}")
            elif (step.get("status") != "completed"
                  or step.get("conclusion") not in ("success", "skipped")):
                failures.append(f"recorded_unfinished_or_non_successful_step:{name}")
            steps[key] = step
        expected_names = (
            *CHECKOUT_STEPS,
            *required_names,
        )
        for required in expected_names:
            step = steps.get(required)
            if step is None:
                failures.append(f"required_step_missing:{name}:{required}")
            elif step.get("status") != "completed" or step.get("conclusion") != "success":
                failures.append(f"required_step_not_successful:{name}:{required}")
        # GitHub job steps are ordered source records. Success labels in
        # shuffled order (tests before checkout/install, verification after
        # execution) are not even internally consistent CI metadata.
        if (all(required in steps for required in expected_names)
                and not required_steps_in_order(raw_steps, expected_names)):
                failures.append(f"required_step_order_mismatch:{name}")
    return {
        "schema": "rfa/ci-execution-metadata/1",
        "expected_head_sha": expected_head_sha,
        "required_job_names": sorted(JOBS),
        "recorded_ci_execution_metadata_complete": not failures,
        "reason_codes": sorted(set(failures)) or ["metadata_complete_log_verification_still_required"],
        "full_pytest_log_attested": False,
        "ruff_log_attested": False,
        "nautilus_trader_2_0_0rc10_installed_attested": False,
        "vectorbt_1_2_1_installed_attested": False,
        "source_pit_attested": False,
        "independent_human_release_attested": False,
        "broker_execution_allowed": False,
        "promotion_authorized": False,
    }


def _bounded_json(path: str) -> dict:
    # Consume one verified local snapshot through the existing bounded
    # no-follow, nonblocking regular-file descriptor. This still is NOT
    # independently authenticated original GitHub Actions evidence.
    raw = read_regular_source(
        path, context="local GitHub CI metadata", max_bytes=_MAX_JSON_BYTES,
    )
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise ValueError("CI JSON evidence must be a mapping")  # noqa: TRY004
    return result

def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Fail closed on GitHub CI job metadata")
    parser.add_argument("--run", required=True, help="saved GitHub Actions run JSON")
    parser.add_argument("--jobs", required=True, help="saved GitHub Actions jobs JSON")
    parser.add_argument("--head", required=True, help="expected 40-character commit SHA")
    args = parser.parse_args(argv)
    try:
        report = inspect_exact_head_ci(
            _bounded_json(args.run), _bounded_json(args.jobs),
            expected_head_sha=args.head,
        )
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        parser.exit(2, f"invalid CI evidence input: {exc}\n")
    print(json.dumps(report, sort_keys=True))
    return 0 if report["recorded_ci_execution_metadata_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
