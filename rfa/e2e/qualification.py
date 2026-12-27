"""Exact-HEAD GitHub Actions qualification receipt validation."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

SHA_RE = re.compile(r"^[0-9a-f]{40}$")
EXPECTED_WORKFLOW_PATH = ".github/workflows/tests.yml"
REQUIRED_QUALIFICATION_JOBS = (
    "Python 3.13.18 and dependency validation",
    "Full Ruff lint gate",
    "Python compilation",
    "Full original pytest suite (warnings are errors)",
    "Offline synthetic application and RFA document E2E",
    "Native VectorBT 1.2.1",
    "Native NautilusTrader 2.0.0rc10",
    "Cross-engine comparison on identical synthetic inputs",
    "Quant accounting and reconciliation",
    "Rust core and Python parity",
    "Dependency security audit",
    "Lean proofs and Python parity",
    "Package build and clean installation",
)
OPTIONAL_QUALIFICATION_JOBS = (
    "Exact-HEAD qualification and evidence archive",
)
REQUIRED_QUALIFICATION_STEPS = {
    "Python 3.13.18 and dependency validation": (
        "Verify exact CPython interpreter",
        "Install core application and test dependencies",
        "Verify package metadata and entry points",
    ),
    "Full Ruff lint gate": (
        "Verify exact CPython interpreter",
        "Enforce full repository lint",
    ),
    "Python compilation": (
        "Verify exact CPython interpreter",
        "Compile every project package and test",
    ),
    "Full original pytest suite (warnings are errors)": (
        "Verify exact CPython interpreter",
        "Run complete test suite without warning suppression",
    ),
    "Offline synthetic application and RFA document E2E": (
        "Verify exact CPython interpreter",
        "Run documented offline E2E runner",
    ),
    "Native VectorBT 1.2.1": (
        "Verify exact CPython interpreter",
        "Verify exact native engine version",
        "Execute actual VectorBT order and fill path",
    ),
    "Native NautilusTrader 2.0.0rc10": (
        "Verify exact CPython interpreter",
        "Verify exact native engine version",
        "Execute native v2 engine, clock, order, fee and accounting tests",
    ),
    "Cross-engine comparison on identical synthetic inputs": (
        "Verify exact CPython interpreter",
        "Verify exact native engine versions",
        "Run same-input cross-engine comparisons",
    ),
    "Quant accounting and reconciliation": (
        "Verify exact CPython interpreter",
        "Reconcile cash, positions, fees, fills and paper-only constraints",
    ),
    "Rust core and Python parity": (
        "Verify exact CPython interpreter",
        "Check, lint and test the Rust workspace",
        "Build and install the project",
        "Run Python and Rust parity tests",
    ),
    "Dependency security audit": (
        "Verify exact CPython interpreter",
        "Audit resolved installed dependencies",
        "Audit the Rust dependencies",
    ),
    "Lean proofs and Python parity": (
        "Verify exact CPython interpreter",
        "Download Lean and check its hash",
        "Prove the hypothesis rules",
        "Compare the proved rules with the Python code",
    ),
    "Package build and clean installation": (
        "Verify exact CPython interpreter",
        "Build wheel and source distribution",
        "Install wheel into isolated target and inspect entry points",
    ),
}
MAX_WORKFLOW_ATTEMPTS = 3
SUCCESS = {"success"}
KNOWN_CONCLUSIONS = {
    "success",
    "failure",
    "cancelled",
    "skipped",
    "neutral",
    "timed_out",
    "action_required",
    "stale",
}
KNOWN_STATUSES = {
    "queued",
    "in_progress",
    "completed",
    "waiting",
    "requested",
    "pending",
}


def qualify_receipt(
    receipt: dict[str, Any],
    *,
    expected_sha: str,
    required_jobs: tuple[str, ...],
    required_steps: dict[str, tuple[str, ...]] | None = None,
    expected_run_id: int | None = None,
    expected_attempt: int | None = None,
) -> dict[str, Any]:
    """Fail closed on stale identity, incomplete pages, missing jobs or steps."""
    failures: list[str] = []
    required_steps = required_steps or {}
    if not SHA_RE.fullmatch(expected_sha):
        failures.append("expected target SHA is malformed")
    if receipt.get("head_sha") != expected_sha:
        failures.append("workflow head SHA does not match exact target SHA")
    if receipt.get("checkout_sha") != expected_sha:
        failures.append("checked-out source SHA does not match exact target SHA")
    if receipt.get("workflow_path") != EXPECTED_WORKFLOW_PATH:
        failures.append("workflow definition path is missing or unexpected")
    for key in ("workflow_sha",):
        if not isinstance(receipt.get(key), str) or not SHA_RE.fullmatch(receipt[key]):
            failures.append(f"{key} is missing or malformed")
    for key in ("workflow_id", "run_id", "attempt"):
        if type(receipt.get(key)) is not int or receipt[key] <= 0:
            failures.append(f"{key} is missing or invalid")
    if expected_run_id is not None:
        if type(expected_run_id) is not int or expected_run_id <= 0:
            failures.append("expected workflow run ID is invalid")
        elif receipt.get("run_id") != expected_run_id:
            failures.append("workflow run ID does not match expected run ID")
    if expected_attempt is not None:
        if type(expected_attempt) is not int or expected_attempt <= 0:
            failures.append("expected workflow attempt is invalid")
        elif receipt.get("attempt") != expected_attempt:
            failures.append("workflow attempt does not match expected attempt")
    if (
        type(receipt.get("attempt")) is int
        and receipt["attempt"] > MAX_WORKFLOW_ATTEMPTS
    ):
        failures.append(
            f"workflow attempt exceeds maximum of {MAX_WORKFLOW_ATTEMPTS}"
        )
    repository = receipt.get("repository")
    if (
        not isinstance(repository, str)
        or repository.count("/") != 1
        or any(character.isspace() for character in repository)
        or any(not component for component in repository.split("/"))
    ):
        failures.append("repository identity is missing or malformed")
    if not isinstance(receipt.get("branch"), str) or not receipt["branch"]:
        failures.append("branch identity is missing")
    if not isinstance(receipt.get("event"), str) or not receipt["event"]:
        failures.append("event identity is missing")
    pagination = receipt.get("pagination")
    if (
        not isinstance(pagination, dict)
        or pagination.get("complete") is not True
        or type(pagination.get("reported_total")) is not int
        or type(pagination.get("retrieved_total")) is not int
        or pagination["reported_total"] != pagination["retrieved_total"]
        or pagination["retrieved_total"] < 1
        or type(pagination.get("page_count")) is not int
        or pagination["page_count"] < 1
    ):
        failures.append("job pagination is incomplete or inconsistent")
    jobs = receipt.get("jobs")
    if not isinstance(jobs, list):
        failures.append("job inventory is missing")
        jobs = []
    ids = [job.get("id") for job in jobs if isinstance(job, dict)]
    if (
        len(ids) != len(jobs)
        or len(ids) != len(set(ids))
        or any(type(value) is not int or value <= 0 for value in ids)
    ):
        failures.append("job inventory contains malformed or duplicate IDs")
    declared_required = receipt.get("required_jobs")
    declared_optional = receipt.get("optional_jobs")
    if not isinstance(declared_required, list) or set(declared_required) != set(
        required_jobs
    ):
        failures.append("required job classification is missing or inconsistent")
    if (
        not isinstance(declared_optional, list)
        or any(not isinstance(name, str) or not name for name in declared_optional)
        or len(declared_optional) != len(set(declared_optional))
        or set(declared_optional) & set(required_jobs)
    ):
        failures.append(
            "optional job classification is malformed or overlaps required jobs"
        )
    actual_job_names = [
        job.get("name") for job in jobs if isinstance(job, dict)
    ]
    declared_names = set(declared_required or ()) | set(declared_optional or ())
    if (
        len(actual_job_names) != len(set(actual_job_names))
        or set(actual_job_names) != declared_names
    ):
        failures.append("job inventory does not match declared required/optional jobs")
    by_name: dict[str, list[dict[str, Any]]] = {}
    for job in jobs:
        if not isinstance(job, dict):
            continue
        name = job.get("name")
        if isinstance(name, str) and name:
            by_name.setdefault(name, []).append(job)
        else:
            failures.append("job inventory contains a missing or malformed name")
        if job.get("required") is not (name in required_jobs):
            failures.append(f"job required/optional classification is invalid: {name}")
        if type(job.get("id")) is not int or job["id"] <= 0:
            failures.append(f"job has invalid ID: {name}")
        status = job.get("status")
        if status not in KNOWN_STATUSES:
            failures.append(f"job has unknown status: {name}")
        conclusion = job.get("conclusion")
        if conclusion is not None and conclusion not in KNOWN_CONCLUSIONS:
            failures.append(f"job has unknown conclusion: {name}")
        if status == "completed" and conclusion is None:
            failures.append(f"completed job has no conclusion: {name}")
        steps = job.get("steps")
        if steps is not None:
            if not isinstance(steps, list):
                failures.append(f"job step inventory is malformed: {name}")
            else:
                step_numbers = [
                    step.get("number") for step in steps if isinstance(step, dict)
                ]
                step_names = [
                    step.get("name") for step in steps if isinstance(step, dict)
                ]
                if (
                    len(step_numbers) != len(steps)
                    or len(step_numbers) != len(set(step_numbers))
                    or any(
                        type(value) is not int or value <= 0 for value in step_numbers
                    )
                    or len(step_names) != len(set(step_names))
                ):
                    failures.append(
                        f"job step inventory has malformed or duplicate IDs/names: {name}"
                    )
                for step in steps:
                    if not isinstance(step, dict):
                        failures.append(f"job contains malformed step: {name}")
                        continue
                    if not isinstance(step.get("name"), str) or not step["name"]:
                        failures.append(
                            f"job contains step with missing or malformed name: {name}"
                        )
                    if type(step.get("number")) is not int or step["number"] <= 0:
                        failures.append(f"job contains step with invalid ID: {name}")
                    if step.get("status") not in KNOWN_STATUSES:
                        failures.append(
                            f"job contains step with unknown status: {name}"
                        )
                    step_conclusion = step.get("conclusion")
                    if (
                        step_conclusion is not None
                        and step_conclusion not in KNOWN_CONCLUSIONS
                    ):
                        failures.append(
                            f"job contains step with unknown conclusion: {name}"
                        )
    for name in required_jobs:
        matches = by_name.get(name, [])
        if len(matches) != 1:
            failures.append(f"required job missing or duplicated: {name}")
            continue
        job = matches[0]
        if job.get("status") != "completed" or job.get("conclusion") not in SUCCESS:
            failures.append(
                f"required job did not succeed: {name} ({job.get('conclusion')})"
            )
        steps = job.get("steps")
        if not isinstance(steps, list):
            failures.append(f"required job has no step inventory: {name}")
            continue
        step_ids = [step.get("number") for step in steps if isinstance(step, dict)]
        if len(step_ids) != len(steps) or len(step_ids) != len(set(step_ids)):
            failures.append(
                f"step inventory contains malformed or duplicate IDs: {name}"
            )
        by_step = {step.get("name"): step for step in steps if isinstance(step, dict)}
        for step_name in required_steps.get(name, ()):
            step = by_step.get(step_name)
            if step is None:
                failures.append(f"required step missing: {name}/{step_name}")
            elif (
                step.get("status") != "completed"
                or step.get("conclusion") not in SUCCESS
            ):
                failures.append(
                    f"required step did not succeed: {name}/{step_name} "
                    f"({step.get('conclusion')})"
                )
    return {
        "schema": "rfa-e2e-qualification/1",
        "qualified": not failures,
        "target_sha": expected_sha,
        "run_id": receipt.get("run_id"),
        "attempt": receipt.get("attempt"),
        "selected_attempt": receipt.get("attempt"),
        "required_jobs": list(required_jobs),
        "optional_jobs": list(receipt.get("optional_jobs", [])),
        "failures": failures,
    }


def receipt_from_github(
    run: dict[str, Any], pages: list[dict[str, Any]], *, workflow_sha: str
) -> dict[str, Any]:
    """Flatten gh-api paginated job responses and attest pagination completeness."""
    if not isinstance(pages, list) or not pages:
        raise ValueError("GitHub job pages are missing")
    jobs: list[dict[str, Any]] = []
    totals = set()
    for page in pages:
        if not isinstance(page, dict) or not isinstance(page.get("jobs"), list):
            raise TypeError("GitHub jobs page must be an object with a jobs list")
        if type(page.get("total_count")) is int:
            totals.add(page["total_count"])
        jobs.extend(page["jobs"])
    total = next(iter(totals)) if len(totals) == 1 else -1
    complete = total >= 0 and total == len(jobs)
    return {
        "repository": run.get("repository", {}).get("full_name")
        if isinstance(run.get("repository"), dict)
        else run.get("repository"),
        "branch": run.get("head_branch"),
        "head_sha": run.get("head_sha"),
        "checkout_sha": run.get("checkout_sha", run.get("head_sha")),
        "workflow_id": run.get("workflow_id"),
        "run_id": run.get("id"),
        "attempt": run.get("run_attempt"),
        "event": run.get("event"),
        "workflow_sha": workflow_sha,
        "workflow_path": run.get("path"),
        "pagination": {
            "complete": complete,
            "reported_total": total,
            "retrieved_total": len(jobs),
            "page_count": len(pages),
        },
        "jobs": jobs,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--expected-sha", required=True)
    parser.add_argument("--expected-run-id", type=int)
    parser.add_argument("--expected-attempt", type=int)
    parser.add_argument("--output", required=True)
    parser.add_argument("--required-job", action="append", default=[])
    parser.add_argument(
        "--required-step",
        action="append",
        default=[],
        help="Required step as JOB=STEP_NAME",
    )
    args = parser.parse_args(argv)
    receipt = json.loads(Path(args.receipt).read_text(encoding="utf-8"))
    step_map: dict[str, list[str]] = {}
    for item in args.required_step:
        if "=" not in item:
            parser.error("--required-step must be JOB=STEP_NAME")
        job, step = item.split("=", 1)
        step_map.setdefault(job, []).append(step)
    result = qualify_receipt(
        receipt,
        expected_sha=args.expected_sha,
        required_jobs=tuple(args.required_job),
        required_steps={name: tuple(steps) for name, steps in step_map.items()},
        expected_run_id=args.expected_run_id,
        expected_attempt=args.expected_attempt,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, sort_keys=True))
    return 0 if result["qualified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
