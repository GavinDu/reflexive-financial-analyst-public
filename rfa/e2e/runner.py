"""Clean-room, offline synthetic application E2E runner."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import uuid
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from threading import Thread
from typing import Any

from rfa.e2e.archive import create_archive, verify_archive
from rfa.e2e.fixtures import (
    DEFAULT_ASOF,
    FIXTURE_SEED,
    build_fixture,
    canonical_fixture_bytes,
    canonical_fixture_sha256,
)
from rfa.e2e.offline import install_offline_network_guard
from rfa.operations.observability import (
    OperationsLedger,
    RunReceipt,
    make_run_receipt,
    verify_run_bundle,
    verify_run_receipt,
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


MAX_SUBPROCESS_TIMEOUT = 900
PACKAGE_VERSION_NAMES = (
    "reflexive-financial-analyst",
    "numpy",
    "pandas",
    "pydantic",
    "pgmpy",
    "google-genai",
    "networkx",
    "scipy",
    "yfinance",
    "fredapi",
    "PyYAML",
    "openai",
    "pytest",
    "pytest-cov",
    "ruff",
    "vectorbt",
    "nautilus_trader",
)
BASE_REQUIRED_EVIDENCE = {
    "fixture.json",
    "expected-output.json",
    "market-output.json",
    "rfa-question.stdout",
    "rfa-question.stderr",
    "rfa-answer.stdout",
    "rfa-answer.stderr",
    "rfa-document.json",
    "paper-only-gate.stdout",
    "paper-only-gate.stderr",
    "paper-only-gate.json",
    "synthetic-app.stdout",
    "synthetic-app.stderr",
    "execution.json",
    "environment.json",
    "run-receipt.json",
    "operations-run-bundle.json",
}
WORKFLOW_REQUIRED_EVIDENCE = {
    "workflow-evidence.json",
    "workflow-receipt.json",
    "jobs.json",
    "qualification.json",
}
CI_TEST_REQUIRED_EVIDENCE = {
    "test-evidence/pytest-full-output.txt",
    "test-evidence/coverage.xml",
    "test-evidence/vectorbt-output.txt",
    "test-evidence/vectorbt-version.json",
    "test-evidence/nautilus-output.txt",
    "test-evidence/nautilus-version.json",
    "test-evidence/cross-engine-output.txt",
    "test-evidence/quant-accounting-output.txt",
    "test-evidence/dependency-audit-output.txt",
}


def _verify_runtime() -> None:
    if (
        sys.implementation.name != "cpython"
        or sys.version_info[:2] != (3, 13)
        or sys.version_info[:3] == (3, 13, 11)
    ):
        raise RuntimeError(
            "RFA E2E requires CPython 3.13 excluding 3.13.11; "
            f"found {sys.implementation.name} {sys.version.split()[0]}"
        )


def _environment_receipt(test_evidence: Path | None = None) -> dict[str, Any]:
    packages: dict[str, str | None] = {}
    for package in PACKAGE_VERSION_NAMES:
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    native_receipts: dict[str, Any] = {}
    if test_evidence is not None:
        for filename, engine in (
            ("vectorbt-version.json", "vectorbt"),
            ("nautilus-version.json", "nautilus_trader"),
        ):
            path = test_evidence / filename
            if path.exists():
                if path.is_symlink() or not path.is_file():
                    raise RuntimeError(f"native engine version receipt is unsafe: {filename}")
                receipt = json.loads(path.read_text(encoding="utf-8"))
                if (
                    not isinstance(receipt, dict)
                    or receipt.get("distribution") != engine
                    or not isinstance(receipt.get("version"), str)
                ):
                    raise RuntimeError(f"native engine version receipt is malformed: {filename}")
                native_receipts[engine] = receipt["version"]
    return {
        "schema": "rfa-e2e-environment/1",
        "python_implementation": sys.implementation.name,
        "python_version": sys.version.split()[0],
        "python_version_info": list(sys.version_info[:3]),
        "platform": sys.platform,
        "packages": packages,
        "native_engine_receipts": native_receipts,
    }


def _copy_test_evidence(source_value: str | None, evidence: Path) -> list[str]:
    if not source_value:
        return []
    source = Path(source_value)
    if source.is_symlink() or not source.is_dir():
        raise RuntimeError("required downloaded test-evidence directory is missing or unsafe")
    destination = evidence / "test-evidence"
    destination.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for path in sorted(source.rglob("*"), key=lambda item: item.as_posix()):
        if path.is_symlink():
            raise ValueError(f"test-evidence symlink is not permitted: {path}")
        if path.is_dir():
            continue
        info = path.stat(follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f"test-evidence entry is not a single-link regular file: {path}")
        relative = path.relative_to(source)
        if not relative.parts or any(part in ("", ".", "..") for part in relative.parts):
            raise ValueError("test-evidence path is unsafe")
        data = path.read_bytes()
        if len(data) != info.st_size:
            raise ValueError(f"test-evidence file changed while reading: {relative}")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        copied.append(target.relative_to(evidence).as_posix())
    return copied


def _missing_required_evidence(
    evidence: Path, *, require_workflow: bool, require_ci_test_evidence: bool
) -> list[str]:
    required = set(BASE_REQUIRED_EVIDENCE)
    if require_workflow:
        required.update(WORKFLOW_REQUIRED_EVIDENCE)
    if require_ci_test_evidence:
        required.update(CI_TEST_REQUIRED_EVIDENCE)
    present = {
        path.relative_to(evidence).as_posix()
        for path in evidence.rglob("*")
        if path.is_file() and not path.is_symlink()
    }
    return sorted(required - present)


def _run(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    input_text: str | None = None,
    timeout: int = 300,
) -> subprocess.CompletedProcess[str]:
    if type(timeout) is not int or not 1 <= timeout <= MAX_SUBPROCESS_TIMEOUT:
        raise ValueError(
            f"subprocess timeout must be between 1 and {MAX_SUBPROCESS_TIMEOUT} seconds"
        )
    return subprocess.run(
        command,
        cwd=cwd,
        env=env,
        input=input_text,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _run_streaming(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: int = 300,
) -> subprocess.CompletedProcess[str]:
    """Run a child while teeing flushed output to CI and retaining it for evidence."""
    if type(timeout) is not int or not 1 <= timeout <= MAX_SUBPROCESS_TIMEOUT:
        raise ValueError(
            f"subprocess timeout must be between 1 and {MAX_SUBPROCESS_TIMEOUT} seconds"
        )
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        start_new_session=(os.name == "posix"),
    )
    stdout_parts: list[str] = []
    stderr_parts: list[str] = []

    def pump(stream, target, parts: list[str]) -> None:
        try:
            for line in iter(stream.readline, ""):
                parts.append(line)
                target.write(line)
                target.flush()
        finally:
            stream.close()

    assert process.stdout is not None and process.stderr is not None
    stdout_thread = Thread(
        target=pump, args=(process.stdout, sys.stdout, stdout_parts), daemon=True
    )
    stderr_thread = Thread(
        target=pump, args=(process.stderr, sys.stderr, stderr_parts), daemon=True
    )
    stdout_thread.start()
    stderr_thread.start()
    try:
        returncode = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            process.kill()
        process.wait()
        stdout_thread.join()
        stderr_thread.join()
        raise subprocess.TimeoutExpired(
            command,
            timeout,
            output="".join(stdout_parts),
            stderr="".join(stderr_parts),
        ) from exc
    stdout_thread.join()
    stderr_thread.join()
    return subprocess.CompletedProcess(
        command,
        returncode,
        stdout="".join(stdout_parts),
        stderr="".join(stderr_parts),
    )


def _offline_env(
    guard: Path, root: Path, *, isolated_home: Path | None = None
) -> dict[str, str]:
    """Build an offline subprocess environment without inherited credentials."""
    env = os.environ.copy()
    sensitive_markers = (
        "TOKEN",
        "SECRET",
        "PASSWORD",
        "CREDENTIAL",
        "API_KEY",
        "ACCESS_KEY",
        "PRIVATE_KEY",
        "AUTH",
        "PROXY",
        "INDEX_URL",
        "NETRC",
        "PIP_CONFIG",
        "POETRY_HTTP_BASIC",
        "DOCKER_CONFIG",
        "URL",
        "CONNECTION",
        "BROKER",
        "PROVIDER",
        "ACCOUNT",
    )
    for name in tuple(env):
        if any(marker in name.upper() for marker in sensitive_markers):
            env.pop(name, None)
    if isolated_home is not None:
        isolated_home.mkdir(mode=0o700, parents=True, exist_ok=True)
        env["HOME"] = str(isolated_home)
        env["XDG_CONFIG_HOME"] = str(isolated_home / ".config")
        env["XDG_CACHE_HOME"] = str(isolated_home / ".cache")
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(guard), str(root), env.get("PYTHONPATH", "")) if part
    )
    env.update(
        {
            "RFA_OFFLINE": "1",
            "RFA_E2E": "1",
            "RFA_LIVE_DATA_DISABLED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONWARNINGS": "error",
            "PYTHONUNBUFFERED": "1",
            "RFA_E2E_PROFILE": "1",
        }
    )
    return env


def _archive_evidence(
    evidence: Path,
    output_dir: Path,
    *,
    seed: int,
    asof: str,
    stages: list[dict[str, Any]],
    fixture_sha256: str | None,
    qualification_passed: bool | None,
    failure: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create and independently verify a complete or diagnostic evidence archive."""
    missing = _missing_required_evidence(
        evidence,
        require_workflow=bool(os.getenv("RFA_WORKFLOW_EVIDENCE_PATH")),
        require_ci_test_evidence=bool(os.getenv("RFA_TEST_EVIDENCE_DIR")),
    )
    if failure is not None:
        failure = dict(failure)
        failure["missing_required_files"] = missing
        _write_json(evidence / "e2e-failure.json", failure)
    elif missing:
        raise RuntimeError(
            "required E2E evidence is missing: " + ", ".join(missing)
        )
    result = create_archive(
        evidence,
        output_dir / "rfa-e2e-evidence.zip",
        metadata={"schema": "rfa-e2e-archive/1", "seed": seed, "asof": asof},
    )
    verified = verify_archive(result["archive_path"])
    if verified.get("verified") is not True:
        raise RuntimeError("evidence archive verification did not complete")
    result.update(
        {
            "verified": True,
            "stages": stages,
            "qualification_passed": qualification_passed,
        }
    )
    if fixture_sha256 is not None:
        result["fixture_sha256"] = fixture_sha256
    _write_json(output_dir / "e2e-result.json", result)
    return result



def _write_run_receipt(
    evidence: Path,
    *,
    run_id: str,
    started_at: str,
    status: str,
    seed: int,
    asof: str,
    fixture_sha256: str | None,
) -> RunReceipt:
    """Persist the exact source/runtime/config receipt in every E2E archive."""
    environment = _environment_receipt()
    dependencies = {
        name: version
        for name, version in environment["packages"].items()
        if isinstance(version, str) and version
    }
    source_sha = os.getenv("RFA_TESTED_SHA") or os.getenv("GITHUB_SHA") or ("0" * 64)
    branch = os.getenv("RFA_TESTED_BRANCH") or os.getenv("GITHUB_REF_NAME") or "local"
    config_sha = _sha(
        json.dumps(
            {
                "schema": "rfa/offline-e2e-config/1",
                "seed": seed,
                "asof": asof,
                "execution_mode": "OFFLINE_SIMULATION",
                "network": "disabled",
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    receipt = make_run_receipt(
        run_id=run_id,
        source_sha=source_sha,
        branch=branch,
        python_version=environment["python_version"],
        dependencies=dependencies,
        fixture_seed=seed,
        fixture_sha256=fixture_sha256,
        source_vintage_receipt_sha256s=(),
        config_sha256=config_sha,
        execution_mode="OFFLINE_SIMULATION",
        status=status,
        started_at=started_at,
        finished_at=datetime.now(UTC).isoformat(),
    )
    verify_run_receipt(receipt)
    _write_json(evidence / "run-receipt.json", receipt.as_dict())
    return receipt


def _write_operations_bundle(
    workspace: Path,
    evidence: Path,
    receipt: RunReceipt,
    stages: list[dict[str, Any]],
    *,
    failure: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist and independently verify the redacted run event chain."""
    ledger = OperationsLedger(workspace / "operations" / "audit.sqlite3")
    ledger.record_run(receipt)
    event_time = receipt.finished_at
    for index, stage in enumerate(stages, start=1):
        stage_id = str(stage.get("id", "unknown-stage"))
        status = str(stage.get("status", "unknown"))
        payload: dict[str, Any] = {"status": status, "reason_code": stage_id}
        if type(stage.get("rows")) is int:
            payload["rows"] = stage["rows"]
        ledger.append_event(
            run_id=receipt.run_id,
            event_id=f"stage-{index:03d}",
            event_time=event_time,
            component="e2e-runner",
            event_type="e2e.stage",
            severity=(
                "INFO"
                if status.lower() in {"passed", "success", "completed"}
                else "ERROR"
            ),
            correlation_id=receipt.run_id,
            engine_id="offline-e2e",
            trace_id=receipt.run_id,
            payload=payload,
        )
    if failure is not None:
        error_type = str(failure.get("error_type", "E2EFailure"))
        ledger.append_event(
            run_id=receipt.run_id,
            event_id="run-failure",
            event_time=event_time,
            component="e2e-runner",
            event_type="incident",
            severity="ERROR",
            correlation_id=receipt.run_id,
            engine_id="offline-e2e",
            trace_id=receipt.run_id,
            payload={"status": "FAILED", "error_type": error_type},
        )
    duration_ms = max(
        0,
        int(
            (
                datetime.fromisoformat(receipt.finished_at)
                - datetime.fromisoformat(receipt.started_at)
            ).total_seconds()
            * 1000,
        ),
    )
    ledger.append_event(
        run_id=receipt.run_id,
        event_id="final-metrics",
        event_time=event_time,
        component="e2e-runner",
        event_type="metric.snapshot",
        severity="INFO",
        correlation_id=receipt.run_id,
        engine_id="offline-e2e",
        trace_id=receipt.run_id,
        payload={"duration_ms": duration_ms},
    )
    bundle = ledger.export_run_bundle(receipt.run_id)
    verify_run_bundle(bundle)
    _write_json(evidence / "operations-run-bundle.json", bundle)
    return bundle


def run_e2e(
    *,
    output_dir: Path,
    seed: int = FIXTURE_SEED,
    asof: str = DEFAULT_ASOF,
    timeout: int = 300,
) -> dict[str, Any]:
    _verify_runtime()
    if type(timeout) is not int or not 1 <= timeout <= MAX_SUBPROCESS_TIMEOUT:
        raise ValueError(
            f"E2E timeout must be between 1 and {MAX_SUBPROCESS_TIMEOUT} seconds"
        )
    root = Path(__file__).resolve().parents[2]
    output_dir.mkdir(parents=True, exist_ok=True)
    stages: list[dict[str, Any]] = []
    archive_created = False
    fixture_sha256: str | None = None
    run_started_at = datetime.now(UTC).isoformat()
    workflow_run_id = os.getenv("GITHUB_RUN_ID")
    workflow_attempt = os.getenv("GITHUB_RUN_ATTEMPT", "1")
    run_id = (
        f"gh-{workflow_run_id}-a{workflow_attempt}"
        if workflow_run_id
        else f"local-{uuid.uuid4().hex}"
    )
    run_receipt: RunReceipt | None = None
    qualification_passed: bool | None = None
    with tempfile.TemporaryDirectory(prefix="rfa-e2e-") as temporary:
        workspace = Path(temporary)
        guard = workspace / "offline_guard"
        guard.mkdir()
        (guard / "sitecustomize.py").write_text(
            "from rfa.e2e.offline import install_offline_network_guard\n"
            "install_offline_network_guard()\n",
            encoding="utf-8",
        )
        env = _offline_env(guard, root, isolated_home=workspace / "home")
        evidence = workspace / "evidence"
        evidence.mkdir()
        _write_json(evidence / "environment.json", _environment_receipt())
        test_evidence_files: list[str] = []
        try:
            test_evidence_files = _copy_test_evidence(
                os.getenv("RFA_TEST_EVIDENCE_DIR"), evidence
            )
            _write_json(
                evidence / "environment.json",
                _environment_receipt(evidence / "test-evidence"),
            )
            install_offline_network_guard()
            from reflexive.research.backtest import backtest

            try:
                installed_version = version("reflexive-financial-analyst")
            except PackageNotFoundError as exc:
                raise RuntimeError(
                    "RFA package is not installed; run pip install -e '.[dev]'"
                ) from exc
            for command in ("rfa-question", "rfa-answer", "rfa-gate"):
                if shutil.which(command, path=env.get("PATH")) is None:
                    raise RuntimeError(
                        f"required installed console entry point is missing: {command}"
                    )
            stages.append(
                {
                    "id": "package-admission",
                    "status": "passed",
                    "version": installed_version,
                }
            )

            fixture = build_fixture(seed=seed, asof=asof)
            fixture_sha256 = canonical_fixture_sha256(fixture)
            fixture_bytes = canonical_fixture_bytes(fixture)
            (evidence / "fixture.json").write_bytes(fixture_bytes)
            stages.append(
                {
                    "id": "synthetic-fixture",
                    "status": "passed",
                    "seed": seed,
                    "sha256": canonical_fixture_sha256(fixture),
                    "rows": len(fixture.close),
                    "symbols": list(fixture.close.columns),
                }
            )

            market = backtest(fixture.close, fixture.weights, cost_bps=0.0)
            returns = market["returns"]
            equity = market["equity"]
            if not returns.index.equals(fixture.close.index) or not equity.index.equals(
                fixture.close.index
            ):
                raise RuntimeError(
                    "canonical backtest output timestamps do not match the fixture"
                )
            if not returns.map(lambda value: math.isfinite(float(value))).all():
                raise RuntimeError(
                    "canonical backtest returns contain nonfinite values"
                )
            assumptions = market.get("execution_assumptions", "")
            required_assumptions = (
                "idealized observed-price",
                "venue/calendar",
                "overnight fill availability",
                "margin and liquidation omitted",
            )
            if not isinstance(assumptions, str) or not all(
                phrase in assumptions for phrase in required_assumptions
            ):
                raise RuntimeError(
                    "canonical research engine did not disclose all non-executable fill assumptions"
                )
            market_output = {
                "schema": "rfa-e2e-market-output/1",
                "seed": seed,
                "final_equity": float(equity.iloc[-1]),
                "total_return": float(equity.iloc[-1] - 1.0),
                "max_gross_weight": float(fixture.weights.abs().sum(axis=1).max()),
                "broker_execution_allowed": False,
                "paper_only": True,
            }
            if fixture.expected_outputs is None:
                raise RuntimeError("canonical synthetic fixture has no golden outputs")
            for metric, expected_value in fixture.expected_outputs.items():
                if not math.isclose(
                    market_output[metric],
                    expected_value,
                    rel_tol=0.0,
                    abs_tol=fixture.numerical_tolerances[metric],
                ):
                    raise RuntimeError(
                        f"synthetic output {metric}={market_output[metric]} "
                        f"does not match expected {expected_value}"
                    )
            market_output["expected_outputs_verified"] = True
            _write_json(
                evidence / "expected-output.json",
                {
                    "schema": "rfa-e2e-expected-output/1",
                    "seed": seed,
                    "expected": fixture.expected_outputs,
                    "absolute_tolerances": fixture.numerical_tolerances,
                },
            )
            _write_json(evidence / "market-output.json", market_output)
            stages.append(
                {
                    "id": "portfolio-backtest",
                    "status": "passed",
                    "output_sha256": _sha(
                        (evidence / "market-output.json").read_bytes()
                    ),
                }
            )

            initial_doc = json.dumps(
                {
                    "schema": "rfa/1",
                    "asof": asof,
                    "context": {"case_id": "SYNTHETIC-E2E-001"},
                    "evidence": {"observations": []},
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            question = _run(
                [
                    "rfa-question",
                    "--question",
                    "Explain the synthetic fixture's portfolio risk.",
                    "--no-retrieve",
                ],
                cwd=root,
                env=env,
                input_text=initial_doc,
                timeout=timeout,
            )
            if question.returncode != 0:
                raise RuntimeError(f"rfa-question failed: {question.stderr[-4000:]}")
            answer = _run(
                ["rfa-answer"],
                cwd=root,
                env=env,
                input_text=question.stdout,
                timeout=timeout,
            )
            if answer.returncode != 0:
                raise RuntimeError(f"rfa-answer failed: {answer.stderr[-4000:]}")
            document = json.loads(answer.stdout)
            if document.get("schema") != "rfa/1":
                raise RuntimeError(
                    "composed RFA document pipeline returned an invalid schema"
                )
            (evidence / "rfa-document.json").write_text(
                json.dumps(document, sort_keys=True, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            (evidence / "rfa-question.stdout").write_text(
                question.stdout, encoding="utf-8"
            )
            (evidence / "rfa-question.stderr").write_text(
                question.stderr, encoding="utf-8"
            )
            (evidence / "rfa-answer.stdout").write_text(answer.stdout, encoding="utf-8")
            (evidence / "rfa-answer.stderr").write_text(answer.stderr, encoding="utf-8")
            stages.append({"id": "composed-rfa-document", "status": "passed"})

            gate = _run(
                ["rfa-gate"], cwd=root, env=env, input_text=initial_doc, timeout=timeout
            )
            if gate.returncode != 0:
                raise RuntimeError(f"rfa-gate failed: {gate.stderr[-4000:]}")
            (evidence / "paper-only-gate.stdout").write_text(
                gate.stdout, encoding="utf-8"
            )
            (evidence / "paper-only-gate.stderr").write_text(
                gate.stderr, encoding="utf-8"
            )
            gate_document = json.loads(gate.stdout)
            if (
                gate_document.get("gate", {}).get("act") is not False
                or gate_document.get("gate", {}).get("broker_execution_allowed")
                is not False
                or gate_document.get("broker_execution_allowed") is not False
            ):
                raise RuntimeError("paper-only advisory gate did not fail closed")
            (evidence / "paper-only-gate.json").write_text(
                json.dumps(gate_document, sort_keys=True, indent=2, allow_nan=False)
                + "\n",
                encoding="utf-8",
            )
            stages.append({"id": "paper-only-safety", "status": "passed"})

            try:
                print(
                    "RFA_E2E_STAGE synthetic-application start",
                    file=sys.stderr,
                    flush=True,
                )
                app = _run_streaming(
                    [
                        sys.executable,
                        str(root / "reflexive_macro_strategy.py"),
                        "--synthetic",
                    ],
                    cwd=root,
                    env=env,
                    timeout=timeout,
                )
                print(
                    "RFA_E2E_STAGE synthetic-application complete",
                    file=sys.stderr,
                    flush=True,
                )
            except subprocess.TimeoutExpired as exc:
                def decode_partial(value: str | bytes | None) -> str:
                    if value is None:
                        return ""
                    if isinstance(value, bytes):
                        return value.decode("utf-8", errors="replace")
                    return value

                partial_stdout = decode_partial(exc.stdout)
                partial_stderr = decode_partial(exc.stderr)
                output_limit = 64 * 1024
                stdout_bytes = partial_stdout.encode("utf-8")
                stderr_bytes = partial_stderr.encode("utf-8")
                (evidence / "synthetic-app.stdout").write_text(
                    partial_stdout[-output_limit:], encoding="utf-8"
                )
                (evidence / "synthetic-app.stderr").write_text(
                    partial_stderr[-output_limit:], encoding="utf-8"
                )
                _write_json(
                    evidence / "synthetic-app-timeout.json",
                    {
                        "schema": "rfa-e2e-subprocess-timeout/1",
                        "stage": "synthetic-application",
                        "timeout_seconds": timeout,
                        "stdout_bytes": len(stdout_bytes),
                        "stderr_bytes": len(stderr_bytes),
                        "stdout_sha256": _sha(stdout_bytes),
                        "stderr_sha256": _sha(stderr_bytes),
                        "stdout_tail_truncated": len(stdout_bytes) > output_limit,
                        "stderr_tail_truncated": len(stderr_bytes) > output_limit,
                    },
                )
                raise RuntimeError(
                    "synthetic application timed out; bounded partial stdout/stderr "
                    "and full-stream digests were persisted to the E2E evidence"
                ) from exc
            (evidence / "synthetic-app.stdout").write_text(app.stdout, encoding="utf-8")
            (evidence / "synthetic-app.stderr").write_text(app.stderr, encoding="utf-8")
            if app.returncode != 0:
                raise RuntimeError(
                    f"synthetic application failed: {app.stderr[-6000:]}"
                )
            if (
                "S5 yearly risk budget" not in app.stdout
                or "Done. Next:" not in app.stdout
            ):
                raise RuntimeError(
                    "synthetic application did not complete all five strategy stages"
                )
            stages.append(
                {
                    "id": "synthetic-application",
                    "status": "passed",
                    "stdout_sha256": _sha(app.stdout.encode("utf-8")),
                }
            )

            execution = {
                "repository": os.getenv("GITHUB_REPOSITORY", "local"),
                "branch": os.getenv(
                    "RFA_TESTED_BRANCH", os.getenv("GITHUB_REF_NAME", "local")
                ),
                "commit_sha": os.getenv(
                    "RFA_TESTED_SHA", os.getenv("GITHUB_SHA", "local")
                ),
                "workflow_id": os.getenv("GITHUB_WORKFLOW_ID"),
                "workflow_sha": os.getenv("GITHUB_WORKFLOW_SHA"),
                "event": os.getenv("GITHUB_EVENT_NAME"),
                "workflow_run_id": os.getenv("GITHUB_RUN_ID"),
                "workflow_attempt": os.getenv("GITHUB_RUN_ATTEMPT"),
                "seed": seed,
                "asof": asof,
                "stages": stages,
                "test_evidence_files": test_evidence_files,
            }
            workflow_evidence_path = os.getenv("RFA_WORKFLOW_EVIDENCE_PATH")
            if workflow_evidence_path:
                workflow_evidence = json.loads(
                    Path(workflow_evidence_path).read_text(encoding="utf-8")
                )
                if not isinstance(workflow_evidence, dict):
                    raise RuntimeError("workflow evidence must be a JSON object")
                if (
                    workflow_evidence.get("commit_sha") != execution["commit_sha"]
                    or workflow_evidence.get("checkout_sha") != execution["commit_sha"]
                    or workflow_evidence.get("head_sha") != execution["commit_sha"]
                ):
                    raise RuntimeError(
                        "workflow evidence commit/checkout/head differs from tested HEAD"
                    )
                if workflow_evidence.get("run_id") != execution["workflow_run_id"]:
                    raise RuntimeError(
                        "workflow evidence run ID differs from execution"
                    )
                if (
                    workflow_evidence.get("run_attempt")
                    != execution["workflow_attempt"]
                ):
                    raise RuntimeError(
                        "workflow evidence attempt differs from execution"
                    )
                receipt_path = os.getenv("RFA_WORKFLOW_RECEIPT_PATH")
                if not receipt_path:
                    raise RuntimeError("complete workflow receipt path is missing")
                workflow_receipt = json.loads(
                    Path(receipt_path).read_text(encoding="utf-8")
                )
                if (
                    workflow_receipt.get("head_sha") != execution["commit_sha"]
                    or workflow_receipt.get("checkout_sha") != execution["commit_sha"]
                ):
                    raise RuntimeError("workflow receipt does not bind to tested HEAD")
                qualification_path = os.getenv("RFA_QUALIFICATION_PATH")
                if not qualification_path:
                    raise RuntimeError(
                        "exact-HEAD qualification receipt path is missing"
                    )
                qualification = json.loads(
                    Path(qualification_path).read_text(encoding="utf-8")
                )
                if not isinstance(qualification, dict):
                    raise RuntimeError("exact-HEAD qualification must be a JSON object")
                if qualification.get("target_sha") != execution["commit_sha"]:
                    raise RuntimeError("exact-HEAD qualification targets a different commit")
                if (
                    qualification.get("run_id") != workflow_receipt.get("run_id")
                    or qualification.get("attempt") != workflow_receipt.get("attempt")
                    or qualification.get("selected_attempt") != workflow_receipt.get("attempt")
                ):
                    raise RuntimeError(
                        "qualification selected run/attempt differs from workflow receipt"
                    )
                qualification_passed = qualification.get("qualified") is True
                execution.update(
                    {
                        "repository": workflow_evidence.get("repository"),
                        "branch": workflow_evidence.get("branch"),
                        "workflow_id": workflow_evidence.get("workflow_id"),
                        "workflow_sha": workflow_evidence.get("workflow_sha"),
                        "event": workflow_evidence.get("event"),
                        "workflow_run_id": str(workflow_evidence.get("run_id")),
                        "workflow_attempt": str(workflow_evidence.get("run_attempt")),
                    }
                )
                _write_json(evidence / "workflow-evidence.json", workflow_evidence)
                _write_json(evidence / "workflow-receipt.json", workflow_receipt)
                _write_json(
                    evidence / "jobs.json",
                    {
                        "pagination": workflow_evidence.get("pagination"),
                        "required_jobs": workflow_evidence.get("required_jobs"),
                        "optional_jobs": workflow_evidence.get("optional_jobs"),
                        "jobs": workflow_evidence.get("jobs"),
                    },
                )
                _write_json(evidence / "qualification.json", qualification)
                if not qualification_passed:
                    _write_json(
                        evidence / "qualification-failure.json",
                        {
                            "target_sha": qualification.get("target_sha"),
                            "failures": qualification.get("failures", []),
                        },
                    )
            _write_json(evidence / "execution.json", execution)
            archive_failure = None
            if qualification_passed is False:
                archive_failure = {
                    "stages": stages,
                    "error_type": "QualificationFailure",
                    "error_code": "EXACT_HEAD_QUALIFICATION_FAILED",
                    "qualification_failures": qualification.get("failures", []),
                }
            run_receipt = _write_run_receipt(
                evidence,
                run_id=run_id,
                started_at=run_started_at,
                status="FAILED" if qualification_passed is False else "SUCCEEDED",
                seed=seed,
                asof=asof,
                fixture_sha256=fixture_sha256,
            )
            _write_operations_bundle(
                workspace, evidence, run_receipt, stages, failure=archive_failure
            )
            result = _archive_evidence(
                evidence,
                output_dir,
                seed=seed,
                asof=asof,
                stages=stages,
                fixture_sha256=fixture_sha256,
                qualification_passed=qualification_passed,
                failure=archive_failure,
            )
            archive_created = True
            if qualification_passed is False:
                raise RuntimeError("exact-HEAD workflow qualification did not pass")
            return result
        except Exception as exc:  # noqa: BLE001 - persist sanitized failure evidence
            failure = {
                "stages": stages,
                "error_type": type(exc).__name__,
                "error_code": "E2E_RUN_FAILURE",
            }
            _write_json(output_dir / "e2e-failure.json", failure)
            if run_receipt is None:
                run_receipt = _write_run_receipt(
                    evidence,
                    run_id=run_id,
                    started_at=run_started_at,
                    status="FAILED",
                    seed=seed,
                    asof=asof,
                    fixture_sha256=fixture_sha256,
                )
            if not archive_created:
                try:
                    _write_operations_bundle(
                        workspace, evidence, run_receipt, stages, failure=failure
                    )
                except Exception as diagnostic_exc:  # noqa: BLE001
                    failure["diagnostic_bundle_error_type"] = type(diagnostic_exc).__name__
                    _write_json(output_dir / "e2e-failure.json", failure)
                try:
                    _archive_evidence(
                        evidence,
                        output_dir,
                        seed=seed,
                        asof=asof,
                        stages=stages,
                        fixture_sha256=fixture_sha256,
                        qualification_passed=False,
                        failure=failure,
                    )
                except Exception as archive_exc:  # noqa: BLE001
                    _write_json(
                        output_dir / "e2e-archive-failure.json",
                        {
                            "original_failure_type": failure["error_type"],
                            "original_failure_code": failure["error_code"],
                            "archive_failure_type": type(archive_exc).__name__,
                            "archive_failure_code": "E2E_ARCHIVE_FAILURE",
                        },
                    )
            raise RuntimeError(
                f"RFA offline E2E failed ({type(exc).__name__})"
            ) from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="artifacts/e2e")
    parser.add_argument("--seed", type=int, default=FIXTURE_SEED)
    parser.add_argument("--asof", default=DEFAULT_ASOF)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args(argv)
    try:
        result = run_e2e(
            output_dir=Path(args.output_dir),
            seed=args.seed,
            asof=args.asof,
            timeout=args.timeout,
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary must report every unexpected E2E failure
        print(f"RFA E2E FAILED: {type(exc).__name__}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
