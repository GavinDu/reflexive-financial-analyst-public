"""#488: exact-head E2E receipt gating, never a surrogate native test pass."""
from __future__ import annotations

import subprocess

import pytest

from scripts.epic2_local_e2e_gate import (FOCUSED_TESTS, REQUIRED_SOURCES,
                                  PINNED_ENGINES, assess, _pytest_success,
                                  GateFailed, main)

HEAD = "a" * 40


@pytest.fixture
def repo(tmp_path):
    (tmp_path / ".python-version").write_text("3.13.5\n")
    (tmp_path / "pyproject.toml").write_text('[project]\nrequires-python = "==3.13.5"\n')
    for path in (*REQUIRED_SOURCES, *FOCUSED_TESTS):
        p = tmp_path / path
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_text("# synthetic file presence only; no E2E executed in this unit test\n")
    return tmp_path


class FakeRunner:
    def __init__(self, overrides=None):
        self.commands = []
        self.overrides = overrides or {}
        self.head_count = 0
        self.status_count = 0

    def __call__(self, argv, cwd, timeout=900):
        argv = tuple(argv)
        self.commands.append(argv)
        if argv[:3] == ("git", "rev-parse", "HEAD"):
            self.head_count += 1
            label = "head_last" if self.head_count == 2 else "head_first"
            stdout = HEAD + "\n"
        elif argv[:3] == ("git", "status", "--porcelain"):
            self.status_count += 1
            label = "status_last" if self.status_count == 2 else "status_first"
            stdout = ""
        elif len(argv) >= 2 and argv[1] == "-c":
            label, stdout = "native", "native-imports-ok\n"
        elif "pytest" in argv and "tests" in argv and argv[-1] == "tests":
            label, stdout = "full", "104 passed in 0.2s\n"
        elif "pytest" in argv:
            label, stdout = "focused", "12 passed in 0.2s\n"
        elif "ruff" in argv:
            label, stdout = "ruff", "All checks passed!\n"
        else:
            raise AssertionError(f"unexpected command {argv!r}")
        override = self.overrides.get(label)
        if override is None:
            return subprocess.CompletedProcess(argv, 0, stdout, "")
        if isinstance(override, tuple):
            return subprocess.CompletedProcess(argv, override[0], override[1], "")
        return subprocess.CompletedProcess(argv, 0, override, "")


def gate(repo, runner=None, **kwargs):
    return assess(repo, expected_head=HEAD, run=runner or FakeRunner(),
                  python=(3, 13, 5), versions=PINNED_ENGINES.copy(), **kwargs)


def assert_blocked(report, keyword):
    assert report["e2e_passed"] is False
    assert keyword in report["reason"]
    for name in ("broker_execution_allowed", "new_risk_authorized",
                 "promotion_authorized", "venue_source_attested",
                 "original_broker_fills_attested"):
        assert report[name] is False


def test_success_is_only_exact_version_clean_head_native_import_and_both_real_test_suites(repo):
    runner = FakeRunner()
    report = gate(repo, runner)
    assert report["e2e_passed"] is False  # test double never creates real receipt
    assert report["gate_logic_passed"] is True
    assert report["instrumented_test"] is True
    assert report["focused_passed"] == 12
    assert report["full_passed"] == 104
    assert report["ruff_passed"] is True
    assert report["head_sha"] == HEAD
    assert "instrumented" in report["reason"]
    assert report["engines"] == PINNED_ENGINES
    assert set(report["source_sha256"]) == set(REQUIRED_SOURCES)
    assert runner.head_count == runner.status_count == 2
    assert any("native-imports-ok" in str(item) for cmd in runner.commands for item in cmd)
    assert any("test_paper_event_ledger.py" in " ".join(cmd) for cmd in runner.commands)
    assert any("test_tri_engine_atomic.py" in " ".join(cmd) for cmd in runner.commands)
    for flag in ("broker_execution_allowed", "new_risk_authorized",
                 "promotion_authorized", "original_broker_fills_attested"):
        assert report[flag] is False


@pytest.mark.parametrize("version", [(3, 12, 12), (3, 13, 4), (3, 13, 6), (3, 14, 0)])
def test_any_other_interpreter_blocks_before_running_tests(repo, version):
    runner = FakeRunner()
    report = assess(repo, expected_head=HEAD, run=runner, python=version, versions=PINNED_ENGINES)
    assert_blocked(report, "exact CPython 3.13.5")
    assert runner.commands == []


def test_wrong_repo_python_policy_fails_before_tests(repo):
    (repo / ".python-version").write_text("3.12.12\n")
    report = gate(repo)
    assert_blocked(report, ".python-version")


def test_wrong_pyproject_policy_fails_before_tests(repo):
    (repo / "pyproject.toml").write_text('[project]\nrequires-python = ">=3.12"\n')
    assert_blocked(gate(repo), "pyproject")


def test_missing_original_source_fails_before_native_import(repo):
    (repo / REQUIRED_SOURCES[0]).unlink()
    runner = FakeRunner()
    assert_blocked(gate(repo, runner), "missing unmocked source")
    assert runner.commands == []


def test_missing_actual_event_bridge_e2e_tests_fails(repo):
    (repo / FOCUSED_TESTS[1]).unlink()
    assert_blocked(gate(repo), "missing unmocked source/tests")


def test_missing_git_checkout_receipt_does_not_pass(repo):
    report = gate(repo, FakeRunner({"head_first": (1, "") }))
    assert_blocked(report, "git HEAD")


def test_dirty_worktree_before_suite_fails(repo):
    assert_blocked(gate(repo, FakeRunner({"status_first": " M paper.py\n"})), "dirty")


def test_native_import_failure_never_falls_back_to_importorskip(repo):
    runner = FakeRunner({"native": (1, "ModuleNotFoundError")})
    assert_blocked(gate(repo, runner), "native engine imports")
    assert not any("pytest" in cmd for cmd in runner.commands)


def test_wrong_native_pin_fails_before_running_any_import(repo):
    versions = {"vectorbt": "1.2.0", "nautilus_trader": "1.231.0"}
    runner = FakeRunner()
    report = assess(repo, expected_head=HEAD, run=runner, python=(3, 13, 5), versions=versions)
    assert_blocked(report, "vectorbt")
    assert not any("pytest" in cmd for cmd in runner.commands)


@pytest.mark.parametrize("output", [
    "3 passed, 1 skipped in 0.1s", "3 passed, 1 xfailed in 0.1s",
    "3 passed, 1 deselected in 0.1s", "0 passed in 0.1s",
    "no tests ran in 0.1s", "3 passed, 1 warning in 0.1s",
])
def test_skips_deselections_warnings_and_empty_collections_are_not_e2e_success(repo, output):
    assert_blocked(gate(repo, FakeRunner({"focused": output})), "original funded/tri-engine")


def test_full_suite_skips_block_even_if_focused_suite_passes(repo):
    assert_blocked(gate(repo, FakeRunner({"full": "10 passed, 1 skipped in 1s"})), "complete repository")


def test_ruff_failure_fails_closed(repo):
    report = gate(repo, FakeRunner({"ruff": (1, "found code issues") }))
    assert_blocked(report, "Ruff")
    assert report["ruff_passed"] is False


def test_changed_head_or_dirty_files_after_tests_denies_exact_commit_attestation(repo):
    assert_blocked(gate(repo, FakeRunner({"head_last": "b" * 40 + "\n"})), "HEAD moved")
    assert_blocked(gate(repo, FakeRunner({"status_last": "?? generated.py\n"})), "worktree changed")


def test_raw_pytest_summary_parser_cannot_call_failed_or_skipped_run_pass():
    with pytest.raises(GateFailed):
        _pytest_success(subprocess.CompletedProcess([], 1, "32 passed\n", ""), "mock")
    with pytest.raises(GateFailed):
        _pytest_success(subprocess.CompletedProcess([], 0, "1 skipped\n", ""), "mock")


def test_exact_pr_head_required_before_native_tests(repo):
    runner = FakeRunner()
    mismatch = assess(repo, expected_head="b" * 40, run=runner,
                      python=(3, 13, 5), versions=PINNED_ENGINES)
    assert_blocked(mismatch, "does not match expected PR head")
    assert not any("pytest" in cmd for cmd in runner.commands)


def test_malformed_pr_head_claim_rejected_without_process_calls(repo):
    runner = FakeRunner()
    result = assess(repo, expected_head="not-a-sha", run=runner,
                    python=(3, 13, 5), versions=PINNED_ENGINES)
    assert_blocked(result, "exact 40-character SHA")
    assert runner.commands == []


def test_receipt_cannot_be_written_into_verified_clean_checkout(repo):
    receipt = repo / "evidence.json"
    with pytest.raises(SystemExit) as exc:
        main(["--repo", str(repo), "--expected-head", HEAD, "--output", str(receipt)])
    assert exc.value.code == 2
    assert not receipt.exists()

@pytest.mark.parametrize("summary", [
    "12 passed, 1 rerun in 0.3s",
    "12 passed, 2 reruns in 0.3s",
    "12 passed, 1 flaky in 0.3s",
    "12 passed, 1 retry in 0.3s",
    "12 passed, 2 retries in 0.3s",
    "12 passed, 1 retried in 0.3s",
])
def test_rerun_or_flaky_pass_receipt_is_not_clean_e2e_evidence(repo, summary):
    assert_blocked(gate(repo, FakeRunner({"focused": summary})),
                   "original funded/tri-engine")


def test_clean_pytest_summary_still_recognized_as_positive_execution(repo):
    result = gate(repo)
    assert result["gate_logic_passed"] is True
    assert result["focused_passed"] == 12
    assert result["full_passed"] == 104
    assert result["e2e_passed"] is False  # instrumented subprocess runner


def test_full_repo_pytest_rerun_receipt_is_not_clean_e2e_evidence(repo):
    result = gate(repo, FakeRunner({"full": "104 passed, 1 rerun in 1.2s"}))
    assert_blocked(result, "complete repository suite")
    assert result["full_passed"] is None


def test_retry_status_in_stderr_denies_even_with_clean_stdout():
    result = subprocess.CompletedProcess([], 0, "12 passed in 0.4s\n",
                                         "1 retried in plugin output\n")
    with pytest.raises(GateFailed, match="native"):
        _pytest_success(result, "native")


@pytest.mark.parametrize("suspicious_path", [
    "pyproject.toml",
    ".python-version",
    REQUIRED_SOURCES[0],
    FOCUSED_TESTS[0],
])
def test_clean_head_cannot_certify_symlinked_e2e_sources(repo, suspicious_path):
    path = repo / suspicious_path
    external = repo.parent / (repo.name + "-untracked-source")
    external.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(external)
    runner = FakeRunner()
    result = gate(repo, runner)
    assert_blocked(result, "symlink or outside-checkout")
    assert runner.commands == []  # reject before git, native imports, or tests


def test_external_symlinked_parent_directory_cannot_certify_e2e(repo):
    source_directory = repo / "reflexive" / "research"
    external_directory = repo.parent / (repo.name + "-outside-research")
    source_directory.rename(external_directory)
    source_directory.symlink_to(external_directory, target_is_directory=True)
    runner = FakeRunner()
    result = gate(repo, runner)
    assert_blocked(result, "symlink or outside-checkout")
    assert runner.commands == []


def test_symlink_loop_returns_structured_fail_closed_receipt(repo):
    path = repo / "pyproject.toml"
    path.unlink()
    path.symlink_to(path)
    runner = FakeRunner()
    report = gate(repo, runner)
    assert_blocked(report, "missing original Python policy files")
    assert runner.commands == []


@pytest.mark.parametrize('name,value', [
    ('PYTEST_ADDOPTS', '--ignore=tests/test_paper_event_ledger.py'),
    ('PYTEST_PLUGINS', 'malicious_pytest_plugin'),
    ('PYTEST_DISABLE_PLUGIN_AUTOLOAD', '1'),
    ('PYTHONPATH', '/tmp/untrusted-code'),
    ('PYTHONHOME', '/tmp/untrusted-runtime'),
    ('GIT_DIR', '/tmp/other-git'),
    ('GIT_WORK_TREE', '/tmp/other-worktree'),
    ('GIT_INDEX_FILE', '/tmp/other-index'),
    ('GIT_CONFIG_COUNT', '1'),
    ('GIT_CONFIG_GLOBAL', '/tmp/other-config'),
    ('GIT_CONFIG_SYSTEM', '/tmp/other-system'),
    ('GIT_CONFIG_PARAMETERS', "'alias.status=!true'"),
])
def test_external_process_override_cannot_forge_clean_exact_head_e2e(
        repo, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    runner = FakeRunner()
    result = gate(repo, runner)
    assert_blocked(result, 'untrusted local test/git environment overrides')
    assert name in result['reason']
    assert runner.commands == []
    assert result['gate_logic_passed'] is False
    assert result['e2e_passed'] is False


def test_empty_process_override_is_not_treated_as_active_override(repo, monkeypatch):
    monkeypatch.setenv('PYTEST_ADDOPTS', '')
    result = gate(repo)
    assert result['gate_logic_passed'] is True
    assert result['e2e_passed'] is False


def test_real_pytest_addopts_can_hide_a_failing_module(tmp_path):
    """Prove the exact fail-open attack using real pytest, not FakeRunner."""
    import os
    import sys

    suite = tmp_path / 'tests'
    suite.mkdir()
    (suite / 'test_good.py').write_text('def test_good(): assert True\n')
    (suite / 'test_funded_failure.py').write_text(
        'def test_funded_failure(): assert False, "unreconciled cash"\n')
    env = os.environ.copy()
    env.pop('PYTEST_ADDOPTS', None)
    env.pop('PYTHONPATH', None)
    cmd = [sys.executable, '-m', 'pytest', '-q', 'tests']
    full = subprocess.run(cmd, cwd=tmp_path, env=env, text=True,
                          capture_output=True, check=False)
    assert full.returncode != 0
    assert 'test_funded_failure' in full.stdout

    env['PYTEST_ADDOPTS'] = '--ignore=tests/test_funded_failure.py'
    hidden = subprocess.run(cmd, cwd=tmp_path, env=env, text=True,
                            capture_output=True, check=False)
    assert hidden.returncode == 0
    assert '1 passed' in hidden.stdout
    assert 'failed' not in hidden.stdout.lower()
