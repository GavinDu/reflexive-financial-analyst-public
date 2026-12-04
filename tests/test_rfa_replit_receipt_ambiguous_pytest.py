"""Do not call flaky/retried/xpassed tests clean in Replit receipt triage."""
from __future__ import annotations

import pytest

from scripts.rfa_replit_receipt_gate import APP, REPO, evaluate

HEAD = "a" * 40


def good() -> dict:
    return {
        "replit": {
            "app_id": APP, "agent_model": "free agent model",
            "free_mode_verified": True, "no_charge_verified": True,
            "workspace_repo": REPO, "workspace_head": HEAD, "clean_checkout": True,
            "python": "3.13.5", "vectorbt": "1.2.1", "nautilus_trader": "1.231.0",
        },
        "tests": {
            "head_sha": HEAD, "executed_locally": True,
            "pytest": {
                "status": "passed", "passed": 100, "failed": 0, "skipped": 0,
                "xfailed": 0, "deselected": 0, "warnings": 0,
            },
            "ruff": {"status": "passed", "executed": True},
            "vectorbt_native": {"status": "passed", "executed": 2, "actual_import": True},
            "nautilus_native": {"status": "passed", "executed": 2, "actual_import": True},
            "source_receipt_sha256": "b" * 64,
            "started_utc": "2026-11-22T12:00:00Z",
            "finished_utc": "2026-11-22T12:04:00Z",
        },
    }


@pytest.mark.parametrize('field', [
    'xpassed', 'rerun', 'reruns', 'retry', 'retries', 'flaky',
    'error', 'errors', 'timeout', 'timeouts', 'interrupted',
])
def test_nonzero_adverse_pytest_counter_blocks_clean_diagnostic(field: str) -> None:
    receipt = good()
    receipt['tests']['pytest'][field] = 1
    report = evaluate(receipt, expected_head=HEAD)
    assert report['status'] == 'BLOCKED'
    assert 'PYTEST_NOT_CLEAN' in report['issues']
    assert report['merge_permitted'] is False


@pytest.mark.parametrize('value', [True, '0', -1, 0.0, None])
def test_invalid_optional_counter_types_fail_closed(value: object) -> None:
    receipt = good()
    receipt['tests']['pytest']['reruns'] = value
    report = evaluate(receipt, expected_head=HEAD)
    assert report['status'] == 'BLOCKED'
    assert 'PYTEST_NOT_CLEAN' in report['issues']


def test_absent_or_valid_zero_optional_counters_preserves_review_only_contract() -> None:
    receipt = good()
    assert evaluate(receipt, expected_head=HEAD)['status'] == 'REVIEW_UNTRUSTED_RECEIPT'
    receipt['tests']['pytest'].update({'reruns': 0, 'xpassed': 0, 'flaky': 0})
    report = evaluate(receipt, expected_head=HEAD)
    assert report['status'] == 'REVIEW_UNTRUSTED_RECEIPT'
    assert report['e2e_independently_verified'] is False
    assert report['merge_permitted'] is False
