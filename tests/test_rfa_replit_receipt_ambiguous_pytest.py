"""Do not call flaky/retried/xpassed tests clean in Replit receipt triage."""
from __future__ import annotations

import pytest
from test_manifest_evidence_forwarding import HEAD, bundle

from scripts.rfa_replit_receipt_gate import evaluate


def good() -> dict:
    return bundle("1.231.0")[0]


@pytest.mark.parametrize('field', [
    'xpassed', 'rerun', 'reruns', 'retry', 'retries', 'flaky',
    'error', 'errors', 'timeout', 'timeouts', 'interrupted',
])
def test_nonzero_adverse_pytest_counter_blocks_clean_diagnostic(field: str) -> None:
    receipt = good()
    receipt['tests']['pytest'][field] = 1
    report = evaluate(receipt, expected_head=HEAD, **bundle("1.231.0")[2])
    assert report['status'] == 'BLOCKED'
    assert 'PYTEST_NOT_CLEAN' in report['issues']
    assert report['merge_permitted'] is False


@pytest.mark.parametrize('value', [True, '0', -1, 0.0, None])
def test_invalid_optional_counter_types_fail_closed(value: object) -> None:
    receipt = good()
    receipt['tests']['pytest']['reruns'] = value
    report = evaluate(receipt, expected_head=HEAD, **bundle("1.231.0")[2])
    assert report['status'] == 'BLOCKED'
    assert 'PYTEST_NOT_CLEAN' in report['issues']


def test_absent_or_valid_zero_optional_counters_preserves_review_only_contract() -> None:
    receipt = good()
    assert evaluate(receipt, expected_head=HEAD, **bundle("1.231.0")[2])['status'] == 'REVIEW_UNTRUSTED_RECEIPT'
    receipt['tests']['pytest'].update({'reruns': 0, 'xpassed': 0, 'flaky': 0})
    report = evaluate(receipt, expected_head=HEAD, **bundle("1.231.0")[2])
    assert report['status'] == 'REVIEW_UNTRUSTED_RECEIPT'
    assert report['e2e_independently_verified'] is False
    assert report['merge_permitted'] is False
