"""Per-fold OOS audit authority must never contradict research-only report."""
from __future__ import annotations

import importlib.util
import sys
from types import ModuleType

import pandas as pd
import pytest

modname = 'reflexive.research.hidden.walkforward'
if modname not in sys.modules and importlib.util.find_spec(modname) is None:
    module = ModuleType(modname)
    def _missing(*args, **kwargs):
        raise AssertionError('full scorer unavailable in source-only tests')
    module.walk_forward_event_score = _missing
    sys.modules[modname] = module

from test_replay_fold_support_atomic_427 import original_source, spec

import reflexive.research.hidden.walkforward_replay as replay

CANONICAL_FALSE = {
    'original_source_first_known_attested': False,
    'promotion_authorized': False,
    'broker_execution_allowed': False,
}


def run(monkeypatch, *, status='scored', overrides=None, removed=()):
    audit = {
        'decision_date': pd.Timestamp('2026-11-03T21:00:00Z').isoformat(),
        'status': status,
        'eligible_events': 8 if status == 'scored' else 0,
        'conditional_samples': 30 if status == 'scored' else 0,
        'baseline_samples': 100 if status == 'scored' else 0,
        **CANONICAL_FALSE,
    }
    audit.update(overrides or {})
    for field in removed:
        audit.pop(field, None)

    def injected(*args, fold_audit, **kwargs):
        fold_audit.append(audit)
        if status == 'synthetic_analog_inconclusive':
            raise ValueError('synthetic analog unavailable')
        if status == 'insufficient_history':
            return pd.DataFrame(columns=['date', 'll_cond', 'll_uncond', 'll_gain', 'n_events', 'ess'])
        return pd.DataFrame([{
            'date': pd.Timestamp('2026-11-03T21:00:00Z'),
            'll_cond': 0.3, 'll_uncond': 0.1, 'll_gain': 0.2,
            'n_events': 8, 'ess': 4.0,
        }])

    monkeypatch.setattr(replay, 'walk_forward_event_score', injected)
    return replay.evaluate_hidden_oos_replay(spec(), {'prices': original_source()})


@pytest.mark.parametrize('field', list(CANONICAL_FALSE))
def test_never_publish_positive_per_fold_execution_or_source_attestation(monkeypatch, field):
    with pytest.raises(ValueError, match='fold.*authority|audit.*authority|source.*attestation'):
        run(monkeypatch, overrides={field: True})


@pytest.mark.parametrize('field', list(CANONICAL_FALSE))
def test_missing_authority_denial_is_not_equivalent_to_signed_false(monkeypatch, field):
    with pytest.raises(ValueError, match='fold.*authority|audit.*authority|source.*attestation'):
        run(monkeypatch, removed=[field])


@pytest.mark.parametrize('field,value', [
    ('original_source_first_known_attested', 0),
    ('promotion_authorized', None),
    ('broker_execution_allowed', 'false'),
])
def test_coercible_approval_values_do_not_create_false_evidence(monkeypatch, field, value):
    with pytest.raises(ValueError, match='fold.*authority|audit.*authority|source.*attestation'):
        run(monkeypatch, overrides={field: value})


def test_skipped_fold_cannot_claim_broker_approval(monkeypatch):
    with pytest.raises(ValueError, match='fold.*authority|audit.*authority|source.*attestation'):
        run(monkeypatch, status='insufficient_history', overrides={'broker_execution_allowed': True})


def test_failed_fold_cannot_claim_attested_source(monkeypatch):
    with pytest.raises(ValueError, match='fold.*authority|audit.*authority|source.*attestation'):
        run(monkeypatch, status='synthetic_analog_inconclusive', overrides={'original_source_first_known_attested': True})


def test_valid_scored_fold_keeps_all_research_only_authority_flags(monkeypatch):
    report, evidence = run(monkeypatch)
    assert report['result_reason'] == 'UNVERIFIED_SOURCE'
    assert report['n_scored_published'] == 1
    assert all(evidence['fold_audit'][0][key] is False for key in CANONICAL_FALSE)
    assert report['broker_execution_allowed'] is False
    assert report['promotion_authorized'] is False


def test_valid_skipped_and_controlled_inconclusive_fold_remain_supported(monkeypatch):
    report, evidence = run(monkeypatch, status='insufficient_history')
    assert report['result_reason'] == 'NO_OOS_SCORES'
    assert evidence['fold_audit'][0]['broker_execution_allowed'] is False
    report, evidence = run(monkeypatch, status='synthetic_analog_inconclusive')
    assert report['result_reason'] == 'ANALOG_INCONCLUSIVE'
    assert report['n_scored_published'] == 0
    assert evidence['fold_audit'][0]['promotion_authorized'] is False
