"""All original source-scheduled OOS attempts require an honest fold-audit ledger."""
from __future__ import annotations

import importlib.util
import sys
from types import ModuleType

import pandas as pd
import pytest

module_name = 'reflexive.research.hidden.walkforward'
if module_name not in sys.modules and importlib.util.find_spec(module_name) is None:
    shim = ModuleType(module_name)
    def _not_available(*args, **kwargs):
        raise AssertionError('the fitted KDE scorer is not installed')
    shim.walk_forward_event_score = _not_available
    sys.modules[module_name] = shim

import reflexive.research.hidden.walkforward_replay as replay

AUTHORITY = {'original_source_first_known_attested': False,
             'broker_execution_allowed': False,
             'promotion_authorized': False}


def source_and_spec(n=270):
    dates = pd.bdate_range('2025-01-02', periods=n, tz='UTC') + pd.Timedelta(hours=21)
    text = 'timestamp,GLD,SPY\n' + '\n'.join(
        f'{ts.isoformat()},100,200' for ts in dates) + '\n'
    spec = {
        'source_revision_ids': {'prices': 'unattested-test-observation'},
        'config': {'target': 'GLD', 'horizon': 5, 'step': 5, 'n_factors': 1,
                   'min_events': 1, 'min_assets': 1, 'factor_basis': 'train_frozen'},
        'decision_asof': dates[-1].isoformat(),
        'train_test_split': {'train_end': dates[256].isoformat(),
                             'test_start': dates[257].isoformat(),
                             'test_end': dates[-1].isoformat()},
    }
    return text.encode('utf-8'), spec, dates


def audit_fold(date, status='insufficient_history', *, events=0):
    return {'decision_date': date.isoformat(), 'status': status,
            'eligible_events': events,
            **({'conditional_samples': 30, 'baseline_samples': 100} if status == 'scored' else {}),
            **AUTHORITY}


def run(monkeypatch, audit, *, fail=False, scores=None):
    data, spec, _dates = source_and_spec()
    def fake(*args, fold_audit, **kwargs):
        fold_audit.extend(audit)
        if fail:
            raise ValueError('synthetic analog unavailable')
        if scores is None:
            return pd.DataFrame(columns=['date','ll_cond','ll_uncond','ll_gain','n_events','ess'])
        return pd.DataFrame(scores)
    monkeypatch.setattr(replay, 'walk_forward_event_score', fake)
    return replay.evaluate_hidden_oos_replay(spec, {'prices': data})


@pytest.mark.parametrize('choice', [
    'empty', 'first_only', 'second_only', 'reverse', 'repeat_first',
    'unscheduled_between', 'before_first', 'extra_after',
])
def test_scored_run_cannot_omit_reorder_or_invent_scheduled_source_folds(monkeypatch, choice):
    _, _, dates = source_and_spec()
    first, second = audit_fold(dates[257]), audit_fold(dates[262])
    crafted = {
        'empty': [],
        'first_only': [first],
        'second_only': [second],
        'reverse': [second, first],
        'repeat_first': [first, first],
        'unscheduled_between': [first, audit_fold(dates[258])],
        'before_first': [audit_fold(dates[256]), second],
        'extra_after': [first, second, audit_fold(dates[267])],
    }[choice]
    with pytest.raises(ValueError, match='scheduled|fold.*coverage|audit.*source'):
        run(monkeypatch, crafted)


def test_controlled_terminal_failure_must_preserve_exact_scheduled_prefix(monkeypatch):
    _, _, dates = source_and_spec()
    forged = [audit_fold(dates[262], 'synthetic_analog_inconclusive')]
    with pytest.raises(ValueError, match='scheduled|fold.*coverage|audit.*source'):
        run(monkeypatch, forged, fail=True)


def test_two_actual_scheduled_skips_are_retained_without_fake_score(monkeypatch):
    _, _, dates = source_and_spec()
    records = [audit_fold(dates[257]), audit_fold(dates[262])]
    report, evidence = run(monkeypatch, records)
    assert report['n_scheduled'] == 2
    assert report['n_scored_published'] == 0
    assert report['result_reason'] == 'NO_OOS_SCORES'
    assert evidence['fold_audit'] == records
    assert report['broker_execution_allowed'] is False


def test_known_inconclusive_at_first_fold_preserves_only_real_attempt(monkeypatch):
    _, _, dates = source_and_spec()
    records = [audit_fold(dates[257], 'synthetic_analog_inconclusive')]
    report, evidence = run(monkeypatch, records, fail=True)
    assert report['result_reason'] == 'ANALOG_INCONCLUSIVE'
    assert report['n_scheduled'] == 1
    assert evidence['fold_audit'] == records
    assert report['n_scored_published'] == 0


def test_one_scored_fold_and_one_skipped_fold_keep_exact_source_order(monkeypatch):
    _, _, dates = source_and_spec()
    records=[audit_fold(dates[257]), audit_fold(dates[262], 'scored', events=8)]
    scores=[{'date': dates[262], 'll_cond':.2, 'll_uncond':.1,
             'll_gain':.1, 'n_events':8, 'ess':4.0}]
    report, evidence = run(monkeypatch, records, scores=scores)
    assert report['n_scheduled'] == 2
    assert report['n_scored_published'] == 1
    assert evidence['scored_rows'][0]['eligible_events'] == 8
    assert report['result_reason'] == 'UNVERIFIED_SOURCE'
