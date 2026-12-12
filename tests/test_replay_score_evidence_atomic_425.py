"""Research-only replay must reject malformed fitted score evidence before publication."""
from __future__ import annotations

import importlib.util
import sys
from types import ModuleType

import pandas as pd
import pytest

name = 'reflexive.research.hidden.walkforward'
if name not in sys.modules and importlib.util.find_spec(name) is None:
    mod = ModuleType(name)
    def _never(*args, **kwargs):
        raise AssertionError('fitted model unavailable in source-only checkout')
    mod.walk_forward_event_score = _never
    sys.modules[name] = mod

import reflexive.research.hidden.walkforward_replay as replay


def source():
    # One genuinely scheduled H5 fold at observed row 257, 2026-11-03.
    dates = pd.bdate_range(end='2026-11-10', periods=263, tz='UTC') + pd.Timedelta(hours=21)
    return ('timestamp,GLD,SPY\n' + ''.join(
        f'{ts.isoformat()},{100+i},{200+i}\n' for i, ts in enumerate(dates))).encode('utf-8')


def spec():
    return {
        'source_revision_ids': {'prices': 'source-known-unattested'},
        'config': {'target': 'GLD', 'horizon': 5, 'step': 5, 'n_factors': 1,
                   'min_events': 1, 'min_assets': 1, 'factor_basis': 'train_frozen'},
        'decision_asof': '2026-11-10T21:00:00+00:00',
        'train_test_split': {'train_end': '2026-11-02T21:00:00+00:00',
                             'test_start': '2026-11-03T21:00:00+00:00',
                             'test_end': '2026-11-10T21:00:00+00:00'},
    }


def run(monkeypatch, **change):
    point = {
        'date': pd.Timestamp('2026-11-03T21:00:00Z'),
        'll_cond': 0.3, 'll_uncond': 0.1, 'll_gain': 0.2,
        'n_events': 8, 'ess': 4.0,
    } | change
    def fitted_scorer(*args, fold_audit, **kwargs):
        fold_audit.append({'decision_date': point['date'].isoformat(), 'status': 'scored',
                           'eligible_events': point['n_events'],
                           'conditional_samples': 30, 'baseline_samples': 100,
                           'original_source_first_known_attested': False,
                           'promotion_authorized': False,
                           'broker_execution_allowed': False})
        return pd.DataFrame([point])
    monkeypatch.setattr(replay, 'walk_forward_event_score', fitted_scorer)
    return replay.evaluate_hidden_oos_replay(spec(), {'prices': source()})


@pytest.mark.parametrize('field,value', [
    ('ll_cond', float('nan')), ('ll_cond', float('inf')),
    ('ll_uncond', float('-inf')), ('ll_gain', float('nan')),
    ('ess', float('nan')), ('ess', float('inf')),
])
def test_nonfinite_fitted_evidence_cannot_be_serialized_as_valid_replay(monkeypatch, field, value):
    with pytest.raises(ValueError, match='score.*invalid|nonfinite|evidence'):
        run(monkeypatch, **{field: value})


@pytest.mark.parametrize('field,value', [
    ('ess', -1.0), ('ess', 0.0),
    ('n_events', 0), ('n_events', 3.5), ('n_events', True),
    ('ess', 30.1),  # ESS cannot exceed the positive-weight H5 observations
])
def test_invalid_effective_support_or_fractional_event_count_rejected(monkeypatch, field, value):
    with pytest.raises(ValueError, match='score.*invalid|support|evidence'):
        run(monkeypatch, **{field: value})


def test_disagreeing_log_gain_not_replayed_as_numeric_score(monkeypatch):
    with pytest.raises(ValueError, match='score.*invalid|gain|evidence'):
        run(monkeypatch, ll_gain=8.0)


def test_valid_score_and_rounded_log_gain_survive_without_promotion(monkeypatch):
    report,evidence = run(monkeypatch, ll_cond=.1234, ll_uncond=-.2234, ll_gain=.3469)
    assert report['performance_verdict'] == 'INCONCLUSIVE'
    assert report['result_reason'] == 'UNVERIFIED_SOURCE'
    assert report['n_scored_published'] == 1
    assert evidence['scored_rows'][0]['eligible_events'] == 8
    assert not report['promotion_authorized']
    assert not report['broker_execution_allowed']


def test_regular_exact_log_gain_reconciles_to_fold_audit(monkeypatch):
    report,evidence = run(monkeypatch)
    assert report['n_scored_published'] == 1
    assert evidence['fold_audit'][0]['status'] == 'scored'
    assert evidence['scored_rows'][0]['ll_gain'] == .2


def test_ess_can_exceed_event_count_but_not_observed_density_support(monkeypatch):
    report, evidence = run(monkeypatch, ess=9.0)
    assert report["n_scored_published"] == 1
    assert evidence["scored_rows"][0]["ess"] == 9.0
    assert evidence["scored_rows"][0]["eligible_events"] == 8
    assert evidence["fold_audit"][0]["conditional_samples"] == 30
    assert report["broker_execution_allowed"] is False
