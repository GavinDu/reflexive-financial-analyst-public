"""Source-observed score claims must match the scheduled fold audit exactly."""
from __future__ import annotations

import importlib.util
import sys
from types import ModuleType

import pandas as pd
import pytest

name='reflexive.research.hidden.walkforward'
if name not in sys.modules and importlib.util.find_spec(name) is None:
    mod=ModuleType(name)
    mod.walk_forward_event_score=lambda *a,**k: (_ for _ in ()).throw(AssertionError('not full scorer'))
    sys.modules[name]=mod

import reflexive.research.hidden.walkforward_replay as replay


def original_source(n=263):
    # One scheduled source fold (n=263); or two (n=268) separated by five
    # source-observed sessions, as in the actual walk-forward scheduler.
    end = '2026-11-10' if n == 263 else '2026-11-17'
    dates = pd.bdate_range(end=end, periods=n, tz='UTC') + pd.Timedelta(hours=21)
    return ('timestamp,GLD,SPY\n' + ''.join(
        f'{ts.isoformat()},{100+i},{200+i}\n' for i, ts in enumerate(dates))).encode('utf-8')


def spec(n=263):
    return {
        'source_revision_ids': {'prices': 'unattested'},
        'config': {'target':'GLD', 'horizon':5, 'step':5, 'n_factors':1,
                   'min_events':1, 'min_assets':1, 'factor_basis':'train_frozen'},
        'decision_asof': '2026-11-10T21:00:00Z' if n == 263 else '2026-11-17T21:00:00Z',
        'train_test_split': {'train_end':'2026-11-02T21:00:00Z',
                             'test_start':'2026-11-03T21:00:00Z',
                             'test_end':'2026-11-10T21:00:00Z' if n == 263 else '2026-11-17T21:00:00Z'},
    }


def run(monkeypatch, *, scored_events=8, audited_events=8,
        date='2026-11-03T21:00:00Z', repeat=False, omit_count=False):
    row={'date':pd.Timestamp(date), 'll_cond':.3, 'll_uncond':.1, 'll_gain':.2,
         'n_events':scored_events, 'ess':2.0}
    def fake(*args,fold_audit,**kwargs):
        for _ in range(2 if repeat else 1):
            audit={'decision_date':row['date'].isoformat(), 'status':'scored',
                   'conditional_samples': 30, 'baseline_samples': 100,
                   'original_source_first_known_attested': False,
                   'promotion_authorized': False,
                   'broker_execution_allowed': False}
            if not omit_count: audit['eligible_events']=audited_events
            fold_audit.append(audit)
        return pd.DataFrame([row]*(2 if repeat else 1))
    monkeypatch.setattr(replay, 'walk_forward_event_score', fake)
    return replay.evaluate_hidden_oos_replay(spec(), {'prices':original_source()})


@pytest.mark.parametrize('audited_events', [7, 9, 8.5, None, True])
def test_scored_event_support_must_match_actual_audited_fold(monkeypatch,audited_events):
    with pytest.raises(ValueError,match='reconcile|audit|support'):
        run(monkeypatch, audited_events=audited_events)


def test_missing_audited_event_support_is_not_accepted(monkeypatch):
    with pytest.raises(ValueError,match='reconcile|audit|support'):
        run(monkeypatch,omit_count=True)


def test_matching_fake_dates_that_are_not_source_observations_fail(monkeypatch):
    with pytest.raises(ValueError,match='reconcile|audit|source'):
        run(monkeypatch,date='2026-11-03T16:00:00Z')


def test_duplicate_scored_dates_cannot_count_as_two_independent_folds(monkeypatch):
    with pytest.raises(ValueError,match='reconcile|audit|duplicate'):
        run(monkeypatch,repeat=True)


def test_real_source_matched_fold_support_remains_research_only(monkeypatch):
    report,evidence=run(monkeypatch)
    assert report['n_scored_published']==1
    assert evidence['scored_rows'][0]['eligible_events']==evidence['fold_audit'][0]['eligible_events']==8
    assert report['result_reason']=='UNVERIFIED_SOURCE'
    assert report['performance_verdict']=='INCONCLUSIVE'
    assert report['broker_execution_allowed'] is False
    assert report['promotion_authorized'] is False


def test_two_distinct_source_observed_scored_folds_reconcile_in_order(monkeypatch):
    dates=['2026-11-03T21:00:00Z','2026-11-10T21:00:00Z']
    records=[]
    def fake(*args,fold_audit,**kwargs):
        for i,date in enumerate(dates):
            fold_audit.append({'decision_date':pd.Timestamp(date).isoformat(),
                               'status':'scored','eligible_events':8+i,
                               'conditional_samples':30,'baseline_samples':100,
                               'original_source_first_known_attested': False,
                               'promotion_authorized': False,
                               'broker_execution_allowed': False})
            records.append({'date':pd.Timestamp(date),'ll_cond':.3,'ll_uncond':.1,
                            'll_gain':.2,'n_events':8+i,'ess':2.0})
        return pd.DataFrame(records)
    monkeypatch.setattr(replay,'walk_forward_event_score',fake)
    report,evidence=replay.evaluate_hidden_oos_replay(spec(268),{'prices':original_source(268)})
    assert report['n_scored_published']==2
    assert [x['eligible_events'] for x in evidence['scored_rows']]==[8,9]
    assert not report['broker_execution_allowed']


def test_declared_later_analog_inconclusive_still_publishes_no_scores(monkeypatch):
    def fake(*args,fold_audit,**kwargs):
        fold_audit.append({'decision_date':'2026-11-03T21:00:00+00:00',
                           'status':'synthetic_analog_inconclusive','eligible_events':0,
                           'original_source_first_known_attested': False,
                           'promotion_authorized': False,
                           'broker_execution_allowed': False})
        raise ValueError('synthetic analog unavailable')
    monkeypatch.setattr(replay,'walk_forward_event_score',fake)
    report,evidence=replay.evaluate_hidden_oos_replay(spec(268),{'prices':original_source(268)})
    assert report['result_reason']=='ANALOG_INCONCLUSIVE'
    assert report['n_scored_published']==0
    assert evidence['scored_rows']==[]
