"""Actual synthetic.py integration, backed by exact reconstructed sources."""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.events import EventRecord
from reflexive.research.hidden.synthetic import (
    contradictory_events,
    similar_events,
    state_distances,
    synthetic_event,
)


def event(i, factor, result=0.01):
    return EventRecord(
        event_id=f"EV-{i}", date=pd.Timestamp('2024-01-02') + pd.Timedelta(days=i),
        label='modeled', event_type='labeled',
        response_5d=pd.Series({'GLD': result, 'VOO': -result}),
        response_1d=pd.Series({'GLD': result / 5, 'VOO': -result / 5}),
        factor_state=pd.Series(factor), confidence=.8,
    )


def test_unavailable_state_excluded_from_kernel_weight_and_similar_events():
    ev = [event(1, {'LF1':0.,'LF2':0.}),
          event(2, {'LF1':1.,'LF2':1.}),
          event(3, {'LF1':2.,'LF2':2.}),
          event(4, {'LF1':1.,'LF2':np.nan}, result=.60)]
    state = pd.Series({'LF1':1.,'LF2':1.})
    res = synthetic_event(state, ev, ['GLD','VOO'], horizon='5d')
    assert 'EV-4' not in res['weights']
    assert np.isfinite(res['response']).all()
    assert set(res['weights'].index) == {'EV-1','EV-2','EV-3'}
    assert 'EV-4' not in set(similar_events(state,ev,n=10)['event_id'])
    assert 'EV-4' not in set(contradictory_events(state,ev,'GLD',n=10)['event_id'])


def test_typed_true_zero_factor_state_preserves_valid_analog():
    ev=[event(1, {'LF1':0.},result=0.), event(2, {'LF1':1.},result=.02)]
    d=state_distances(pd.Series({'LF1':0.}), ev)
    assert d['EV-1'] == pytest.approx(0.)
    res=synthetic_event(pd.Series({'LF1':0.}),ev,['GLD','VOO'])
    assert set(res['weights'].index) == {'EV-1','EV-2'}
    assert res['weights'].sum()==pytest.approx(1.)


def test_unidentifiable_uniform_factor_stays_inconclusive():
    ev=[event(1, {'LF1':0.}),event(2,{'LF1':0.})]
    with pytest.raises(ValueError,match='unidentifiable'):
        synthetic_event(pd.Series({'LF1':0.}), ev, ['GLD','VOO'])


def test_missing_current_state_never_issues_synthetic_response():
    ev=[event(1,{'LF1':0.}),event(2,{'LF1':1.})]
    with pytest.raises(ValueError,match='not fully observed'):
        synthetic_event(pd.Series({'LF1':np.nan}),ev,['GLD','VOO'])


def test_missing_event_response_remains_refused_after_state_filtering():
    ev=[event(1,{'LF1':0.}),event(2,{'LF1':1.})]
    ev[1].response_5d['GLD']=np.nan
    with pytest.raises(ValueError,match='incomplete historical event/asset'):
        synthetic_event(pd.Series({'LF1':0.5}),ev,['GLD','VOO'])


def test_sources_are_not_mutated_by_successful_kernel_distance():
    ev=[event(1, {'LF1':0.}),event(2, {'LF1':1.})]
    before=[e.factor_state.copy(deep=True) for e in ev]
    state=pd.Series({'LF1':.5})
    old=state.copy(deep=True)
    synthetic_event(state,ev,['GLD','VOO'])
    pd.testing.assert_series_equal(state,old)
    for x,y in zip(ev,before): pd.testing.assert_series_equal(x.factor_state,y)
