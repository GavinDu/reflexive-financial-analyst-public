"""#355: unidentifiable factor states cannot conceal malformed confidence."""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.events import EventRecord
from reflexive.research.hidden.synthetic import (
    contradictory_events,
    similar_events,
    synthetic_event,
)

_UNSET = object()


def fixture(bad=_UNSET, missing=True):
    now=pd.Series({'LF1':0.6})
    dates=pd.bdate_range('2026-01-05',periods=3,tz='UTC')
    evs=[]
    for i,source in enumerate((0.,1.,2.)):
        evs.append(EventRecord(event_id=f'EV-{i}',date=dates[i],
            label=f'e{i}',event_type='price_shock',
            factor_state=pd.Series({'LF1':source}),
            response_1d=pd.Series({'SPY':0.01}),
            response_5d=pd.Series({'SPY':0.04+i*.01}),
            confidence=.7, source='price_detector'))
    if missing:evs[2].factor_state=pd.Series({'LF1':np.nan})
    if bad is not _UNSET:evs[2].confidence=bad
    return now,evs


@pytest.mark.parametrize('bad',[True, '0.8', np.float64(.8), np.nan,
                               np.inf, -0.1, 1.1, None, [], {}])
def test_malformed_confidence_is_not_concealed_by_missing_factor_state(bad):
    now,evs=fixture(bad=bad)
    with pytest.raises(ValueError,match='confidence'):
        synthetic_event(now,evs,['SPY'],horizon='5d')
    with pytest.raises(ValueError,match='confidence'):
        similar_events(now,evs)
    with pytest.raises(ValueError,match='confidence'):
        contradictory_events(now,evs,'SPY')


def test_valid_missing_state_is_excluded_without_zero_imputation():
    now,evs=fixture()
    r=synthetic_event(now,evs,['SPY'],horizon='5d')
    assert set(r['weights'].index)=={'EV-0','EV-1'}
    assert 'EV-2' not in set(similar_events(now,evs).event_id)


def test_valid_measured_zero_is_comparable_and_confidence_zero_not_exposure():
    now,evs=fixture(missing=False)
    evs[2].confidence=0.
    r=synthetic_event(now,evs,['SPY'],horizon='5d')
    assert len(r['weights'])==2
    assert set(r['weights'].index)=={'EV-0','EV-1'}
    assert abs(r['weights'].sum()-1.)<1e-12


def test_confidence_is_checked_even_when_single_event_has_no_source_state():
    now,evs=fixture()
    evs[0].factor_state=pd.Series({'LF1':np.nan})
    evs[1].factor_state=pd.Series({'LF1':np.nan})
    evs[2].confidence='forged'
    with pytest.raises(ValueError,match='confidence'):
        synthetic_event(now,evs,['SPY'],horizon='5d')


def test_invalid_state_stays_infinite_not_a_zero_distance_competitor():
    now,evs=fixture()
    r=synthetic_event(now,evs,['SPY'],horizon='5d')
    assert len(r['weights'])==2 and 'EV-2' not in r['weights']
