"""Malformed confidence on an immature event must not disappear as an empty cohort.

Source-exact selector test; local EventRecord/make_events collaborators are intentionally
stubbed. No vendor-original first-known or trading authority is assumed.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.typed_walkforward_events import (
    select_asof_typed_car_events,
)


def inputs():
    index = pd.bdate_range('2026-11-09', periods=4, tz='UTC')
    neutral = pd.DataFrame({'GLD':[.01]*4, 'SPY':[.02]*4}, index=index)
    factors = pd.DataFrame({'LF1':[.1]*4}, index=index)
    return neutral, factors


def choose(raw):
    neutral, factors = inputs()
    return select_asof_typed_car_events(raw, neutral, factors, ['GLD','SPY'], decision_asof=neutral.index[-1])


@pytest.mark.parametrize('invalid', [True, False, np.float64(.5), '0.5', None,
                                      float('nan'), float('inf'), float('-inf'),
                                      -0.01, 1.01, {}, [], complex(0.5)])
def test_immature_invalid_source_confidence_never_hides_behind_empty_cohort(invalid):
    d=inputs()[0].index[0]
    with pytest.raises(ValueError, match='invalid raw event confidence'):
        choose([{'date':d,'source':'price_detector','confidence':invalid}])


@pytest.mark.parametrize('src', ['newsdb','hand_labeled','external', None])
def test_immature_non_detector_event_must_not_get_fabricated_default(src):
    d=inputs()[0].index[0]
    with pytest.raises(ValueError, match='missing raw event confidence'):
        choose([{'date':d,'source':src}])


def test_default_trusted_detector_research_weight_remains_compatible():
    d=inputs()[0].index[0]
    raw=[{'date':d,'source':'price_detector'}]
    original=copy.deepcopy(raw)
    assert choose(raw)==[]
    assert raw==original
    assert choose([{'date':d}])==[]


def test_explicit_valid_zero_and_one_remain_eligible_metadata_but_immature():
    d=inputs()[0].index[0]
    for confidence in (0, 1, .5, 1.0):
        assert choose([{'date':d,'source':'newsdb','confidence':confidence}])==[]


def test_original_379_source_uniqueness_gate_survives_metadata_validation():
    neutral, factors=inputs()
    dates=neutral.index.to_list()
    dates[1]=dates[0]+pd.Timedelta(hours=1)
    neutral.index=pd.DatetimeIndex(dates)
    factors.index=neutral.index
    with pytest.raises(ValueError, match='one observed source session per UTC day'):
        select_asof_typed_car_events([],neutral,factors,['GLD','SPY'],decision_asof=neutral.index[-1])
