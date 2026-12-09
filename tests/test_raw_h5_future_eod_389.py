"""Raw H5 cohort must not read future duplicate EOD day when replaying old as-of.

Original full cohort module executes; joint and synthetic result VALUE TYPES are used,
with test-only fabricated, non-broker metadata instead of upstream model fitting.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.joint_h5_eligibility import (
    _CAR,
    _PRICE,
    JointMatureH5Events,
)
from reflexive.research.hidden.synthetic import TypedSyntheticCAR
from reflexive.research.hidden.typed_raw_h5_cohort import build_typed_raw_h5_kde_cohort


def sample(*, future_dup=False, bad_future=False):
    idx = pd.bdate_range('2026-11-02', periods=15, tz='UTC')+pd.Timedelta(hours=21)
    decision = idx[10]
    if future_dup:
        idx=idx.append(pd.DatetimeIndex([idx[-1]+pd.Timedelta(hours=1)]))
    frame = pd.DataFrame({'SPY':100+np.arange(len(idx),dtype=float),
                          'QQQ':200+np.arange(len(idx),dtype=float)},index=idx)
    if bad_future:
        frame['SPY']=frame['SPY'].astype(object)
        frame.iloc[-1,0]='CORRUPTED FUTURE'
    joint=object.__new__(JointMatureH5Events)
    fields = {
        'event_response_schema':_CAR,
        'density_label_schema':_PRICE,
        'decision_asof':decision,
        'event_ids':('E1','E2'),
        'car_source_ends':(idx[5],idx[6]),
        'price_label_exits':(idx[6],idx[7]),
        '_events':(
            SimpleNamespace(event_id='E1',date=idx[1],event_car_family=_CAR),
            SimpleNamespace(event_id='E2',date=idx[2],event_car_family=_CAR),
        ),
    }
    for key,val in fields.items():object.__setattr__(joint,key,val)
    # Test-only immutable value, matching the producer's tuple-backed schema.
    # No CAR fit or source first-known attestation is claimed by this fixture.
    synthetic = object.__new__(TypedSyntheticCAR)
    for key, value in {
        "response_schema": _CAR,
        "response_origin": "event_inclusive",
        "horizon_source_sessions": 5,
        "decision_asof": decision,
        "ess": 1 / (0.6**2 + 0.4**2),
        "sigma": 1.0,
        "_assets": ("SPY", "QQQ"),
        "_values": (0.01, -0.01),
        "_event_ids": ("E1", "E2"),
        "_weights": (0.6, 0.4),
        "_distances": (0.1, 0.2),
    }.items():
        object.__setattr__(synthetic, key, value)
    return frame,joint,synthetic,decision


def run(sampled):
    frame,joint,synthetic,decision=sampled
    return build_typed_raw_h5_kde_cohort(joint,synthetic,frame,['SPY','QQQ'],'SPY',
                                         decision_asof=decision,min_conditional=1,min_baseline=1)


def test_future_duplicate_utc_source_day_cannot_change_past_raw_h5_cohort():
    original=run(sample())
    later=run(sample(future_dup=True))
    pd.testing.assert_series_equal(original.baseline_h5,later.baseline_h5)
    pd.testing.assert_series_equal(original.conditional_h5_weights,later.conditional_h5_weights)
    assert original.decision_asof==later.decision_asof
    assert later.broker_execution_allowed is False


def test_future_bad_cell_and_duplicate_day_do_not_rewrite_past_candidate_weights():
    baseline=run(sample())
    modified=run(sample(future_dup=True,bad_future=True))
    pd.testing.assert_series_equal(baseline.baseline_h5,modified.baseline_h5)
    pd.testing.assert_series_equal(baseline.conditional_h5_weights,modified.conditional_h5_weights)


def test_duplicate_day_inside_asof_looks_like_extra_market_session_and_is_denied():
    frame,joint,syn,t=sample()
    idx=frame.index.to_list();idx[4]=idx[3]+pd.Timedelta(hours=1)
    frame.index=pd.DatetimeIndex(idx)
    with pytest.raises(ValueError,match='source|UTC day'):
        run((frame,joint,syn,t))


def test_source_family_flags_remain_research_only():
    a=run(sample())
    assert a.baseline_samples==len(a.baseline_h5)
    assert a.density_label_schema==_PRICE
    assert a.event_eligibility_schema==_CAR
    assert a.original_source_first_known_attested is False
    assert a.promotion_authorized is False
    assert a.broker_execution_allowed is False


def test_future_price_change_without_new_day_does_not_rewrite_output():
    frm,j,s,t=sample()
    a=run((frm,j,s,t))
    future=frm.copy()
    future.iloc[-1,0]=999999
    b=run((future,j,s,t))
    pd.testing.assert_series_equal(a.baseline_h5,b.baseline_h5)
