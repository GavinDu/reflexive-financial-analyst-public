"""A future duplicate EOD bar may not rewrite a prior joint-H5 as-of cohort.

Runs byte-identical joint module; the untouched event producer/matrix collaborators
are local test shims. This cannot attest an exchange calendar or source custody.
"""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.joint_h5_eligibility import (
    select_joint_mature_car_and_raw_h5,
)


def frames(extra_duplicate=False, *, future_bad=False):
    idx=pd.bdate_range('2026-11-02', periods=8, tz='UTC')+pd.Timedelta(hours=21)
    # 9th row is a distinct instant on the 8th UTC day -- after the decision.
    if extra_duplicate:
        idx=idx.append(pd.DatetimeIndex([idx[-1]+pd.Timedelta(hours=1)]))
    close=pd.DataFrame({'GLD':100.+np.arange(len(idx)),
                        'SPY':200.+np.arange(len(idx))},index=idx)
    if future_bad:
        close['GLD']=close['GLD'].astype(object)
        close.iloc[-1,0]='UNOBSERVED FUTURE STRING'
    neutral=pd.DataFrame({'GLD':np.full(len(idx)-1,.01),
                          'SPY':np.full(len(idx)-1,.02)},index=idx[1:])
    factors=pd.DataFrame({'LF1':np.ones(len(idx)-1)},index=idx[1:])
    return close,neutral,factors


def choose(close,neutral,factors,*,decision=None):
    if decision is None:decision=close.index[5]
    return select_joint_mature_car_and_raw_h5(
        [],neutral,factors,close,['GLD','SPY'],target='GLD',decision_asof=decision)


def test_future_duplicate_utc_day_must_not_change_earlier_asof_empty_cohort():
    valid=frames()
    with_future=frames(extra_duplicate=True)
    a=choose(*valid)
    b=choose(*with_future)
    assert a.event_ids == b.event_ids == ()
    assert a.density_label_schema == b.density_label_schema
    assert a.decision_asof == b.decision_asof
    assert a.broker_execution_allowed is False


def test_future_bad_price_cell_after_decision_is_not_historical_price_evidence():
    valid=frames()
    corrupted=frames(extra_duplicate=True,future_bad=True)
    a=choose(*valid)
    b=choose(*corrupted)
    assert a.event_ids == b.event_ids == ()
    assert a.decision_asof == b.decision_asof


def test_source_duplicate_utc_day_at_or_before_asof_still_denied():
    close,neutral,factors=frames(extra_duplicate=True)
    with pytest.raises(ValueError,match='source|UTC day'):
        choose(close,neutral,factors,decision=close.index[-1])


def test_alignment_mismatch_never_accepted():
    close,neutral,factors=frames()
    neutral.index=neutral.index+pd.Timedelta(minutes=1)
    with pytest.raises(ValueError,match='align'):
        choose(close,neutral,factors)


def test_normal_decision_history_remains_research_only():
    close,neutral,factors=frames()
    out=choose(close,neutral,factors)
    assert out.event_ids==()
    assert out.original_source_first_known_attested is False
    assert out.promotion_authorized is False
    assert out.broker_execution_allowed is False
