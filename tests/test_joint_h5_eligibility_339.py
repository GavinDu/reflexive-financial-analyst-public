"""#339: CAR maturity precedes raw-price H5 by one observed source row."""
from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.joint_h5_eligibility import (
    JointMatureH5Events,
    select_joint_mature_car_and_raw_h5,
)
from reflexive.research.hidden.typed_walkforward_events import (
    select_asof_typed_car_events,
)


def source(n=10):
    price_idx = pd.bdate_range('2026-01-02', periods=n+1, tz='UTC')
    resid_idx = price_idx[1:]
    close = pd.DataFrame({'SPY': [100. + i for i in range(n+1)],
                          'QQQ': [200. + i for i in range(n+1)]}, index=price_idx)
    neutral = pd.DataFrame({'SPY': [0.1, -0.1] + [0.0]*(n-2),
                            'QQQ': [0.02]*n}, index=resid_idx)
    states = pd.DataFrame({'LF1': np.arange(n, dtype=float)}, index=resid_idx)
    raw = [{'date': resid_idx[k], 'confidence': 0.8-0.1*k,
            'source': 'price_detector'} for k in (0,1,2) if k < n]
    return close, neutral, states, raw


def joint(close=None, neutral=None, factors=None, raw=None, *, t=None, target='SPY'):
    c, n, f, r = source()
    c = c if close is None else close
    n = n if neutral is None else neutral
    f = f if factors is None else factors
    r = r if raw is None else raw
    t = n.index[5] if t is None else t
    return select_joint_mature_car_and_raw_h5(
        r, n, f, c, ['SPY','QQQ'], target=target, decision_asof=t)


def test_six_prices_five_residuals_mature_car_but_not_raw_h5():
    c, n, f, raw = source(5)
    car_only = select_asof_typed_car_events(raw, n, f, ['SPY','QQQ'],
                                           decision_asof=n.index[4])
    assert len(car_only) == 1
    assert car_only[0].typed_car_5d.last_observed_session == c.index[5]
    result = joint(c,n,f,raw,t=n.index[4])
    assert isinstance(result, JointMatureH5Events)
    assert result.event_ids == () and result.event_records == []
    assert not result.broker_execution_allowed
    assert result.event_response_schema.endswith('/arithmetic-residual-car/v1')
    assert result.density_label_schema.endswith('/raw-price-geometric-h5-decision-exclusive/v1')


def test_seven_prices_six_residuals_exact_raw_label_maturity():
    c, n, f, raw = source(6)
    car_only = select_asof_typed_car_events(raw, n, f, ['SPY','QQQ'],
                                           decision_asof=n.index[5])
    assert len(car_only) == 2
    result = joint(c,n,f,raw,t=n.index[5])
    assert len(result.event_ids) == 1
    assert result.event_records[0].date == n.index[0]
    assert result.price_label_exits == (c.index[6],)
    assert result.car_source_ends == (n.index[4],)
    assert result.price_label_exits[0] == n.index[5]


def test_eight_prices_seven_residuals_all_but_latest_mature_raw():
    c, n, f, raw = source(7)
    result = joint(c,n,f,raw,t=n.index[6])
    assert len(result.event_records) == 2
    assert result.price_label_exits == (c.index[6],c.index[7])
    assert all(a < b for a,b in zip(result.car_source_ends,result.price_label_exits))


def test_price_return_has_explicitly_different_numeric_semantics_from_car():
    c, n, f, raw = source(6)
    n.iloc[0,0] = -1.15
    result = joint(c,n,f,raw,t=n.index[5])
    assert result.event_records[0].typed_car_5d.abnormal_return_sum['SPY'] == pytest.approx(-1.25)
    assert c.loc[result.price_label_exits[0],'SPY']/c.loc[n.index[0],'SPY']-1 > 0
    assert result.event_records[0].response_5d.isna().all()
    assert not result.promotion_authorized


def test_weekend_not_calendar_day_and_no_synthetic_session_filler():
    c, n, f, raw = source(6)
    r = joint(c,n,f,raw,t=n.index[5])
    assert (r.price_label_exits[0] - r.event_records[0].date).days > 5
    assert r.price_label_exits[0] == c.index[6]


def test_mutating_future_numeric_price_and_residual_values_cannot_rewrite_cohort():
    c, n, f, raw = source(10)
    before = joint(c,n,f,raw,t=n.index[5])
    mutated = c.copy()
    mutated.iloc[7:, :] = 999999.
    n2 = n.copy(); n2.iloc[6:,:] = -999999.
    f2 = f.copy(); f2.iloc[6:,:] = 111111.
    after = joint(mutated,n2,f2,raw,t=n.index[5])
    assert before.event_ids == after.event_ids
    assert before.price_label_exits == after.price_label_exits
    pd.testing.assert_series_equal(before.event_records[0].typed_car_5d.abnormal_return_sum,
                                   after.event_records[0].typed_car_5d.abnormal_return_sum)


def test_bad_string_in_future_prices_does_not_poison_past_by_dtype_widening():
    c,n,f,r = source(10)
    before=joint(c,n,f,r,t=n.index[5])
    modified=c.astype(object)
    modified.iloc[-1,0]='future-only-poison'
    after=joint(modified,n,f,r,t=n.index[5])
    assert before.event_ids==after.event_ids


def test_observed_string_or_bool_price_refused_without_numeric_coercion():
    c,n,f,r=source(7)
    for bad in ('100.0',True,False,None):
        modified=c.astype(object)
        modified.iloc[0,0]=bad
        with pytest.raises(ValueError,match='coercive|nonnumeric|price'):
            joint(modified,n,f,r,t=n.index[6])


def test_missing_nonpositive_nan_and_inf_price_refused():
    c,n,f,r=source(7)
    for bad in (0.,-1.,np.nan,np.inf,-np.inf):
        modified=c.copy(); modified.iloc[2,0]=bad
        with pytest.raises(ValueError,match='price|marks'):
            joint(modified,n,f,r,t=n.index[6])


def test_raw_price_ratio_overflow_rejected_before_kde():
    c,n,f,r=source(7)
    c.iloc[0,0]=1e-308
    c.iloc[5,0]=1e308
    with pytest.raises(ValueError,match='overflow|underflow'):
        joint(c,n,f,r,t=n.index[6])


def test_fake_exact_minus_one_raw_price_return_underflow_rejected():
    c,n,f,r=source(7)
    c.iloc[0,0]=1e308
    c.iloc[5,0]=1e-308
    with pytest.raises(ValueError,match='overflow|underflow'):
        joint(c,n,f,r,t=n.index[6])


def test_price_close_leading_extra_observation_is_required():
    c,n,f,r=source(7)
    with pytest.raises(ValueError,match='align|source'):
        joint(c.iloc[1:],n,f,r,t=n.index[6])
    with pytest.raises(ValueError,match='align|source'):
        joint(c.iloc[:-1],n,f,r,t=n.index[6])


def test_price_asset_order_and_target_identity_refused():
    c,n,f,r=source(7)
    with pytest.raises(ValueError,match='align|source'):
        joint(c[['QQQ','SPY']],n,f,r,t=n.index[6])
    with pytest.raises(ValueError,match='asset|target'):
        joint(c,n,f,r,t=n.index[6],target='BTC')


def test_naive_price_or_decision_clocks_denied():
    c,n,f,r=source(7)
    with pytest.raises(ValueError,match='source|decision|aware'):
        joint(c.tz_localize(None),n,f,r,t=n.index[6])
    with pytest.raises(ValueError,match='source|decision|aware'):
        joint(c,n,f,r,t=n.index[6].tz_localize(None))


def test_nonobserved_shifted_close_and_nonobserved_decision_refused():
    c,n,f,r=source(7)
    shifted=c.copy()
    shifted.index=shifted.index+pd.Timedelta(seconds=1)
    with pytest.raises(ValueError,match='align|source'):
        joint(shifted,n,f,r,t=n.index[6])
    with pytest.raises(ValueError,match='decision|source'):
        joint(c,n,f,r,t=n.index[6]+pd.Timedelta(seconds=1))


def test_future_raw_event_and_unknown_event_date_not_hidden_by_raw_filter():
    c,n,f,r=source(10)
    extra=r+[{'date':n.index[9], 'confidence':1.}]
    with pytest.raises(ValueError,match='future|decision'):
        joint(c,n,f,extra,t=n.index[5])
    extra=r+[{'date':c.index[0], 'confidence':1.}]
    with pytest.raises(ValueError,match='source|observed'):
        joint(c,n,f,extra,t=n.index[5])


def test_empty_raw_event_list_returns_explicit_nontradable_empty_cohort():
    c,n,f,_r=source(7)
    result=joint(c,n,f,[],t=n.index[6])
    assert result.event_records == []
    assert result.event_ids == ()
    assert result.original_source_first_known_attested is False


def test_defensive_clones_prevent_mutating_past_frozen_cohort():
    c,n,f,r=source(7)
    result=joint(c,n,f,r,t=n.index[6])
    copy1=result.event_records
    copy1[0].confidence=0.
    copy1[0].typed_car_5d=None
    assert result.event_records[0].confidence>0
    assert result.event_records[0].typed_car_5d is not None
    with pytest.raises((FrozenInstanceError,AttributeError,TypeError)):
        result.broker_execution_allowed = True


def test_source_input_frames_and_event_dicts_never_mutated():
    c,n,f,r=source(7)
    original_c=c.copy(deep=True)
    original_n=n.copy(deep=True)
    original_f=f.copy(deep=True)
    original_r=[dict(e) for e in r]
    joint(c,n,f,r,t=n.index[6])
    pd.testing.assert_frame_equal(c,original_c)
    pd.testing.assert_frame_equal(n,original_n)
    pd.testing.assert_frame_equal(f,original_f)
    assert r == original_r


def test_multiple_price_marks_on_one_utc_day_not_mislabeled_as_extra_sessions():
    c,n,f,r=source(10)
    changed=c.copy()
    rows=list(changed.index)
    rows[1]=rows[0] + pd.Timedelta(hours=2)
    changed.index=pd.DatetimeIndex(rows)
    residual=n.copy()
    residual.index=changed.index[1:]
    factors=f.copy()
    factors.index=changed.index[1:]
    events=[{**e, "date": changed.index[i+1]} for i,e in enumerate(r)]
    with pytest.raises(ValueError,match="align|source"):
        joint(changed,residual,factors,events,t=changed.index[6])
