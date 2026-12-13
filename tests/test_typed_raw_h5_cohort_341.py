"""#341: typed CAR contributor dates/weights, *only* raw-price H5 KDE labels."""
from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.joint_h5_eligibility import (
    select_joint_mature_car_and_raw_h5,
)
from reflexive.research.hidden.synthetic import synthetic_event
from reflexive.research.hidden.typed_raw_h5_cohort import (
    RawPriceH5KDECohort,
    build_typed_raw_h5_kde_cohort,
)


def inputs(n=20, d=12):
    close_idx = pd.bdate_range('2026-01-02',periods=n+1,tz='UTC')
    residual_idx=close_idx[1:]
    close=pd.DataFrame({'SPY':[100. + i*1.0 for i in range(n+1)],
                        'QQQ':[200. + i*0.5 for i in range(n+1)]},index=close_idx)
    neutral=pd.DataFrame({'SPY':[0.1,-0.1]+[0.]* (n-2),
                          'QQQ':[0.02]*n},index=residual_idx)
    states=pd.DataFrame({'LF1':np.arange(n,dtype=float)},index=residual_idx)
    raw=[{'date':residual_idx[i],'confidence':0.8-0.1*i,
          'source':'price_detector'} for i in (0,1,2)]
    t=residual_idx[d]
    j=select_joint_mature_car_and_raw_h5(raw,neutral,states,close,['SPY','QQQ'],
                                         target='SPY',decision_asof=t)
    syn=synthetic_event(states.loc[t],j.event_records,['SPY','QQQ'],horizon='5d',
                        response_family='typed_car_h5',
                        source_sessions=neutral.index[:d+1],decision_asof=t)
    return close,neutral,states,raw,t,j,syn


def cohort(c=None,j=None,s=None,*,t=None,assets=None,target='SPY',min_c=30,min_b=100):
    close,_neutral,_states,_raw,decision,joint,syn=inputs()
    return build_typed_raw_h5_kde_cohort(
        joint if j is None else j,
        syn if s is None else s,
        close if c is None else c,
        ['SPY','QQQ'] if assets is None else assets,
        target,decision_asof=decision if t is None else t,
        min_conditional=min_c,min_baseline=min_b)


def test_identical_raw_h5_value_grid_for_candidate_and_baseline():
    c,_n,_f,_raw,t,j,s=inputs()
    result=build_typed_raw_h5_kde_cohort(j,s,c,['SPY','QQQ'],'SPY',decision_asof=t)
    assert isinstance(result,RawPriceH5KDECohort)
    assert result.density_label_schema == j.density_label_schema
    assert result.event_eligibility_schema == s.response_schema
    assert result.baseline_samples == len(result.baseline_h5)
    assert result.conditional_samples == int(result.conditional_mask.sum())
    assert result.conditional_h5_weights.index.equals(result.baseline_h5.index)
    assert result.baseline_h5.iloc[0] == pytest.approx(c['SPY'].iloc[5]/c['SPY'].iloc[0]-1)
    assert result.conditional_h5_weights.gt(0).any()
    assert result.density_support_status == 'INCONCLUSIVE_INSUFFICIENT_H5_SOURCE_SUPPORT'
    assert not result.broker_execution_allowed
    assert not result.original_source_first_known_attested


def test_source_weights_map_to_event_close_date_not_response_end():
    c,_n,_f,_raw,t,j,s=inputs()
    result=cohort(c,j,s,t=t)
    start=result.baseline_h5.index
    contributor_dates={e.event_id:e.date for e in j.event_records}
    anchors=pd.Series(0.,index=start)
    for eid,wt in s.weights.items():
        anchors.loc[contributor_dates[eid]] += wt
    expected=anchors.rolling(5,min_periods=1).mean()
    pd.testing.assert_series_equal(result.conditional_h5_weights,expected)
    assert result.conditional_h5_weights.sum() > 0


def test_only_numeric_residual_car_magnitude_change_never_alters_raw_kde():
    c,n,f,raw,t,j,s=inputs()
    before=cohort(c,j,s,t=t)
    changed=n.copy(); changed.iloc[0,0] = -1.15
    other=select_joint_mature_car_and_raw_h5(raw,changed,f,c,['SPY','QQQ'],
                                              target='SPY',decision_asof=t)
    after_s=synthetic_event(f.loc[t],other.event_records,['SPY','QQQ'],horizon='5d',
                            response_family='typed_car_h5',
                            source_sessions=changed.index[:changed.index.get_loc(t)+1],
                            decision_asof=t)
    after=cohort(c,other,after_s,t=t)
    assert other.event_records[0].typed_car_5d.abnormal_return_sum['SPY'] < -1.
    assert before.density_label_schema == after.density_label_schema
    pd.testing.assert_series_equal(before.baseline_h5,after.baseline_h5)
    pd.testing.assert_series_equal(before.conditional_h5_weights,after.conditional_h5_weights)
    pd.testing.assert_series_equal(before.conditional_mask,after.conditional_mask)


def test_factor_states_legitimately_change_contributor_weights_not_price_labels():
    c,n,f,raw,t,j,s=inputs()
    before=cohort(c,j,s,t=t)
    changed=f.copy(); changed.iloc[1,0]+=1.0
    other=select_joint_mature_car_and_raw_h5(raw,n,changed,c,['SPY','QQQ'],
                                              target='SPY',decision_asof=t)
    after_s=synthetic_event(changed.loc[t],other.event_records,['SPY','QQQ'],horizon='5d',
                            response_family='typed_car_h5',
                            source_sessions=n.index[:n.index.get_loc(t)+1],decision_asof=t)
    after=cohort(c,other,after_s,t=t)
    pd.testing.assert_series_equal(before.baseline_h5,after.baseline_h5)
    assert not before.conditional_h5_weights.equals(after.conditional_h5_weights)


def test_future_price_values_do_not_rewrite_historical_sample_or_weights():
    c,_n,_f,_raw,t,j,s=inputs()
    before=cohort(c,j,s,t=t)
    future=c.copy()
    future.iloc[c.index.get_loc(t)+1:,:]=999999
    after=cohort(future,j,s,t=t)
    pd.testing.assert_series_equal(before.baseline_h5,after.baseline_h5)
    pd.testing.assert_series_equal(before.conditional_h5_weights,after.conditional_h5_weights)


def test_future_only_string_does_not_coerce_observed_prices():
    c,_n,_f,_raw,t,j,s=inputs()
    future=c.astype(object)
    future.iloc[-1,0]='future-unobserved'
    before=cohort(c,j,s,t=t)
    after=cohort(future,j,s,t=t)
    pd.testing.assert_series_equal(before.baseline_h5,after.baseline_h5)


def test_not_realized_future_oos_and_insufficient_support_stays_inconclusive():
    c,_n,_f,_raw,t,j,s=inputs()
    res=cohort(c,j,s,t=t)
    assert res.baseline_h5.index[-1]+pd.Timedelta(days=1) <= t
    assert res.density_support_ready is False
    res_small=cohort(c,j,s,t=t,min_c=1,min_b=1)
    assert res_small.density_support_ready is True
    assert res_small.density_support_status == 'MODELED_SOURCE_SUPPORT_ONLY'
    assert not hasattr(res,'realized')
    assert not hasattr(res,'arithmetic_event_car')


def test_wrong_type_legacy_synthetic_dict_refused():
    c,_n,_f,_raw,t,j,s=inputs()
    with pytest.raises(ValueError,match='famil'):
        cohort(c,j,{'contributors':s.contributors},t=t)


def test_invalid_decision_clock_family_mismatch_refused():
    c,_n,_f,_raw,t,j,s=inputs()
    with pytest.raises(ValueError,match='clocks'):
        cohort(c,j,s,t=t+pd.Timedelta(seconds=1))
    with pytest.raises(ValueError,match='clocks'):
        cohort(c,j,s,t=t.tz_localize(None))
    with pytest.raises(ValueError,match='famil'):
        object.__setattr__(s,'response_schema','rfa/event-response/raw-price-geometric-h5-decision-exclusive/v1')
        cohort(c,j,s,t=t)


def test_contributor_from_different_joint_cohort_refused():
    c,_n,_f,_raw,t,j,s=inputs()
    object.__setattr__(s,'_event_ids',('FAKE','EV2','EV3'))
    with pytest.raises(ValueError,match='contribution'):
        cohort(c,j,s,t=t)


def test_duplicate_or_negative_weights_denied_even_with_forged_typed_car_result():
    c,_n,_f,_raw,t,j,s=inputs()
    object.__setattr__(s,'_weights',(1.,0.,0.))
    with pytest.raises(ValueError,match='contribution'):
        cohort(c,j,s,t=t)


def test_nonfinite_and_coercive_contributor_weights_denied():
    for bad in (float('nan'),float('inf'),-1.,True,'0.1'):
        c,_n,_f,_raw,t,j,s=inputs()
        a=list(s._weights)
        a[0]=bad
        object.__setattr__(s,'_weights',tuple(a))
        with pytest.raises((ValueError,TypeError),match='contribution|compatible|float'):
            cohort(c,j,s,t=t)


def test_mature_joint_source_clocks_not_forgeable_for_raw_kde():
    c,_n,_f,_raw,t,j,s=inputs()
    exit_marks=list(j.price_label_exits)
    exit_marks[0]=t
    object.__setattr__(j,'price_label_exits',tuple(exit_marks))
    with pytest.raises(ValueError,match='clock'):
        cohort(c,j,s,t=t)


def test_raw_price_asset_reordering_and_missing_target_denied():
    c,_n,_f,_raw,t,j,s=inputs()
    with pytest.raises(ValueError,match='source'):
        cohort(c[['QQQ','SPY']],j,s,t=t)
    with pytest.raises(ValueError,match='source'):
        cohort(c,j,s,t=t,target='BTC')
    with pytest.raises(ValueError,match='source'):
        cohort(c,j,s,t=t,assets=['SPY'])


def test_raw_source_missing_or_nonnumeric_prices_denied():
    c,_n,_f,_raw,t,j,s=inputs()
    for bad in (0.,-1.,np.nan,np.inf):
        changed=c.copy()
        changed.iloc[2,0]=bad
        with pytest.raises(ValueError,match='marks|price'):
            cohort(changed,j,s,t=t)
    changed=c.astype(object)
    changed.iloc[0,0]='100'
    with pytest.raises(ValueError,match='marks|coercive'):
        cohort(changed,j,s,t=t)


def test_raw_source_ratio_overflow_and_faked_minus_one_denied():
    c,_n,_f,_raw,t,j,s=inputs()
    for start,end in ((1e-308,1e308),(1e308,1e-308)):
        changed=c.copy()
        changed.iloc[0,0]=start
        changed.iloc[5,0]=end
        with pytest.raises(ValueError,match='overflow|underflow'):
            cohort(changed,j,s,t=t)


def test_duplicate_session_on_one_utc_day_is_not_an_extra_h5_label():
    c,_n,_f,_raw,t,j,s=inputs()
    changed=c.copy()
    ix=list(changed.index);ix[1]=ix[0]+pd.Timedelta(hours=1)
    changed.index=pd.DatetimeIndex(ix)
    with pytest.raises(ValueError,match='source'):
        cohort(changed,j,s,t=t)


def test_source_snapshot_accessor_mutation_cannot_rewrite_original():
    c,_n,_f,_raw,t,j,s=inputs()
    result=cohort(c,j,s,t=t)
    before=result.baseline_h5.copy()
    changed=result.baseline_h5
    changed.iloc[0]=999999
    w=result.conditional_h5_weights
    w.iloc[0]=1e99
    pd.testing.assert_series_equal(result.baseline_h5,before)
    assert result.conditional_h5_weights.iloc[0]<1e99
    with pytest.raises((FrozenInstanceError,AttributeError,TypeError)):
        result.broker_execution_allowed=True


def test_no_silent_density_fit_without_contributors():
    c,_n,_f,_raw,t,j,s=inputs()
    object.__setattr__(s,'_event_ids',())
    object.__setattr__(s,'_weights',())
    object.__setattr__(s,'_distances',())
    with pytest.raises(ValueError,match='contributor|contribution'):
        cohort(c,j,s,t=t)


def test_density_support_thresholds_require_real_integers():
    c,_n,_f,_raw,t,j,s=inputs()
    for bad in (0,-1,True,1.5,'30'):
        with pytest.raises(ValueError,match='support'):
            cohort(c,j,s,t=t,min_c=bad)
