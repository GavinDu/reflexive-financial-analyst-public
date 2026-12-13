"""Atomic #351: preregister all-asset beta-ready floor before raw H5 source KDE.

No original first-known market clock, fitted independent crossfold basis, broker
cash/fees or paper/live trading evidence is inferred by these source tests.
"""
from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden import events, walkforward
from reflexive.research.hidden.beta_ready_source import (
    BetaReadySourceCohort,
    select_beta_ready_source_cohort,
)


def sample(n=25, prefix=7):
    idx = pd.bdate_range('2026-01-05', periods=n, tz='UTC')
    returns = pd.DataFrame({
        'SPY': np.linspace(-.05, .07, n),
        'QQQ': np.linspace(.025, .015, n),
    }, index=idx)
    returns.iloc[:prefix, :] = np.nan
    raw = [{'date':idx[j], 'source':'price_detector', 'confidence':.7,
            'label':f'shock{j}', 'event_type':'price_shock', 'n_assets':2}
           for j in (2, 5, 9, 13, 16)]
    return idx, returns, raw


def selection(source=None, raw=None, *, decision=None, assets=None):
    idx, neutral, original = sample()
    neutral = neutral if source is None else source
    raw = original if raw is None else raw
    decision = idx[20] if decision is None else decision
    return select_beta_ready_source_cohort(
        raw, neutral, ['SPY', 'QQQ'] if assets is None else assets,
        decision_asof=decision,
    )


def test_exact_all_asset_beta_availability_floor_is_before_labels():
    idx, neutral, raw = sample()
    result = selection(neutral, raw)
    assert isinstance(result, BetaReadySourceCohort)
    assert result.beta_ready_start == idx[7]
    assert result.pre_beta_unobserved_rows == 7
    assert result.pre_beta_excluded_events == 2
    assert result.retained_event_count == 3
    assert [r['date'] for r in result.raw_events] == [idx[9], idx[13], idx[16]]
    assert all(type(r['confidence']) is float for r in result.raw_events)
    assert result.decision_asof == idx[20]
    assert result.source_first_known_attested is False
    assert result.broker_execution_allowed is False
    assert result.promotion_authorized is False


def test_partial_asset_warmup_does_not_select_earlier_incomplete_row():
    idx, neutral, raw = sample()
    neutral.loc[idx[6], 'SPY'] = 0.01
    result = selection(neutral, raw)
    assert result.beta_ready_start == idx[7]


def test_a_later_missing_beta_any_asset_fails_whole_cohort_without_cherry_picking():
    idx, neutral, raw = sample()
    neutral.loc[idx[15], 'QQQ'] = np.nan
    with pytest.raises(ValueError, match='noncontiguous'):
        selection(neutral, raw)


def test_later_bad_beta_even_if_no_event_on_that_date_refuses_all():
    idx, neutral, raw = sample()
    neutral.loc[idx[17], 'SPY'] = np.nan
    with pytest.raises(ValueError, match='noncontiguous'):
        selection(neutral, raw)


def test_infinite_beta_source_is_not_a_valid_residual():
    idx, neutral, raw = sample()
    neutral.loc[idx[11], 'SPY'] = float('inf')
    with pytest.raises(ValueError, match='infinite'):
        selection(neutral, raw)


def test_no_complete_beta_source_is_unidentifiable_not_zero_fill():
    _idx, neutral, raw = sample()
    neutral['SPY'] = np.nan
    with pytest.raises(ValueError, match='no identifiable'):
        selection(neutral, raw)


def test_complete_source_starts_at_first_residual_observation():
    idx, neutral, raw = sample(prefix=0)
    result = selection(neutral, raw)
    assert result.beta_ready_start == idx[0]
    assert result.pre_beta_excluded_events == 0
    assert result.retained_event_count == 5


def test_future_source_poison_does_not_change_past_decision_cohort():
    _idx, neutral, raw = sample()
    before = selection(neutral, raw)
    altered = neutral.copy()
    altered.iloc[21:, :] = np.inf
    after = selection(altered, raw)
    assert before == after


def test_valid_carb_residual_less_than_minus_one_is_not_an_invalid_beta():
    idx, neutral, raw = sample()
    neutral.loc[idx[10], 'SPY'] = -1.15
    result = selection(neutral, raw)
    assert result.pre_beta_excluded_events == 2
    assert result.retained_event_count == 3


def test_raw_event_source_future_rejected_before_pre_beta_exclusion():
    idx, neutral, raw = sample()
    with pytest.raises(ValueError, match='outside observed'):
        selection(neutral, raw + [{'date':idx[22], 'source':'price_detector',
                                   'confidence':.7}])


def test_bad_pre_beta_raw_confidence_cannot_hide_in_warmup():
    _idx, neutral, raw = sample()
    invalid = [dict(raw[0], confidence=np.float64(.7))] + raw[1:]
    with pytest.raises(ValueError, match='literal confidence'):
        selection(neutral, invalid)


def test_bad_pre_beta_source_date_never_inferred_as_midnight():
    _idx, neutral, raw = sample()
    invalid = [dict(raw[0], date=raw[0]['date'].tz_localize(None))] + raw[1:]
    with pytest.raises(ValueError, match='aware'):
        selection(neutral, invalid)


def test_nonobserved_early_event_cannot_be_hidden_by_warmup_filter():
    idx, neutral, raw = sample()
    invalid = [dict(raw[0], date=idx[0]-pd.Timedelta(days=1))] + raw[1:]
    with pytest.raises(ValueError, match='outside observed'):
        selection(neutral, invalid)


def test_duplicate_early_detector_identity_fails_even_when_both_pre_beta():
    _idx, neutral, raw = sample()
    with pytest.raises(ValueError, match='duplicated'):
        selection(neutral, raw + [dict(raw[0])])


def test_nonliteral_source_breadth_or_nonlinear_metadata_denied():
    _idx, neutral, raw = sample()
    with pytest.raises(ValueError, match='breadth'):
        selection(neutral, [dict(raw[0], n_assets=np.int64(2))] + raw[1:])
    with pytest.raises(ValueError, match='unsupported'):
        selection(neutral, [dict(raw[0], authority=True)] + raw[1:])


def test_pure_gate_rejects_other_news_family_without_verified_first_known():
    _idx, neutral, raw = sample()
    with pytest.raises(ValueError, match='price-detector'):
        selection(neutral, [dict(raw[0], source='newsdb')] + raw[1:])


def test_source_panel_must_be_source_aligned_typed_and_aware():
    _idx, neutral, raw = sample()
    for malformed in (neutral.iloc[::-1], neutral.tz_localize(None),
                      neutral[['QQQ','SPY']],
                      pd.concat([neutral.iloc[[0]], neutral])):
        with pytest.raises(ValueError, match='source|asset'):
            selection(malformed, raw)


def test_cutoff_must_be_exact_observed_source_bar():
    idx, neutral, raw = sample()
    for when in (idx[20].tz_localize(None), idx[20]+pd.Timedelta(seconds=1)):
        with pytest.raises(ValueError, match='decision'):
            selection(neutral, raw, decision=when)


def test_defensive_source_event_copy_does_not_mutate_original():
    idx, neutral, raw = sample()
    before_neutral=neutral.copy(deep=True)
    original_events=[dict(e) for e in raw]
    result=selection(neutral, raw)
    records=result.raw_events
    records[0]['confidence'] = 0.0
    records[0]['date'] = idx[1]
    assert result.raw_events[0]['confidence'] == .7
    assert result.raw_events[0]['date'] == idx[9]
    assert raw == original_events
    pd.testing.assert_frame_equal(neutral, before_neutral)
    with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
        result.promotion_authorized = True


def test_zero_complete_prefix_does_not_hide_broken_later_residual():
    _idx, neutral, raw = sample(prefix=0)
    neutral.iloc[-5, 0] = np.nan
    with pytest.raises(ValueError, match='noncontiguous'):
        selection(neutral, raw)


def test_source_boundary_is_invariant_to_only_car_magnitude_after_identification():
    _idx, neutral, raw = sample()
    first = selection(neutral, raw)
    altered = neutral.copy()
    altered.iloc[9, 0] = -1.15
    after = selection(altered, raw)
    assert first.beta_ready_start == after.beta_ready_start
    assert first.raw_events == after.raw_events


def test_unmocked_actual_detector_and_real_kde_share_beta_ready_baseline_grid(monkeypatch):
    # Actual real detector + original frozen PCA/beta + SciPy KDE; no mocked
    # shock selection or invented raw-price KDE input values.
    rng = np.random.default_rng(10)
    idx = pd.bdate_range('2024-01-02', periods=420, tz='UTC')
    raw_rets = rng.normal(0, 0.01, (len(idx), 4))
    raw_rets[[70, 85, 105, 160, 176, 200, 226, 251, 271, 288, 300, 316, 329], :] *= 12
    panel = pd.DataFrame(100*np.exp(np.cumsum(raw_rets,axis=0)),index=idx,
                         columns=['SPY','QQQ','IWM','DIA'])
    actual_detector = events.detect_price_shocks(panel, z_thresh=3., min_assets=2)
    assert len(actual_detector) >= 8
    assert min(panel.index.get_loc(e['date']) for e in actual_detector) < 127
    real_kde=walkforward.gaussian_kde
    calls=[]
    def audit_kde(values, *args, **kwargs):
        calls.append((np.asarray(values, dtype=float),kwargs.get('weights')))
        return real_kde(values,*args,**kwargs)
    monkeypatch.setattr(walkforward,'gaussian_kde',audit_kde)
    audit=[]
    scored=walkforward.walk_forward_event_score(panel,'SPY',horizon=5,step=20,
        n_factors=2,min_events=2,z_thresh=3.,min_assets=2,
        factor_basis='train_frozen',event_response_family='typed_car_h5',
        fold_audit=audit)
    assert len(scored) == 5
    assert all(r['status']=='scored' for r in audit[3:])
    assert all(r['excluded_pre_beta_shocks']==3 for r in audit[3:])
    assert all(r['beta_ready_source_start']==idx[127].isoformat() for r in audit[3:])
    assert len(calls)==2*len(scored)
    for k,record in enumerate(audit[3:]):
        cond,base=calls[2*k:2*k+2]
        # Every fold's baseline raw returns start at SAME predeclared all-asset
        # beta-ready source row as the conditional-event source universe.
        original=walkforward._forward_returns(panel.loc[:pd.Timestamp(record['decision_date']),
                                             'SPY'],5).dropna()
        expected=original.loc[idx[127]:].to_numpy()
        np.testing.assert_allclose(base[0],expected,rtol=0,atol=0)
        assert np.isin(cond[0],base[0]).all()
        assert record['baseline_samples']==len(base[0])
        assert record['conditional_samples']==len(cond[0])
        assert record['original_source_first_known_attested'] is False
        assert record['broker_execution_allowed'] is False



def test_source_rows_same_utc_day_are_not_two_beta_training_sessions():
    _idx, neutral, raw = sample()
    ix=list(neutral.index)
    ix[1]=ix[0]+pd.Timedelta(hours=2)
    neutral.index=pd.DatetimeIndex(ix)
    # The beta source validator must fail BEFORE dropping early events.
    with pytest.raises(ValueError, match='source'):
        selection(neutral, raw)


def test_source_window_memory_limit_fails_closed_before_allocation():
    ix=pd.bdate_range('2024-01-02',periods=60000,tz='UTC')
    symbols=[f'A{i}' for i in range(20)]
    massive=pd.DataFrame(np.zeros((len(ix),len(symbols))),index=ix,columns=symbols)
    with pytest.raises(ValueError, match='source'):
        select_beta_ready_source_cohort([],massive,symbols,decision_asof=ix[0])


def test_input_unsupported_broker_privilege_never_gets_through_before_beta():
    _idx, neutral, raw = sample()
    for bad in (dict(raw[0],broker_execution_allowed=True),
                dict(raw[0],first_known_verified=True)):
        with pytest.raises(ValueError, match='unsupported'):
            selection(neutral,[bad]+raw[1:])


def test_beta_source_requires_same_universe_without_duplicate_assets():
    _idx, neutral, raw = sample()
    for assets in (['QQQ','SPY'], ['SPY'],['SPY','SPY'],['SPY',True]):
        with pytest.raises(ValueError, match='asset|source'):
            selection(neutral,raw,assets=assets)


def test_prebeta_event_families_must_not_be_silently_rewritten():
    _idx, neutral, raw = sample()
    early=dict(raw[0],event_type='shock',confidence=0.0)
    result=selection(neutral,[early]+raw[1:])
    assert result.pre_beta_excluded_events==2
    assert len(result.raw_events)==3
    assert raw[0]['confidence']==.7


def test_two_intraday_source_marks_do_not_masquerade_as_two_sessions():
    _idx, neutral, raw = sample()
    shifted = neutral.copy()
    old = shifted.index.to_list()
    old[1] = old[0] + pd.Timedelta(hours=3)
    shifted.index = pd.DatetimeIndex(old)
    with pytest.raises(ValueError, match='one EOD|source'):
        selection(shifted, raw)


def test_original_scorer_never_drops_midhistory_missing_beta_to_favor_good_events(monkeypatch):
    from reflexive.research.hidden import factors
    rng = np.random.default_rng(10)
    idx = pd.bdate_range('2024-01-02', periods=420, tz='UTC')
    source_returns = rng.normal(0, .01, (len(idx), 4))
    source_returns[[70, 85, 105, 160, 176, 200, 226, 251, 271, 288, 300, 316, 329], :] *= 12
    price = pd.DataFrame(100 * np.exp(np.cumsum(source_returns, axis=0)),
                         index=idx, columns=['SPY','QQQ','IWM','DIA'])
    original = factors.factor_neutral_returns
    def missing_later(*args, **kwargs):
        neutral = original(*args, **kwargs)
        neutral.loc[idx[159], 'SPY'] = np.nan  # after all-asset beta readiness
        return neutral
    monkeypatch.setattr(factors, 'factor_neutral_returns', missing_later)
    audit = []
    with pytest.raises(ValueError, match='typed event source unavailable; OOS cohort inconclusive') as err:
        walkforward.walk_forward_event_score(price, 'SPY', horizon=5, step=20,
            n_factors=2, min_events=2, z_thresh=3., min_assets=2,
            factor_basis='train_frozen', event_response_family='typed_car_h5', fold_audit=audit)
    assert 'noncontiguous' in str(err.value.__cause__)
    assert audit[-1]['status'] == 'typed_joint_source_inconclusive'
    assert audit[-1]['broker_execution_allowed'] is False


def test_typed_raw_price_baseline_start_must_be_observed_and_in_source_label_grid():
    from reflexive.research.hidden.joint_h5_eligibility import (
        select_joint_mature_car_and_raw_h5,
    )
    from reflexive.research.hidden.synthetic import synthetic_event
    from reflexive.research.hidden.typed_raw_h5_cohort import (
        build_typed_raw_h5_kde_cohort,
    )
    ix = pd.bdate_range('2026-01-02', periods=21, tz='UTC')
    price = pd.DataFrame({'SPY': np.linspace(100, 120, 21),
                          'QQQ': np.linspace(200, 230, 21)}, index=ix)
    neutral = pd.DataFrame({'SPY':np.linspace(-.02,.02,20),
                            'QQQ':np.linspace(.02,-.02,20)}, index=ix[1:])
    states = pd.DataFrame({'LF1':np.arange(20,dtype=float)}, index=ix[1:])
    raw = [{'date':ix[k], 'confidence':.7, 'source':'price_detector'}
           for k in (7,8,9)]
    decision = ix[18]
    joint = select_joint_mature_car_and_raw_h5(raw,neutral,states,price,
                 ['SPY','QQQ'],target='SPY',decision_asof=decision)
    syn = synthetic_event(states.loc[decision],joint.event_records,['SPY','QQQ'],
                 horizon='5d',response_family='typed_car_h5',
                 source_sessions=neutral.index[:18],decision_asof=decision)
    filtered = build_typed_raw_h5_kde_cohort(joint,syn,price,['SPY','QQQ'],'SPY',
                 decision_asof=decision,baseline_start_at=ix[6],
                 min_conditional=1,min_baseline=1)
    assert filtered.baseline_h5.index[0] == ix[6]
    assert filtered.conditional_h5_weights.index.equals(filtered.baseline_h5.index)
    assert (filtered.conditional_h5_weights.index >= ix[6]).all()
    for bad in (ix[6].tz_localize(None), ix[6] + pd.Timedelta(seconds=1), ix[-1]):
        with pytest.raises(ValueError, match='beta-ready'):
            build_typed_raw_h5_kde_cohort(joint,syn,price,['SPY','QQQ'],'SPY',
                decision_asof=decision,baseline_start_at=bad)
