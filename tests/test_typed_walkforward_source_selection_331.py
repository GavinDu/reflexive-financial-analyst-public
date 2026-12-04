"""Exact observed residual-source sessions, not price sessions or calendar days."""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.synthetic import TypedSyntheticCAR, synthetic_event
from reflexive.research.hidden.typed_car_matrix import build_source_mature_car_h5
from reflexive.research.hidden.typed_walkforward_events import (
    select_asof_typed_car_events,
)


def inputs(n=12):
    price_idx = pd.bdate_range('2026-01-02', periods=n + 1, tz='UTC')
    residual_idx = price_idx[1:]
    neutral = pd.DataFrame({'SPY': [0.1,-0.1] + [0.] * (n-2),
                            'QQQ': [0.02] * n}, index=residual_idx)
    states = pd.DataFrame({'LF1': np.arange(n, dtype=float)}, index=residual_idx)
    raw = [{'date':residual_idx[k], 'confidence':.7-.1*k, 'source':'price_detector'}
           for k in (0,1,2)]
    return price_idx, neutral, states, raw


def select(raw=None, neutral=None, states=None, *, cutoff=None):
    _, default_neutral, default_states, default_raw = inputs()
    neutral = default_neutral if neutral is None else neutral
    states = default_states if states is None else states
    raw = default_raw if raw is None else raw
    cutoff = neutral.index[5] if cutoff is None else cutoff
    return select_asof_typed_car_events(raw, neutral, states, ['SPY','QQQ'], decision_asof=cutoff)


def test_red_green_typed_selection_exact_residual_source_maturity():
    px, neutral, states, raw = inputs()
    ev = select(raw,neutral,states,cutoff=neutral.index[4])
    assert [e.date for e in ev] == [neutral.index[0]]
    mature = build_source_mature_car_h5(ev, ['SPY','QQQ'], neutral.index[:5], decision_asof=neutral.index[4])
    assert mature.last_response_sessions == (neutral.index[4],)
    assert px[0] not in mature.event_sessions


def test_mature_source_end_does_not_mistake_price_index_for_return_index():
    price, neutral, states, raw=inputs()
    # Price row 0 has no one-step residual, row 1 is its first observed return.
    # With six price rows only five residual rows exist: exactly one H5 event.
    ev = select(raw,neutral,states,cutoff=price[5])
    assert len(ev) == 1
    assert ev[0].typed_car_5d.last_observed_session == price[5]


def test_additive_car_not_residual_compounding_and_bad_price_return_valid():
    _px, neutral, states, raw=inputs()
    neutral.loc[neutral.index[0],'SPY'] = -1.15
    ev=select(raw,neutral,states)
    assert ev[0].typed_car_5d.abnormal_return_sum['SPY'] == pytest.approx(-1.25)
    assert ev[1].typed_car_5d.abnormal_return_sum['SPY'] == pytest.approx(-.1)
    assert ev[0].response_5d.isna().all()


def test_historical_future_rows_do_not_affect_existing_asof_results():
    _px, neutral, states, raw=inputs()
    before=select(raw,neutral,states)
    n=neutral.copy()
    n.iloc[6:,:] = 999999.0
    st=states.copy()
    st.iloc[6:,:] = -999999.0
    after=select(raw,n,st)
    assert [e.event_id for e in before] == [e.event_id for e in after]
    for left,right in zip(before,after):
        pd.testing.assert_series_equal(left.typed_car_5d.abnormal_return_sum,
                                       right.typed_car_5d.abnormal_return_sum)
        pd.testing.assert_series_equal(left.factor_state,right.factor_state)


def test_immature_event_not_in_candidate_cohort():
    _px, neutral, states, raw=inputs()
    ev=select(raw,neutral,states,cutoff=neutral.index[4])
    assert len(ev)==1
    assert [e.date for e in ev] == [neutral.index[0]]


def test_full_mature_cohort_consumable_by_existing_typed_synthetic():
    _px, neutral, states, raw=inputs()
    ev=select(raw,neutral,states)
    state=states.loc[neutral.index[5]].copy()
    result=synthetic_event(state,ev,['SPY','QQQ'],horizon='5d',
                           response_family='typed_car_h5',
                           source_sessions=neutral.index[:6],decision_asof=neutral.index[5])
    assert isinstance(result,TypedSyntheticCAR)
    assert result.arithmetic_event_car['SPY'] <= 0.1
    assert result.broker_execution_allowed is False


def test_missing_mature_one_asset_is_not_dropped_or_zero_filled():
    _px, neutral, states, raw=inputs()
    neutral.iloc[1,1]=np.nan
    with pytest.raises(ValueError,match='incomplete|finite'):
        select(raw,neutral,states)


def test_naive_decision_not_made_up_as_utc_midnight():
    _px, neutral, states, raw=inputs()
    with pytest.raises(ValueError,match='aware|source|clock'):
        select(raw,neutral,states,cutoff=neutral.index[5].tz_localize(None))


def test_decision_not_an_exact_observed_source_row_fails():
    _px, neutral, states, raw=inputs()
    with pytest.raises(ValueError,match='observed|source'):
        select(raw,neutral,states,cutoff=neutral.index[5]+pd.Timedelta(hours=1))


def test_future_raw_event_is_error_instead_of_filtered_and_hidden():
    _px, neutral, states, raw=inputs()
    raw.append({'date':neutral.index[7],'confidence':.9})
    with pytest.raises(ValueError,match='future|after|decision'):
        select(raw,neutral,states)


def test_raw_event_date_not_on_residual_index_denied():
    px, neutral, states, raw=inputs()
    raw[0]['date']=px[0]
    with pytest.raises(ValueError,match='observed|residual|source'):
        select(raw,neutral,states)


def test_reordered_and_repeated_source_rows_fail():
    _px, neutral, states, raw=inputs()
    for modified in (neutral.iloc[::-1],pd.concat([neutral.iloc[[0]],neutral])):
        with pytest.raises(ValueError,match='source|ordered|index'):
            select(raw,modified,states)


def test_reindexed_factor_state_not_accepted():
    _px, neutral, states, raw=inputs()
    with pytest.raises(ValueError,match='aligned|source'):
        select(raw,neutral,states.iloc[::-1])


def test_duplicate_identity_and_coercive_asset_universe_rejected():
    _px, neutral, states, raw=inputs()
    for a in (['SPY','SPY'],['SPY'],['SPY',True]):
        with pytest.raises(ValueError,match='asset'):
            select_asof_typed_car_events(raw,neutral,states,a,decision_asof=neutral.index[5])


def test_immutable_raw_source_inputs_not_modified():
    _px, neutral, states, raw=inputs()
    original_neutral=neutral.copy(deep=True); original_states=states.copy(deep=True)
    original_raw=[dict(x) for x in raw]
    select(raw,neutral,states)
    pd.testing.assert_frame_equal(neutral,original_neutral)
    pd.testing.assert_frame_equal(states,original_states)
    assert raw==original_raw


def test_empty_event_history_returns_empty_without_invented_matrix():
    _px,neutral,states,_raw=inputs()
    assert select([],neutral,states) == []


def test_neutral_source_after_decision_not_even_read_for_immature_events():
    _px,neutral,states,raw=inputs()
    # Bad observations after decision should not invalidate an otherwise
    # valid *as-of* event/neutral panel.
    neutral.iloc[-1,0]=np.inf
    actual=select(raw,neutral,states)
    assert len(actual)==2
