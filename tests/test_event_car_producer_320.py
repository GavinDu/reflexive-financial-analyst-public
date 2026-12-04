"""#320 focused producer contract: typed H1/H5 CAR is opt-in research evidence."""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.events import EventRecord, make_events


def inputs():
    idx = pd.bdate_range('2026-01-05', periods=8, tz='UTC')
    neutral = pd.DataFrame({'SPY': [0.10, -0.10] + [0.0] * 6,
                            'QQQ': [0.02] * 8}, index=idx)
    factors = pd.DataFrame({'LF1': [0.03] * 8}, index=idx)
    raw = [{'date': idx[0], 'confidence': 0.7, 'event_type': 'price_shock'}]
    return neutral, factors, raw


def test_opt_in_additive_not_fake_compound_and_legacy_fail_closed():
    neutral, factors, raw = inputs()
    event, = make_events(raw, neutral, factors, attach_arithmetic_car=True)
    assert isinstance(event, EventRecord)
    assert event.event_car_family == 'rfa/event-response/arithmetic-residual-car/v1'
    assert event.typed_car_5d.abnormal_return_sum['SPY'] == pytest.approx(0)
    assert event.typed_car_5d.abnormal_return_sum['QQQ'] == pytest.approx(0.10)
    assert event.typed_car_5d.last_observed_session == neutral.index[4]
    assert event.typed_car_1d.abnormal_return_sum['SPY'] == pytest.approx(0.10)
    assert event.response_1d.isna().all() and event.response_5d.isna().all()
    assert not event.typed_car_5d.broker_execution_allowed
    assert not event.typed_car_5d.source_first_known_attested


def test_legacy_default_is_unchanged_for_existing_consumers():
    neutral, factors, raw = inputs()
    event, = make_events(raw, neutral, factors)
    assert event.typed_car_5d is None and event.typed_car_1d is None
    assert event.event_car_family is None
    assert event.response_5d['SPY'] == pytest.approx(-0.01)
    assert event.response_1d['SPY'] == pytest.approx(0.1)


def test_negative_residual_less_than_minus_one_kept_by_car_only():
    neutral, factors, raw = inputs()
    neutral.iloc[0, 0] = -1.15
    event, = make_events(raw, neutral, factors, attach_arithmetic_car=True)
    assert event.typed_car_5d.abnormal_return_sum['SPY'] == pytest.approx(-1.25)
    assert event.response_5d.isna().all()
    legacy, = make_events(raw, neutral, factors)
    assert np.isnan(legacy.response_5d['SPY'])


def test_immature_five_rows_unknown_but_one_day_mature():
    neutral, factors, raw = inputs()
    raw[0]['date'] = neutral.index[4]
    event, = make_events(raw, neutral, factors, attach_arithmetic_car=True)
    assert event.typed_car_5d.last_observed_session is None
    assert event.typed_car_5d.abnormal_return_sum.isna().all()
    assert event.typed_car_1d.last_observed_session == neutral.index[4]


def test_one_asset_missing_does_not_forge_unknown_car_zero():
    neutral, factors, raw = inputs()
    neutral.iloc[1, 0] = np.nan
    event, = make_events(raw, neutral, factors, attach_arithmetic_car=True)
    assert np.isnan(event.typed_car_5d.abnormal_return_sum['SPY'])
    assert event.typed_car_5d.abnormal_return_sum['QQQ'] == pytest.approx(.10)
    assert not event.typed_car_5d.mature_all_assets


def test_future_corrupt_text_does_not_change_past_typed_car():
    neutral, factors, raw = inputs()
    before, = make_events(raw, neutral, factors, attach_arithmetic_car=True)
    neutral['SPY'] = neutral['SPY'].astype(object)
    neutral.iloc[-1, 0] = 'future corrupt revision'
    after, = make_events(raw, neutral, factors, attach_arithmetic_car=True)
    pd.testing.assert_series_equal(before.typed_car_5d.abnormal_return_sum,
                                   after.typed_car_5d.abnormal_return_sum)


def test_mismatched_or_naive_source_clocks_fail_in_opt_in_mode():
    neutral, factors, raw = inputs()
    naive = neutral.copy()
    naive.index = naive.index.tz_localize(None)
    with pytest.raises(ValueError, match='aware'):
        make_events(raw, naive, factors, attach_arithmetic_car=True)
    factors = factors.iloc[1:]
    with pytest.raises(ValueError, match='aligned'):
        make_events(raw, neutral, factors, attach_arithmetic_car=True)


def test_unobserved_event_fails_closed_in_opt_in_mode():
    neutral, factors, raw = inputs()
    raw[0]['date'] = neutral.index[-1] + pd.Timedelta(days=8)
    with pytest.raises(ValueError, match='observed'):
        make_events(raw, neutral, factors, attach_arithmetic_car=True)
    assert make_events(raw, neutral, factors) == []


def test_bad_bool_or_text_opt_in_flags_refused():
    neutral, factors, raw = inputs()
    for wrong in (1, 'true', None, 0):
        with pytest.raises(ValueError, match='literal bool'):
            make_events(raw, neutral, factors, attach_arithmetic_car=wrong)


def test_mutating_event_car_only_field_invalidates_family_pair():
    neutral, factors, raw = inputs()
    event, = make_events(raw, neutral, factors, attach_arithmetic_car=True)
    event.typed_car_5d = None
    with pytest.raises(ValueError, match='mixed or incomplete'):
        _ = event.event_car_family


def test_untrusted_document_broker_field_cannot_create_authorization():
    neutral, factors, raw = inputs()
    raw[0]['broker_execution_allowed'] = True
    raw[0]['source_first_known_attested'] = True
    event, = make_events(raw, neutral, factors, attach_arithmetic_car=True)
    assert event.event_car_family is not None
    assert not event.typed_car_1d.broker_execution_allowed
    assert not event.typed_car_1d.source_first_known_attested


def test_typed_car_family_rejects_different_asset_order_or_subset():
    neutral, factors, raw = inputs()
    event, = make_events(raw, neutral, factors, attach_arithmetic_car=True)
    from reflexive.research.hidden.event_car import ArithmeticResidualCAR
    original = event.typed_car_5d
    event.typed_car_5d = ArithmeticResidualCAR(
        original.response_schema, original.event_session,
        original.last_observed_session, original.horizon_source_sessions,
        original.abnormal_return_sum.reindex(['QQQ', 'SPY']))
    with pytest.raises(ValueError, match='mixed or incomplete'):
        _ = event.event_car_family


def test_opt_in_car_never_becomes_legacy_complete_event_matrix():
    from reflexive.research.hidden.events import complete_response, build_event_matrix
    neutral, factors, raw = inputs()
    event, = make_events(raw, neutral, factors, attach_arithmetic_car=True)
    assert event.typed_car_5d.mature_all_assets
    assert not complete_response(event, ['SPY', 'QQQ'], horizon='5d')
    matrix = build_event_matrix([event], ['SPY', 'QQQ'], horizon='5d')
    assert matrix.isna().all().all()


def test_opt_in_never_invokes_incorrect_legacy_compound(monkeypatch):
    from reflexive.research.hidden import events as module
    neutral, factors, raw = inputs()

    def legacy_not_permitted(*args, **kwargs):
        raise AssertionError('typed path may not calculate legacy compound')

    monkeypatch.setattr(module, '_forward_response', legacy_not_permitted)
    event, = module.make_events(raw, neutral, factors, attach_arithmetic_car=True)
    assert event.typed_car_5d.mature_all_assets
