"""#325: source-observed decision-exclusive raw H5 is not event-inclusive CAR."""
from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.event_car import cumulative_arithmetic_event_residual
from reflexive.research.hidden.raw_price_h5 import (
    RawPriceGeometricH5,
)
from reflexive.research.hidden.raw_price_h5 import (
    geometric_raw_price_h5 as h5,
)


def marks(n=9):
    idx = pd.bdate_range('2026-01-05', periods=n, tz='UTC')
    return pd.DataFrame({'SPY': [100.] * n, 'QQQ': [200.] * n}, index=idx)


def test_exact_six_marks_yield_five_exclusive_source_session_outcome():
    close = marks()
    close.iloc[5, 0] = 110.
    result = h5(close, close.index[0])
    assert result.response_schema == 'rfa/event-response/raw-price-geometric-h5-decision-exclusive/v1'
    assert result.horizon_source_sessions == 5
    assert result.decision_session == close.index[0]
    assert result.last_observed_session == close.index[5]
    assert result.raw_price_return['SPY'] == pytest.approx(.10)
    assert result.raw_price_return['QQQ'] == pytest.approx(0)
    assert result.mature_all_assets
    assert result.broker_execution_allowed is False
    assert result.source_first_known_attested is False


def test_exact_six_mark_boundary_vs_only_five_mark_unknown():
    close = marks(6)
    assert h5(close, close.index[0]).last_observed_session == close.index[5]
    short = close.iloc[:5]
    result = h5(short, short.index[0])
    assert result.last_observed_session is None
    assert result.raw_price_return.isna().all()
    assert not result.mature_all_assets


def test_no_synthetic_calendar_days_added():
    close = marks()
    close.iloc[5, 0] = 101.
    result = h5(close, close.index[0])
    assert (result.last_observed_session - close.index[0]).days == 7
    assert result.raw_price_return['SPY'] == pytest.approx(.01)


def test_raw_geometric_minus_one_percent_differs_from_zero_additive_car():
    close = marks()
    close.iloc[1, 0] = 110.
    close.iloc[2:, 0] = 99.
    result = h5(close, close.index[0])
    assert result.raw_price_return['SPY'] == pytest.approx(-.01)
    residuals = pd.DataFrame({'SPY': [0.10, -0.10] + [0.] * 7},
                             index=close.index)
    car = cumulative_arithmetic_event_residual(residuals, close.index[0])
    assert car.abnormal_return_sum['SPY'] == pytest.approx(0.)
    assert car.response_schema != result.response_schema


def test_future_malformed_revision_cannot_rewrite_mature_h5():
    close = marks()
    close.iloc[5, 0] = 110.
    expected = h5(close, close.index[0])
    close['SPY'] = close['SPY'].astype(object)
    close.iloc[-1, 0] = 'post-horizon falsification'
    actual = h5(close, close.index[0])
    pd.testing.assert_series_equal(actual.raw_price_return,
                                   expected.raw_price_return)
    assert actual.last_observed_session == expected.last_observed_session


def test_in_window_numeric_coercion_and_boolean_are_forbidden():
    for bad in (True, '101.0', complex(100., 0.), {'close': 101.}):
        close = marks()
        close['SPY'] = close['SPY'].astype(object)
        close.iat[3, 0] = bad
        with pytest.raises(ValueError, match='measured numeric'):
            h5(close, close.index[0])


def test_source_zero_negative_and_infinity_are_refused():
    for bad in (0., -1.15, float('inf'), -float('inf')):
        close = marks()
        close.iloc[2, 0] = bad
        with pytest.raises(ValueError, match='strictly positive'):
            h5(close, close.index[0])


def test_nan_price_unknown_for_only_affected_asset():
    close = marks()
    close.iloc[1, 0] = np.nan
    close.iloc[5, 1] = 210.
    result = h5(close, close.index[0])
    assert np.isnan(result.raw_price_return['SPY'])
    assert result.raw_price_return['QQQ'] == pytest.approx(.05)
    assert not result.mature_all_assets


def test_overflowing_finite_marks_raise_not_give_infinite_label():
    close = marks()
    close.iloc[0, 0] = 1e-308
    close.iloc[5, 0] = 1e308
    with pytest.raises(ValueError, match='overflowed'):
        h5(close, close.index[0])


def test_public_series_and_index_mutations_do_not_change_snapshot():
    close = marks()
    result = h5(close, close.index[0])
    returned = result.raw_price_return
    returned.loc['SPY'] = -9999
    returned.index = ['FAKE', 'QQQ']
    assert result.raw_price_return['SPY'] == pytest.approx(0)
    assert list(result.raw_price_return.index) == ['SPY', 'QQQ']
    assert result.mature_all_assets
    with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
        result.broker_execution_allowed = True


def test_direct_constructor_series_mutation_cannot_change_result():
    close = marks()
    baseline = h5(close, close.index[0])
    supplied = baseline.raw_price_return
    result = RawPriceGeometricH5(baseline.response_schema, baseline.decision_session,
                                 baseline.last_observed_session, supplied)
    supplied.loc['SPY'] = 12.
    assert result.raw_price_return['SPY'] == pytest.approx(0)


@pytest.mark.parametrize('bad', ['Naive', 'duplicate', 'reverse', 'absent', 'bad_col'])
def test_invalid_source_clocks_or_assets_fail_closed(bad):
    close = marks()
    decision = close.index[0]
    if bad == 'Naive':
        close.index = close.index.tz_localize(None)
    elif bad == 'duplicate':
        ii = close.index.to_list()
        ii[1] = ii[0]
        close.index = pd.DatetimeIndex(ii)
    elif bad == 'reverse':
        close = close.iloc[::-1]
    elif bad == 'absent':
        decision = decision + pd.Timedelta(hours=1)
    elif bad == 'bad_col':
        close.columns = ['SPY', 'SPY']
    with pytest.raises(ValueError):
        h5(close, decision)


def test_direct_constructor_refuses_wrong_schema_horizon_or_forged_immature():
    close = marks()
    baseline = h5(close, close.index[0])
    args = (baseline.response_schema, baseline.decision_session,
            baseline.last_observed_session, baseline.raw_price_return)
    with pytest.raises(ValueError, match='exactly 5'):
        RawPriceGeometricH5(*args, horizon_source_sessions=True)
    with pytest.raises(ValueError, match='schema'):
        RawPriceGeometricH5('rfa/event-response/arithmetic-residual-car/v1',
                            *args[1:])
    with pytest.raises(ValueError, match='immature'):
        RawPriceGeometricH5(args[0], args[1], None, args[3])
    with pytest.raises(TypeError):
        RawPriceGeometricH5(*args, broker_execution_allowed=True)


def test_source_edit_inside_window_updates_only_relevant_label():
    close = marks()
    old = h5(close, close.index[0])
    close.iloc[5, 0] = 140
    new = h5(close, close.index[0])
    assert old.raw_price_return['SPY'] == pytest.approx(0)
    assert new.raw_price_return['SPY'] == pytest.approx(.4)
    assert old.raw_price_return['QQQ'] == new.raw_price_return['QQQ']


def test_raw_price_family_denies_minus_115_percent_regression_residual():
    close = marks()
    base = h5(close, close.index[0])
    fake = base.raw_price_return
    fake.loc['SPY'] = -1.15
    with pytest.raises(ValueError, match='100%'):
        RawPriceGeometricH5(base.response_schema, base.decision_session,
                            base.last_observed_session, fake)


def test_tiny_gross_ratio_underflow_cannot_fabricate_exact_100_percent_loss():
    close = marks()
    close.iloc[0, 0] = 1e308
    close.iloc[5, 0] = 1e-308
    with pytest.raises(ValueError, match='underflowed'):
        h5(close, close.index[0])
