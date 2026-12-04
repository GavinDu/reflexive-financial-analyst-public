"""Unmocked original price shock detector must emit literal typed confidence."""

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden import events, walkforward


def sample_prices(n_assets=4, seed=10):
    rng = np.random.default_rng(seed)
    ix = pd.bdate_range('2024-01-02', periods=420, tz='UTC')
    returns = rng.normal(0, 0.01, (len(ix), n_assets))
    returns[[70, 85, 105, 160, 176, 200, 226, 251, 271, 288, 300, 316, 329], :] *= 12
    price = 100 * np.exp(np.cumsum(returns, axis=0))
    symbols = ['SPY', 'QQQ', 'IWM', 'DIA', 'XLF', 'TLT'][:n_assets]
    return pd.DataFrame(price, index=ix, columns=symbols)


@pytest.mark.parametrize('seed', [10, 23, 61, 1047])
def test_real_detector_confidence_is_literal_python_float(seed):
    price = sample_prices(seed=seed)
    found = events.detect_price_shocks(price, z_thresh=3.0, min_assets=2)
    assert len(found) >= 6
    for item in found:
        assert type(item['confidence']) is float, (item['date'], type(item['confidence']))
        assert type(item['n_assets']) is int
        assert item['confidence'] == min(0.9, 0.4 + 0.1 * item['n_assets'])
        assert 0.0 <= item['confidence'] <= 0.9
        assert item['date'] in price.index
        assert item['source'] == 'price_detector'


def test_untrusted_numeric_numpy_confidence_remains_rejected_in_both_response_families():
    price = sample_prices()
    residuals = price.pct_change(fill_method=None).dropna(how='all')
    factor = pd.DataFrame({'LF1': np.arange(len(residuals), dtype=float)}, index=residuals.index)
    src = events.detect_price_shocks(price, z_thresh=3.0, min_assets=2)[:1]
    forged = [dict(src[0], confidence=np.float64(src[0]['confidence']))]
    assert type(forged[0]['confidence']) is np.float64
    for family in (True, False):
        with pytest.raises(ValueError, match='invalid raw event confidence'):
            events.make_events(forged, residuals, factor, attach_arithmetic_car=family)


@pytest.mark.parametrize('bad', [True, '0.8', np.float64('0.8'), np.nan, np.inf, -0.1, 1.1])
def test_raw_detector_confidence_ingress_refuses_untrusted_coercion(bad):
    price = sample_prices()
    residuals = price.pct_change(fill_method=None).dropna(how='all')
    factor = pd.DataFrame({'LF1': np.arange(len(residuals), dtype=float)}, index=residuals.index)
    base = events.detect_price_shocks(price, z_thresh=3., min_assets=2)[0]
    with pytest.raises(ValueError, match='invalid raw event confidence'):
        events.make_events([dict(base, confidence=bad)], residuals, factor,
                           attach_arithmetic_car=True)


def test_original_detected_shocks_now_enter_typed_event_producer_without_numeric_coercion():
    price = sample_prices()
    residuals = price.pct_change(fill_method=None).dropna(how='all')
    factor = pd.DataFrame({'LF1': np.arange(len(residuals), dtype=float)}, index=residuals.index)
    found = events.detect_price_shocks(price, z_thresh=3., min_assets=2)
    records = events.make_events(found[:4], residuals, factor, attach_arithmetic_car=True)
    assert len(records) == 4
    assert all(r.event_car_family == 'rfa/event-response/arithmetic-residual-car/v1'
               for r in records)
    assert all(type(r.confidence) is float for r in records)
    assert all(r.typed_car_5d.mature_all_assets for r in records)
    assert all(r.response_5d.isna().all() for r in records)


def test_confidence_values_and_event_dates_unchanged_from_breadth_heuristic():
    px = sample_prices(5)
    detected = events.detect_price_shocks(px, z_thresh=3, min_assets=2)
    assert detected
    for entry in detected:
        idx = entry['date']
        assert entry['label'] == f'price shock {idx.date()}'
        assert entry['event_type'] == 'price_shock'
        assert entry['confidence'] == min(0.9, 0.4 + 0.1 * entry['n_assets'])


def test_full_unmocked_frozen_walkforward_progresses_beyond_detector_typing_and_fails_closed_on_beta_warmup():
    px = sample_prices(seed=10)
    audit = []
    with pytest.raises(ValueError, match='typed event source unavailable; OOS cohort inconclusive') as exc:
        walkforward.walk_forward_event_score(
            px, 'SPY', horizon=5, step=20, n_factors=2, min_events=2,
            z_thresh=3., min_assets=2, factor_basis='train_frozen',
            event_response_family='typed_car_h5', fold_audit=audit)
    # THIS is the next distinct unmodeled source-availability blocker:
    # a shock from before a fitted trailing beta can have no valid CAR H1.
    # No residuals/alpha may be invented by converting unknown to zero.
    assert 'typed CAR H1 source response is incomplete' in str(exc.value.__cause__)
    assert 'confidence' not in str(exc.value.__cause__)
    assert audit[-1]['status'] == 'typed_joint_source_inconclusive'
    assert audit[-1]['broker_execution_allowed'] is False
    assert audit[-1]['original_source_first_known_attested'] is False
