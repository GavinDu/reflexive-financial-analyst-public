"""#271: finite observed raw marks must not yield infinite modeled returns."""

import numpy as np
import pandas as pd
import pytest

from test_hidden_mvp_positive_kernel_atomic_263 import record, run


def panel():
    index = pd.bdate_range('2026-02-02', periods=15)
    return pd.DataFrame({'GLD': np.linspace(101., 115., 15),
                         'VOO': np.linspace(200., 214., 15)}, index=index)


def positive_analogs():
    return [record(0, 0., .8), record(1, 2., .9)]


def test_extreme_but_valid_raw_mark_cannot_overflow_one_day_pca(monkeypatch):
    prices = panel()
    prices.loc[prices.index[4], 'GLD'] = 1e-320
    original = prices.copy(deep=True)
    tap = []
    with pytest.raises(ValueError, match='nonfinite derived one-session returns'):
        run(monkeypatch, positive_analogs(), prices_override=prices, returns_tap=tap)
    assert tap == []
    pd.testing.assert_frame_equal(prices, original)


def test_finite_daily_returns_can_overflow_five_session_forward_target(monkeypatch):
    prices = panel()
    prices['GLD'] = np.array([1e-300, 1e-220, 1e-140, 1e-60, 1e20, 1e100]
                              + [1e100] * 9)
    tap = []
    with pytest.raises(ValueError, match='nonfinite derived forward returns'):
        run(monkeypatch, positive_analogs(), prices_override=prices,
            returns_tap=tap, horizon=5)
    assert len(tap) == 1
    assert np.isfinite(tap[0].to_numpy()).all()


def test_one_session_forward_without_overflow_passes(monkeypatch):
    result = run(monkeypatch, positive_analogs(), prices_override=panel(), horizon=1)
    assert result['synthetic'] is not None
    assert result['synthetic']['horizon'] == '1d'


def test_missing_original_price_still_fails_at_preflight(monkeypatch):
    prices = panel()
    prices.iloc[3, 0] = np.nan
    with pytest.raises(ValueError, match='finite positive and complete'):
        run(monkeypatch, positive_analogs(), prices_override=prices)


def test_no_events_does_not_skip_overflow_guard(monkeypatch):
    prices = panel()
    prices.iloc[8, 0] = 1e-320
    with pytest.raises(ValueError, match='nonfinite derived one-session returns'):
        run(monkeypatch, [], prices_override=prices)
