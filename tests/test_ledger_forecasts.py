"""Ledger portfolio forecasts: record -> mature -> score round trip,
plus the non-overlap discipline in calibration reports."""
import numpy as np
import pandas as pd
import pytest

from reflexive.bayes.ledger import (PredictionLedger, _non_overlapping,
                                    portfolio_calibration,
                                    score_portfolio_forecasts)


def _close(n=120, seed=5):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2026-01-01", periods=n)
    return pd.DataFrame({
        "IAU": 60 * np.exp(np.cumsum(rng.normal(0, 0.008, n))),
        "BTC-USD": 100 * np.exp(np.cumsum(rng.normal(0, 0.03, n))),
    }, index=idx)


def test_portfolio_forecast_round_trip(tmp_path):
    with PredictionLedger(tmp_path / "led.sqlite3") as led:
        close = _close()
        rng = np.random.default_rng(0)
        led.record_portfolio_forecast(
            str(close.index[10].date()), {"IAU": 0.4, "CASH": 0.6},
            rng.normal(0.005, 0.02, 4000), regime="neutral", horizon=21)
        led.record_portfolio_forecast(  # duplicate day: idempotent
            str(close.index[10].date()), {"IAU": 0.4, "CASH": 0.6},
            rng.normal(0.005, 0.02, 4000), regime="neutral", horizon=21)
        assert len(led.portfolio_forecasts()) == 1
        sc = score_portfolio_forecasts(led, close)
        assert len(sc) == 1
        r = sc.iloc[0]
        assert 0.0 <= r["pit"] <= 1.0
        assert r["crps_approx"] > 0
        cal = portfolio_calibration(led, close)
        assert cal["n"] == 1 and "var_breach_rate" in cal


def test_non_overlapping_subset():
    idx = pd.bdate_range("2026-01-01", periods=40)
    g = pd.DataFrame({
        "pred_date": [str(d.date()) for d in idx[:10]],
        "target_date": [str(d.date()) for d in idx[21:31]],
    })
    kept = _non_overlapping(g)
    # first kept (target idx[21]); next must start >= idx[21] -> none of
    # the remaining (all start before idx[21]) survive
    assert len(kept) == 1
