"""Regression: 24/7 crypto in the same panel as exchange-traded assets."""
import numpy as np
import pandas as pd

from data_loader.market import align_to_trading_calendar
from reflexive.core.factors import factor_volatility
from reflexive.core.state import build_state_from_frames, make_synthetic_bars


def _mixed_panel():
    d = make_synthetic_bars(tickers=["SPY", "TLT", "GLD", "UUP", "HYG",
                                     "BTC-USD"], years=3, seed=5)
    full = pd.date_range(d["close"].index[0], d["close"].index[-1], freq="D")
    c7 = d["close"].reindex(full)
    eq = [c for c in c7.columns if c != "BTC-USD"]
    c7.loc[c7.index.day_of_week >= 5, eq] = np.nan   # exchanges closed
    # 24/7 asset trades through the weekend
    c7["BTC-USD"] = c7["BTC-USD"].ffill()
    return d, c7


def test_mixed_panel_breaks_factors_without_alignment():
    """Documents the failure the helper prevents."""
    _, c7 = _mixed_panel()
    v = factor_volatility(c7)[("SPY", "vol_21d")].dropna()
    assert len(v) == 0   # 21-row windows never fill across weekend NaNs


def test_alignment_restores_monday_returns_and_vol():
    _d, c7 = _mixed_panel()
    a = align_to_trading_calendar(c7)
    assert a["SPY"].notna().all()
    assert a["SPY"].pct_change().dropna().shape[0] == len(a) - 1
    assert len(factor_volatility(a)[("SPY", "vol_21d")].dropna()) > 500


def test_alignment_is_noop_on_exchange_only_panel():
    d = make_synthetic_bars(years=1, seed=1)
    out = align_to_trading_calendar(d["close"])
    assert out.index.equals(d["close"].index)


def test_build_state_handles_mixed_panel():
    _d, c7 = _mixed_panel()
    st = build_state_from_frames(c7, None, None, None)
    vol = st.factors["volatility"]
    assert vol[("SPY", "vol_21d")].notna().sum() > 500
    assert ("BTC-USD", "vol_21d") in vol.columns
    assert st.close.index.day_of_week.max() <= 4
