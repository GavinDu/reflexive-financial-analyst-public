"""Price-only mode (no FRED) must not crash any strategy (README promises it)."""
import pandas as pd
from reflexive.core.state import make_synthetic_bars, build_state_from_frames
from reflexive.core import strategies as S


def test_all_strategies_run_price_only():
    d = make_synthetic_bars(years=3, seed=4)
    st = build_state_from_frames(d["close"], d["volume"], d["ohlc"], None)
    for fn in (S.strategy_short_term_shock, S.strategy_weekly_trend,
               S.strategy_monthly_macro_regime,
               S.strategy_quarterly_accelerator,
               S.strategy_yearly_risk_budget):
        w = fn(st)
        assert isinstance(w, pd.DataFrame) and len(w) == len(d["close"])


def test_short_term_shock_has_no_constant_short_bias():
    """Regression (2026-10-23): vol_shock was read from factors["flow"],
    where it never exists, so the term collapsed to a constant -0.20 and
    the strategy could never go long (0.0% long / 6.2% short on 10y
    symmetric synthetic data). With vol_shock wired from the liquidity
    factor, longs must occur."""
    d = make_synthetic_bars(years=10, seed=3)
    st = build_state_from_frames(d["close"], d["volume"], d["ohlc"],
                                 d["macro"])
    w = S.strategy_short_term_shock(st)["SPY"]
    assert (w > 0).mean() > 0.0, "strategy never goes long: short bias"
    assert (w < 0).mean() < 0.5, "strategy is short most of the time"


def test_accelerator_all_labels_reachable_with_macro():
    """Regression (2026-10-23, review N2): the d_FC thresholds were in
    absolute units (0.3/-0.2) while d_FC's own scale is ~0.05, so
    `recovery` never fired in 10y of synthetic data. In trailing-z units
    every label must be reachable."""
    d = make_synthetic_bars(years=10, seed=3)
    st = build_state_from_frames(d["close"], d["volume"], d["ohlc"],
                                 d["macro"])
    labels = set(S.strategy_quarterly_accelerator(st)["_state"].unique())
    assert {"expansion", "late_expansion", "inversion", "recovery",
            "neutral"} <= labels


def test_quarterly_accelerator_respects_unlevered_gross_exposure():
    """Every state must remain within the backtest's funded gross budget."""
    d = make_synthetic_bars(years=10, seed=20261206, asof="2026-12-04")
    st = build_state_from_frames(d["close"], d["volume"], d["ohlc"], d["macro"])
    weights = S.strategy_quarterly_accelerator(st).drop(columns=["_state"])
    assert (weights.abs().sum(axis=1) <= 1.0 + 1e-12).all()
    assert (weights.sum(axis=1) <= 1.0 + 1e-12).all()
    inversion = weights.loc[S.strategy_quarterly_accelerator(st)["_state"] == "inversion"]
    if not inversion.empty:
        assert (inversion["SPY"] == -0.25).all()
        assert (inversion["TLT"] == 0.375).all()
        assert (inversion["GLD"] == 0.375).all()
