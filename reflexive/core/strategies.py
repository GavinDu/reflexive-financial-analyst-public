"""The five horizon strategies."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..utils import _tcol, zscore


def _fragility_scalar(state, ticker="SPY"):
    """Scale down size when fragility is extreme (don't add into the storm)."""
    frag = state.factors["fragility"]
    if frag.empty or (ticker, "fragility_dd") not in frag.columns:
        return pd.Series(1.0, index=state.close.index)
    fz = zscore(frag[(ticker, "fragility_dd")], 252).clip(0, 3)
    return (1 - 0.25 * fz).clip(0.25, 1.0)  # cut up to 75% when fragile


def strategy_short_term_shock(
    state,
    ticker="SPY",
    thresh=2.0,
    hold_days=3,
    w_shock=0.30,
    w_flow=0.20,
    w_trend=0.25,
    w_fc=0.15,
    w_xa=0.10,
):
    """Strategy 1 — 1-5 day reflexive shock continuation.

    Long/short in the direction of a confirmed shock; size scaled by fragility.
    Rebalanced daily; positions held ~hold_days via signal smoothing.
    """
    close = state.close
    ret = close[ticker].pct_change()
    vol = ret.rolling(63).std()
    shock = ret / vol.replace(0, np.nan)

    # vol_shock is built by factor_liquidity, NOT factor_positioning_flow;
    # reading it from "flow" silently fell back to 0.0 and injected a
    # constant w_flow*(0-1) short bias into every bar (found 2026-10-23)
    liq = state.factors["liquidity"]
    vol_shock = (
        liq[(ticker, "vol_shock")]
        if (ticker, "vol_shock") in liq.columns
        else pd.Series(0.0, index=close.index)
    )
    trend5 = _tcol(state.factors["trend"], ticker, "trend_5d", close.index)

    fc = state.factors["fincond"]
    fc_confirm = (
        -fc["d_FC"] if "d_FC" in fc else pd.Series(0.0, index=close.index)
    )  # loosening confirms risk shock

    # cross-asset confirmation: breadth of universe moving with the shock
    breadth = np.sign(close.pct_change()).mean(axis=1)

    sig = (
        w_shock * shock.clip(-4, 4)
        + w_flow * (vol_shock - 1).clip(-2, 2)
        + w_trend * np.sign(trend5).fillna(0)
        + w_fc * np.sign(fc_confirm).fillna(0) * 0.5
        + w_xa * breadth * 2
    ).fillna(0)

    sig = sig.rolling(hold_days).mean()  # smooth -> ~hold_days holding
    pos = np.sign(sig) * (abs(sig) > thresh * 0.35)
    pos = pos * _fragility_scalar(state, ticker)  # don't chase into fragility
    return pos.rename("w").to_frame(ticker) * 1.0


def strategy_weekly_trend(
    state, ticker="SPY", w_t21=0.35, w_t63=0.35, w_fc=0.20, w_vol=-0.10
):
    """Strategy 2 — 1-4 week multi-speed reflexive trend (the cleanest first test).

    S = 0.35*T21 + 0.35*T63 + 0.20*FC - 0.10*Vol, vol-scaled momentum z-scores.
    Mirrors AQR-style time-series momentum, gated by financial conditions.
    """
    tr = state.factors["trend"]
    t21 = _tcol(tr, ticker, "trend_21d", state.close.index)
    t63 = _tcol(tr, ticker, "trend_63d", state.close.index)

    fc = state.factors["fincond"]
    fc_z = (-fc["FC_tight_z"]) if "FC_tight_z" in fc else 0.0  # loose = +
    vol = state.factors["volatility"]
    vol_z = vol[(ticker, "vol_z")] if (ticker, "vol_z") in vol.columns else 0.0

    sig = (
        w_t21 * t21.fillna(0)
        + w_t63 * t63.fillna(0)
        + w_fc * pd.Series(fc_z, index=state.close.index).fillna(0)
        + w_vol * pd.Series(vol_z, index=state.close.index).fillna(0)
    )
    pos = np.sign(sig) * (abs(sig) > 0.25)
    pos = pos * _fragility_scalar(state, ticker)
    return pos.rename("w").to_frame(ticker) * 1.0


def strategy_monthly_macro_regime(
    state, risk_assets=("SPY",), safe_assets=("TLT", "GLD", "UUP")
):
    """Strategy 3 — 1-3 month macro regime rotation.

    RiskScore from equity trend + credit trend + financial conditions ->
    continuous weights across risk/safe assets (no hard binary switch).
    """
    close = state.close
    cols = [c for c in list(risk_assets) + list(safe_assets) if c in close.columns]
    tr = state.factors["trend"]
    fc = state.factors["fincond"]

    eq_tr = _tcol(tr, "SPY", "trend_63d", close.index)
    credit_tr = -fc["d_hy"] if "d_hy" in fc else 0.0  # spread tightening = +
    fc_level = -fc["FC_tight_z"] if "FC_tight_z" in fc else 0.0

    risk_score = (
        0.45 * pd.Series(eq_tr, index=close.index).fillna(0)
        + 0.30 * pd.Series(credit_tr, index=close.index).fillna(0)
        + 0.25 * pd.Series(fc_level, index=close.index).fillna(0)
    )
    # smooth to monthly cadence
    risk_score = risk_score.rolling(21).mean()
    w_risk = (risk_score.clip(-2, 2) / 4 + 0.5).clip(0, 1)  # 0..1 risk-on weight

    w = pd.DataFrame(0.0, index=close.index, columns=cols)
    for c in risk_assets:
        if c in w:
            w[c] = w_risk / max(len(risk_assets), 1)
    for c in safe_assets:
        if c in w:
            w[c] = (1 - w_risk) / max(len(safe_assets), 1)
    # long-only, monthly rebalance cadence
    w = w.resample("ME").last().reindex(close.index, method="ffill").fillna(0)
    return w


def strategy_quarterly_accelerator(state):
    """Strategy 4 — quarterly financial-accelerator state machine.

    States from credit x asset-price x liquidity x leverage proxies:
      expansion / late_expansion / inversion / recovery
    Inversion (high leverage + falling prices + tightening) is the key state:
    it matters more than any single variable.
    """
    close, fc = state.close, state.factors["fincond"]
    tr = state.factors["trend"]
    eq = _tcol(tr, "SPY", "trend_126d", close.index).fillna(0)
    hy_z = (
        fc["hy_spread_z"] if "hy_spread_z" in fc else pd.Series(0.0, index=close.index)
    )
    d_fc = fc["d_FC"] if "d_FC" in fc else pd.Series(0.0, index=close.index)
    # d_FC is a 21d velocity of a z-score: its own scale is ~0.05, so the
    # old absolute thresholds (0.3 / -0.2) sat at +6.7 sigma / -4.4 sigma
    # and recovery NEVER fired (unit mismatch, review N2). Express the
    # FC-velocity conditions in d_FC's own trailing z units instead --
    # scale-free and self-calibrating.
    mu = d_fc.rolling(252, min_periods=63).mean()
    sd = d_fc.rolling(252, min_periods=63).std()
    d_fc_z = ((d_fc - mu) / sd.replace(0, np.nan)).fillna(0.0)
    val = state.factors["valuation"]
    val_p = val.get("valuation_pressure", 0.0)

    cond = pd.DataFrame(
        {
            "eq": eq,
            "hy_z": hy_z,
            "d_fc": d_fc_z,
            "val": pd.Series(val_p, index=close.index).fillna(0),
        }
    )
    state_lbl = pd.Series("neutral", index=close.index)
    state_lbl[(cond["eq"] > 0.5) & (cond["hy_z"] < 0.5) & (cond["d_fc"] < 1.0)] = (
        "expansion"
    )
    state_lbl[(cond["eq"] > 1.0) & (cond["val"] > 1.0) & (cond["hy_z"] > 0.5)] = (
        "late_expansion"
    )
    state_lbl[(cond["eq"] < -0.5) & ((cond["hy_z"] > 1.0) | (cond["d_fc"] > 1.5))] = (
        "inversion"
    )
    state_lbl[(cond["eq"] < 0) & (cond["d_fc"] < -1.0) & (cond["hy_z"] < 1.0)] = (
        "recovery"
    )

    w = pd.DataFrame(
        0.0,
        index=close.index,
        columns=[c for c in ("SPY", "TLT", "GLD") if c in close.columns],
    )
    if "SPY" in w:
        w["SPY"] = state_lbl.map(
            {
                "expansion": 1.0,
                "late_expansion": 0.5,
                "neutral": 0.25,
                "recovery": 0.5,
                "inversion": -0.5,
            }
        ).astype(float)
    if "TLT" in w:
        w["TLT"] = state_lbl.map(
            {
                "expansion": 0.0,
                "late_expansion": 0.25,
                "neutral": 0.375,
                "recovery": 0.25,
                "inversion": 0.75,
            }
        ).astype(float)
    if "GLD" in w:
        w["GLD"] = state_lbl.map(
            {
                "expansion": 0.0,
                "late_expansion": 0.25,
                "neutral": 0.375,
                "recovery": 0.25,
                "inversion": 0.75,
            }
        ).astype(float)
    # Keep gross risky exposure within the backtest contract.
    # The inversion mix otherwise creates unintended 2.0 gross exposure.
    risky = w.columns
    gross = w[risky].abs().sum(axis=1).clip(lower=1.0)
    w[risky] = w[risky].div(gross, axis=0)
    w = w.resample("QE").last().reindex(close.index, method="ffill").fillna(0)
    w["_state"] = state_lbl
    return w


def strategy_yearly_risk_budget(state, base_weights=None):
    """Strategy 5 — yearly reflexive risk budget (portfolio-level state estimator).

    R_t = f(valuation, trend, credit, liquidity, vol, drawdown, fin. conditions)
    -> {0.25 defensive, 0.5 normal, 0.75 elevated, 1.0 full} risk scalar applied
    to a baseline allocation. Not a trading strategy: a risk governor.
    """
    close = state.close
    cols = list(close.columns)
    if base_weights is None:
        base_weights = pd.Series(1 / len(cols), index=cols)
    val = state.factors["valuation"]
    tr = state.factors["trend"]
    fc = state.factors["fincond"]
    frag = state.factors["fragility"]

    t252 = _tcol(tr, "SPY", "trend_252d", close.index)
    score = pd.DataFrame(index=close.index)
    score["val"] = pd.Series(
        val.get("valuation_pressure", 0.0), index=close.index
    ).fillna(0)
    score["trend"] = -pd.Series(t252, index=close.index).fillna(0)  # downtrend = risk
    score["fc"] = pd.Series(fc.get("FC_tight_z", 0.0), index=close.index).fillna(0)
    dd = (
        frag[("SPY", "drawdown")]
        if ("SPY", "drawdown") in frag.columns
        else pd.Series(0.0, index=close.index)
    )
    score["dd"] = (-dd * 5).fillna(0)
    R = score.mean(axis=1)
    R = R.rolling(63).mean()  # slow-moving by design

    budget = pd.cut(
        R, bins=[-np.inf, -0.5, 0.25, 1.0, np.inf], labels=[1.0, 0.75, 0.5, 0.25]
    ).astype(float)
    budget = budget.fillna(0.5)
    # step only once a year
    budget = (
        budget.resample("YE").last().reindex(close.index, method="ffill").fillna(0.5)
    )

    w = pd.DataFrame({c: base_weights[c] for c in cols}, index=close.index)
    w = w.mul(budget, axis=0)
    w["_risk_budget"] = budget
    w["_R_score"] = R
    return w
