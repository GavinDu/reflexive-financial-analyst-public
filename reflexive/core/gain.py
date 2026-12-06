"""Reflexive-gain estimation (four partial gains)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..utils import rolling_beta


def estimate_reflexive_gain(state, macro):
    """Estimate the four partial gains as rolling proxies.

    G_B    behavioral:  d(expectations)/d(price)  ~ beta(d_infl_exp, SPY ret)
    G_F    flow:        d(flow)/d(expectations)   ~ beta(vol_shock, d_curve)
    G_M    impact:      d(price)/d(flow)          ~ beta(SPY ret, vol_shock)
    G_Fund fundamental: d(fundamentals)/d(price)  ~ beta(d_FC, SPY ret) (sign-aware)

    Returns a DataFrame with each gain proxy + composite loop gain and a
    state-dependent gain modulator from leverage/liquidity/vol state.
    """
    out = {}
    spy_ret = np.log(state["close"]["SPY"]).diff() if "SPY" in state["close"] else None
    if spy_ret is None:
        return pd.DataFrame()

    exp = state.get("expectations", pd.DataFrame())
    if not exp.empty and "d_infl_exp" in exp:
        out["G_B"] = rolling_beta(exp["d_infl_exp"], spy_ret, 63)
    if not exp.empty and "d_curve_exp" in exp:
        out["G_B_curve"] = rolling_beta(exp["d_curve_exp"], spy_ret, 63)

    flow = state.get("flow", pd.DataFrame())
    liq = state.get("liquidity", pd.DataFrame())
    vs = (
        liq[("SPY", "vol_shock")]
        if not liq.empty and ("SPY", "vol_shock") in liq.columns
        else None
    )
    if vs is not None:
        out["G_M"] = rolling_beta(spy_ret, vs, 63)  # price sensitivity to flow
        if not exp.empty and "d_curve_exp" in exp:
            out["G_F"] = rolling_beta(vs, exp["d_curve_exp"], 63)

    fc = state.get("fincond", pd.DataFrame())
    if not fc.empty and "d_FC" in fc:
        # tighter conditions after rallies => negative fundamental feedback
        out["G_Fund"] = rolling_beta(fc["d_FC"], spy_ret, 126)

    # trend persistence as an additional loop-gain read: autocorr of returns
    out["trend_persist"] = spy_ret.rolling(63).apply(
        lambda x: pd.Series(x).autocorr(5) if len(x) == 63 else np.nan, raw=False
    )

    g = pd.DataFrame(out)
    # composite loop gain: product of available partial gains (sign-aware)
    parts = [c for c in ("G_B", "G_F", "G_M", "G_Fund") if c in g]
    if parts:
        g["G_loop"] = g[parts].prod(axis=1, skipna=False)
        # state-dependent modulator: gain rises with leverage/illiquidity/vol
        mod = pd.Series(1.0, index=g.index)
        if not fc.empty and "FC_tight_z" in fc:
            mod = mod * (1 + 0.25 * fc["FC_tight_z"].clip(-2, 3))
        if not liq.empty and ("SPY", "amihud_z") in liq.columns:
            mod = mod * (1 + 0.25 * liq[("SPY", "amihud_z")].clip(-2, 3))
        g["G_loop_state_adj"] = g["G_loop"] * mod
    # stability read: |G|<1 damps, ~=1 critical, >1 self-amplifying
    if "G_loop_state_adj" in g:
        g["stability"] = pd.cut(
            g["G_loop_state_adj"].abs(),
            bins=[-np.inf, 0.5, 1.0, 1.5, np.inf],
            labels=["damped", "neutral", "critical", "amplifying"],
        )
    return g
