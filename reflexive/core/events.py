"""Shock/decay event studies and channel decomposition."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..utils import rolling_beta, zscore

def shock_decay_study(close, ticker="SPY", thresh=2.5, vol_window=63,
                      horizons=(1, 3, 5, 10, 20)):
    """Classify every large shock by what happens *after* it.

    decay_n = |cumulative return over n days| / |shock day return|
      decay -> 0........ absorbed (transient noise)
      decay ~= constant. persistent (fundamental repricing)
      decay > 1......... amplified (reflexive regime)
    """
    px = close[ticker]
    ret = px.pct_change()
    vol = ret.rolling(vol_window).std()
    z = ret / vol.replace(0, np.nan)
    shock_idx = z[abs(z) > thresh].index

    rows = []
    for dt in shock_idx:
        i = close.index.get_loc(dt)
        shock_ret = ret.iloc[i]
        if pd.isna(shock_ret) or shock_ret == 0:
            continue
        row = {"date": dt, "shock": shock_ret, "shock_z": z.iloc[i],
               "dir": int(np.sign(shock_ret))}
        for h in horizons:
            if i + h < len(px):
                cum = px.iloc[i + h] / px.iloc[i] - 1
                row[f"decay_{h}d"] = abs(cum) / abs(shock_ret)
                row[f"fwd_{h}d"] = cum
        rows.append(row)
    ev = pd.DataFrame(rows).set_index("date") if rows else pd.DataFrame()

    def classify(r):
        d1 = r.get("decay_5d", np.nan)
        d2 = r.get("decay_20d", np.nan)
        if pd.isna(d1):
            return "unknown"
        if d2 > 1.2 or d1 > 1.2:
            return "amplify"
        if d1 < 0.4:
            return "absorb"
        return "persist"

    if not ev.empty:
        ev["regime"] = ev.apply(classify, axis=1)
    return ev



# ---------------------------------------------------------------------------
# Channel-conflict decomposition: which force won?
# ---------------------------------------------------------------------------

def decompose_gold_move(gold_ret, d_real_yield=None, d_dxy=None, d_vix=None,
                        d_oil=None, window=126, min_periods=63):
    """Attribute gold's daily moves to competing channels.

    Channels: rates (real yield + USD), haven (VIX), energy (oil).
    Returns (contributions DataFrame, dominant_channel Series).

    The Oct-2026 lesson: when 'rates' dominates a shock day, gold can fall
    *despite* geopolitical escalation -- the expectations channel overpowers
    the safe-haven flow channel. That conflict, not the shock alone, is the
    tradeable information.
    """
    parts = {}
    if d_real_yield is not None:
        parts["real_yield"] = d_real_yield
    if d_dxy is not None:
        parts["usd"] = d_dxy
    if d_vix is not None:
        parts["vix"] = d_vix
    if d_oil is not None:
        parts["oil"] = d_oil
    if not parts:
        raise ValueError("decompose_gold_move needs at least one factor series")
    X = pd.DataFrame(parts).dropna()
    y = gold_ret.reindex(X.index)
    betas = {k: rolling_beta(y, X[k], window, min_periods) for k in X.columns}
    contrib = pd.DataFrame({k: betas[k] * X[k] for k in X.columns}, index=X.index)
    contrib["residual"] = y - contrib.sum(axis=1)
    chan = pd.DataFrame(index=X.index)
    chan["rates"] = contrib[[c for c in ("real_yield", "usd")
                             if c in contrib]].abs().sum(axis=1)
    chan["haven"] = contrib["vix"].abs() if "vix" in contrib else 0.0
    chan["energy"] = contrib["oil"].abs() if "oil" in contrib else 0.0
    dominant = chan.idxmax(axis=1).rename("dominant_channel")
    return contrib, dominant


def liquidation_signature(oil_ret, gold_ret, gold_volshock=None, d_hy=None,
                          oil_z_window=63):
    """Forced-selling flag: oil shock + gold *down* + volume spike (+ wider spreads).

    Distinguishes margin-call liquidation (fast reversal -> 'absorb' in the
    shock/decay taxonomy) from a genuine hawkish repricing (persistent ->
    'persist'). Same price move, different trade.
    """
    oz = oil_ret / oil_ret.rolling(oil_z_window).std().replace(0, np.nan)
    sig = (oz > 2.5) & (gold_ret < 0)
    if gold_volshock is not None:
        sig = sig & (gold_volshock > 1.5)
    if d_hy is not None:
        sig = sig & (d_hy > 0)
    return sig.fillna(False).rename("liquidation")


def detect_energy_shock(brent_ret, thresh=0.04):
    """Flag daily Brent moves beyond threshold (Oct-2026 template: +4%)."""
    ev = brent_ret[brent_ret > thresh]
    return pd.DataFrame({"brent_shock": ev}).rename_axis("date")
