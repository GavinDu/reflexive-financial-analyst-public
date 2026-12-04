"""The 10-factor state-space builders."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import TREND_HORIZONS
from ..utils import zscore, velocity, acceleration, yoy

def factor_trend(close):
    """Factor 3: multi-speed trend spectrum (vol-scaled momentum).

    Columns are (ticker, metric) MultiIndex, consistent with the other
    factor builders.
    """
    logp = np.log(close)
    rets = logp.diff()
    out = {}
    for tkr in close.columns:
        lp, r = logp[tkr], rets[tkr]
        for h in TREND_HORIZONS:
            raw = lp.diff(h)                                     # h-day log return
            vol = r.rolling(h, min_periods=h // 2).std() * np.sqrt(h)
            out[(tkr, f"trend_{h}d")] = raw / vol.replace(0, np.nan)
            out[(tkr, f"trend_{h}d_raw")] = raw
        t21, t63 = out[(tkr, "trend_21d")], out[(tkr, "trend_63d")]
        t126 = out[(tkr, "trend_126d")]
        out[(tkr, "trend_fast")] = out[(tkr, "trend_5d")]
        out[(tkr, "trend_slow")] = out[(tkr, "trend_252d")]
        out[(tkr, "trend_accel")] = t21 - t63                    # fast minus slow
        out[(tkr, "trend_agree")] = (
            np.sign(pd.DataFrame({"a": t21, "b": t63, "c": t126})).sum(axis=1) / 3)
    df = pd.DataFrame(out)
    df.columns = pd.MultiIndex.from_tuples(df.columns, names=["ticker", "metric"])
    return df



def factor_volatility(close, ohlc=None):
    """Factor 9: volatility as a state variable, not just risk."""
    rets = np.log(close).diff()
    out = {}
    for tkr in close.columns:
        r = rets[tkr]
        rv21 = r.rolling(21).std() * np.sqrt(252)
        rv63 = r.rolling(63).std() * np.sqrt(252)
        out[(tkr, "vol_21d")] = rv21
        out[(tkr, "vol_z")] = zscore(rv21, 252)
        out[(tkr, "vol_accel")] = rv21.diff(21) - rv63.diff(63)
        if ohlc and "High" in ohlc and "Low" in ohlc:
            h, l = ohlc["High"][tkr], ohlc["Low"][tkr]
            park = np.log(h / l).rolling(21).apply(
                lambda x: np.sqrt((np.log(2)) ** -1 * np.mean(x ** 2)) * np.sqrt(252)
                if len(x) == 21 else np.nan, raw=False)
            out[(tkr, "vol_parkinson")] = park
    df = pd.DataFrame(out)
    df.columns = pd.MultiIndex.from_tuples(df.columns, names=["ticker", "metric"])
    return df


def factor_liquidity(close, volume, ohlc=None):
    """Factor 6: price-impact elasticity proxies."""
    rets = close.pct_change().abs()
    out = {}
    for tkr in close.columns:
        o = {}
        if volume is not None and tkr in volume:
            dv = volume[tkr] * close[tkr]                       # dollar volume
            o["amihud"] = rets[tkr] / dv.replace(0, np.nan)     # Amihud illiquidity
            o["amihud_z"] = zscore(o["amihud"], 252)
            o["turnover_z"] = zscore(dv, 252)
            o["vol_shock"] = volume[tkr] / volume[tkr].rolling(63).mean()
        if ohlc and "High" in ohlc and "Low" in ohlc:
            h, l = ohlc["High"][tkr], ohlc["Low"][tkr]
            o["hl_spread"] = (h - l) / close[tkr]               # range-based spread proxy
            o["hl_spread_z"] = zscore(o["hl_spread"], 252)
        for k, v in o.items():
            out[(tkr, k)] = v
    df = pd.DataFrame(out)
    if not df.empty:
        df.columns = pd.MultiIndex.from_tuples(df.columns, names=["ticker", "metric"])
    return df


def factor_positioning_flow(close, volume):
    """Factor 5: positioning/flow proxies (price-only in v1).

    EXTENSION POINT: add CFTC COT net positioning (dealer / asset manager /
    leveraged money), ETF/fund flows, options open interest, dealer gamma.
    """
    out = {}
    for tkr in close.columns:
        o = {}
        if volume is not None and tkr in volume:
            v = volume[tkr]
            o["flow_21d"] = v.rolling(21).mean() / v.rolling(252).mean() - 1
            o["flow_z"] = zscore(v, 63)
            # crowding proxy: price and volume trending together
            o["crowding"] = close[tkr].pct_change(63).rolling(63).corr(
                v.rolling(63).mean())
        o["pos_extreme"] = zscore(close[tkr].pct_change(63), 252)  # extended move
        for k, v_ in o.items():
            out[(tkr, k)] = v_
    df = pd.DataFrame(out)
    df.columns = pd.MultiIndex.from_tuples(df.columns, names=["ticker", "metric"])
    return df


def factor_fragility(close, vol_df=None, liq_df=None):
    """Factor 10: distance to constraint -> fragility ~= 1 / distance."""
    out = {}
    for tkr in close.columns:
        px = close[tkr]
        roll_max = px.rolling(252, min_periods=63).max()
        dd = px / roll_max - 1                                   # drawdown <= 0
        o = {
            "drawdown": dd,
            "dist_to_high": 1 - px / roll_max,                    # D_t
            "fragility_dd": 1 / (1 - px / roll_max + 0.02),       # 1/D_t
        }
        if vol_df is not None and (tkr, "vol_21d") in vol_df.columns:
            rv = vol_df[(tkr, "vol_21d")]
            o["convexity_stress"] = rv * dd.abs()                 # vol x drawdown
        for k, v in o.items():
            out[(tkr, k)] = v
    df = pd.DataFrame(out)
    df.columns = pd.MultiIndex.from_tuples(df.columns, names=["ticker", "metric"])
    return df


def factor_financial_conditions(macro):
    """Factor 8: aggregate funding environment (NFCI family + curve + spreads)."""
    if macro.empty:
        return pd.DataFrame()
    o = {}
    for k in ("NFCI", "ANFCI", "STLFSI"):
        if k in macro:
            o[f"{k}"] = macro[k]
            o[f"{k}_z"] = zscore(macro[k], 252 * 5 // 5)  # long window on daily ffill
            o[f"d_{k}"] = velocity(macro[k], 21)
            o[f"acc_{k}"] = acceleration(macro[k], 63)
    if "DGS10" in macro and "DGS2" in macro:
        o["curve_10y2y"] = macro["DGS10"] - macro["DGS2"]
        o["d_curve"] = velocity(o["curve_10y2y"], 21)
    if "DGS10" in macro and "T10YIE" in macro:
        o["real_10y"] = macro["DGS10"] - macro["T10YIE"]
        o["real_10y_z"] = zscore(o["real_10y"], 252)
    if "BAMLH0A0HYM2" in macro:
        o["hy_spread"] = macro["BAMLH0A0HYM2"]
        o["hy_spread_z"] = zscore(macro["BAMLH0A0HYM2"], 252)
        o["d_hy"] = velocity(macro["BAMLH0A0HYM2"], 21)
    if "BAMLC0A0CM" in macro:
        o["ig_spread_z"] = zscore(macro["BAMLC0A0CM"], 252)
    df = pd.DataFrame(o)
    # composite: positive = tighter conditions
    parts = [df[c] for c in df.columns if c.endswith("_z") and "curve" not in c]
    if parts:
        df["FC_tight_z"] = pd.concat(parts, axis=1).mean(axis=1)
        df["d_FC"] = velocity(df["FC_tight_z"], 21)
        df["acc_FC"] = acceleration(df["FC_tight_z"], 63)
    return df


def factor_fundamentals(macro):
    """Factor 1: growth/inflation level, velocity, acceleration."""
    if macro.empty:
        return pd.DataFrame()
    o = {}
    if "INDPRO" in macro:
        g = yoy(macro["INDPRO"], 12)
        o["growth_level"], o["growth_vel"], o["growth_acc"] = g, velocity(g, 6), acceleration(g, 12)
    if "PAYEMS" in macro:
        g = macro["PAYEMS"].pct_change(12)
        o["jobs_level"], o["jobs_vel"] = g, velocity(g, 6)
    if "UNRATE" in macro:
        o["unrate_chg"] = macro["UNRATE"].diff(12)
    if "CPIAUCSL" in macro:
        p = yoy(macro["CPIAUCSL"], 12)
        o["infl_level"], o["infl_vel"], o["infl_acc"] = p, velocity(p, 6), acceleration(p, 12)
    if "T10YIE" in macro and "infl_level" in o:
        # expectation gap: what market expects vs realized inflation
        o["expect_gap_infl"] = macro["T10YIE"] - o["infl_level"]
    df = pd.DataFrame(o)
    growth_cols = [c for c in ("growth_level", "jobs_level") if c in df]
    if growth_cols:
        df["growth_composite"] = pd.concat(
            [zscore(df[c], 120) for c in growth_cols], axis=1).mean(axis=1)
    return df


def factor_valuation(close, macro):
    """Factor 2: valuation pressure proxies.

    v1 has no earnings feed, so this is honest about being a *pressure* proxy:
    extendedness + real-yield discount + credit risk premium.
    EXTENSION POINT: Shiller CAPE, forward P/E, EV/EBITDA from an earnings feed.
    """
    o = {}
    px = close["SPY"] if "SPY" in close else close.iloc[:, 0]
    o["extendedness"] = px / px.rolling(200, min_periods=100).mean() - 1
    o["extendedness_z"] = zscore(o["extendedness"], 252)
    if not macro.empty:
        if "real_10y_z" in macro:
            o["discount_z"] = macro["real_10y_z"]
        if "hy_spread_z" in macro:
            o["risk_prem_z"] = macro["hy_spread_z"]
    df = pd.DataFrame(o, index=close.index)
    zcols = [c for c in df.columns if c.endswith("_z")]
    if zcols:
        df["valuation_pressure"] = pd.concat([df[c] for c in zcols], axis=1).mean(axis=1)
    return df


def factor_expectations(macro):
    """Factor 4: expectations / narrative proxies.

    EXTENSION POINT: analyst revisions, earnings-call NLP, news sentiment,
    prediction markets, options-implied distributions.
    """
    if macro.empty:
        return pd.DataFrame()
    o = {}
    if "T10YIE" in macro:
        o["infl_exp"] = macro["T10YIE"]
        o["d_infl_exp"] = velocity(macro["T10YIE"], 21)
    if "DGS10" in macro and "DGS2" in macro:
        curve = macro["DGS10"] - macro["DGS2"]
        o["curve"] = curve
        o["d_curve_exp"] = velocity(curve, 21)   # steepening = growth optimism
    if "BAMLH0A0HYM2" in macro:
        o["d_hy_exp"] = -velocity(macro["BAMLH0A0HYM2"], 21)  # spread tightening = optimism
    return pd.DataFrame(o)



# ---------------------------------------------------------------------------
# Factor 4 extension: 24/7 gold sentiment (暗盘黄金)
# ---------------------------------------------------------------------------

def factor_offhours_sentiment(paxg, price_index):
    """24/7 gold sentiment factor.

    weekend_fear_z (Monday-dated) aligned onto the trading calendar via
    forward-fill. Feeds Factor 4 (expectations/narrative): when futures are
    shut, PAXG is the only continuous gold price -- its weekend drift is
    the market's unfiltered geopolitical read.
    """
    from data_loader.market import weekend_fear_gauge
    wf = weekend_fear_gauge(paxg)
    df = pd.DataFrame({"weekend_fear": wf})
    return df.reindex(price_index, method="ffill")


# ---------------------------------------------------------------------------
# Factor 4 extension: decoupled news sentiment (news agent -> news DB -> here)
# ---------------------------------------------------------------------------

def factor_news_sentiment(newsdb, price_index, entity=None,
                          session_calendar=None, venue="XNYS",
                          strict_calendar=False):
    """News-sentiment factor, read from the decoupled news DB.

    The core never fetches news: the news agent owns fetching + extraction
    and writes NewsEvent rows; this only aggregates. Missing or empty DB
    -> empty frame (callers degrade gracefully).
    """
    # Historical features must use the event VERSION and ingestion time
    # available at EACH decision close, not the latest revised NewsDB row.
    s = newsdb.point_in_time_sentiment(
        price_index, entity=entity, session_calendar=session_calendar,
        venue=venue, strict_calendar=strict_calendar)
    if s.empty:
        return pd.DataFrame(index=price_index)
    s = s.reindex(price_index, method="ffill").fillna(0.0)
    return pd.DataFrame({
        "news_sentiment": s,
        "news_sentiment_z": zscore(s, 63),
    }, index=price_index)
