"""Data ingestion: yfinance, FRED, synthetic bars, 24/7 gold."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd


def _yf_download(tickers, period, interval, timeout=90):
    """yfinance download with a hard timeout (it can hang on bad networks)."""
    import threading

    import yfinance as yf

    box, err = {}, {}

    def run():
        try:
            box["data"] = yf.download(
                tickers,
                period=period,
                interval=interval,
                auto_adjust=True,
                progress=False,
                threads=True,
            )
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            RuntimeError,
        ) as e:  # report, don't crash
            err["exc"] = e

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        raise TimeoutError(
            f"yfinance download timed out after {timeout}s "
            "(network blocked?). Use make_synthetic_bars() for offline testing."
        )
    if "exc" in err:
        raise RuntimeError(f"yfinance download failed: {err['exc']}")
    return box["data"]


def fetch_prices(tickers, period="10y", interval="1d", timeout=90):
    """Download OHLCV via yfinance. Returns dict with 'close','volume','ohlc'."""
    if isinstance(tickers, str):
        tickers = [tickers]
    data = _yf_download(list(tickers), period, interval, timeout)
    if isinstance(data.columns, pd.MultiIndex):
        close = data["Close"].copy()
        volume = (
            data["Volume"].copy()
            if "Volume" in data.columns.get_level_values(0)
            else None
        )
        ohlc = {
            k: data[k]
            for k in ("Open", "High", "Low", "Close")
            if k in data.columns.get_level_values(0)
        }
    else:  # single ticker -> flat columns
        close = data[["Close"]].rename(columns={"Close": tickers[0]})
        volume = (
            data[["Volume"]].rename(columns={"Volume": tickers[0]})
            if "Volume" in data
            else None
        )
        ohlc = {
            k: data[[k]].rename(columns={k: tickers[0]})
            for k in ("Open", "High", "Low", "Close")
            if k in data
        }
    close = close.dropna(how="all")
    return {"close": close, "volume": volume, "ohlc": ohlc}


def fetch_prices_sequential(tickers, period="2y", interval="1d", timeout=60):
    """Fetch tickers one at a time and concatenate.

    Bulk yfinance downloads get rate-limited/timed-out from this VM; the
    sequential path is slower but reliable. Tickers that fail are skipped
    with a warning (reported, never silent).
    """
    if isinstance(tickers, str):
        tickers = [tickers]
    closes, volumes = {}, {}
    failed = []
    for t in tickers:
        try:
            d = _yf_download([t], period, interval, timeout)
            if isinstance(d.columns, pd.MultiIndex):
                c = (
                    d["Close"].iloc[:, 0]
                    if "Close" in d.columns.get_level_values(0)
                    else None
                )
                v = (
                    d["Volume"].iloc[:, 0]
                    if "Volume" in d.columns.get_level_values(0)
                    else None
                )
            else:
                c = d.get("Close")
                v = d.get("Volume")
            if c is None or c.dropna().empty:
                raise ValueError("empty series")
            c.name, closes[t] = t, c
            if v is not None:
                v.name, volumes[t] = t, v
        except Exception as e:  # noqa: BLE001
            failed.append(t)
            print(f"[prices] {t}: skipped ({type(e).__name__})")
    if failed:
        print(f"[prices] {len(failed)}/{len(tickers)} tickers failed: {failed}")
    close = pd.DataFrame(closes).dropna(how="all").sort_index()
    volume = pd.DataFrame(volumes).sort_index() if volumes else None
    return {"close": close, "volume": volume, "ohlc": {}, "failed": failed}


def _fred_series_vault(series_id, credential="custom.fred"):
    """Fetch one FRED series via the Secure Vault (no raw key in code).

    Uses a surrogate from authd; Sentinel swaps in the real key on approved
    egress to api.stlouisfed.org. Raises on failure so callers can fall back.
    The credentials helper is loaded by file location -- it must NOT mutate
    sys.path (review finding: sandbox-specific code in the core path).
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "dynamic_credentials",
        "/opt/muse/skills/custom-connector-setup/bin/dynamic_credentials.py",
    )
    dc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dc)
    url_with_surrogate_query_param = dc.url_with_surrogate_query_param
    read_json_response = dc.read_json_response
    import urllib.request

    base = (
        "https://api.stlouisfed.org/fred/series/observations"
        f"?series_id={series_id}&file_type=json"
    )
    url = url_with_surrogate_query_param(
        base, credential, allowed_hosts=["api.stlouisfed.org"]
    )

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args):
            raise RuntimeError("redirect refused, verify the endpoint")

    req = urllib.request.Request(url)
    with urllib.request.build_opener(NoRedirect()).open(req, timeout=30) as resp:
        data = read_json_response(resp)
    idx, vals = [], []
    for o in data.get("observations", []):
        try:
            v = float(o["value"])
        except (TypeError, ValueError):
            continue  # "." = not yet published
        idx.append(pd.to_datetime(o["date"]))
        vals.append(v)
    return pd.Series(vals, index=idx, name=series_id)


def fetch_fred(series_ids=None, api_key=None):
    """Pull FRED series. Returns DataFrame (daily ffill later).

    Credential order: Secure Vault (custom.fred) -> explicit api_key arg ->
    FRED_API_KEY env. Gracefully returns an empty DataFrame when nothing is
    available so the rest of the pipeline can run price-only.
    """
    from reflexive.core.config import FRED_SERIES

    series_ids = series_ids or list(FRED_SERIES)
    out = {}
    use_vault = api_key is None and not os.environ.get("FRED_API_KEY")
    if use_vault:
        for sid in series_ids:
            try:
                out[sid] = _fred_series_vault(sid)
            except (OSError, ValueError, TypeError, KeyError, RuntimeError) as e:
                print(f"[fred] {sid}: {e}")
    else:
        key = api_key or os.environ.get("FRED_API_KEY")
        if not key:
            print(
                "[fred] no credential (vault or FRED_API_KEY) -> macro "
                "factors will run in price-only degraded mode."
            )
            return pd.DataFrame()
        from fredapi import Fred

        fred = Fred(api_key=key)
        for sid in series_ids:
            try:
                out[sid] = fred.get_series(sid)
            except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError) as e:  # one bad series shouldn't kill the batch
                print(f"[fred] {sid}: {e}")
    df = pd.DataFrame(out)
    df.index = pd.to_datetime(df.index)
    return df.sort_index()


def align_to_trading_calendar(frame, anchor="SPY"):
    """Restrict a mixed 24/7 + exchange-hours panel to the anchor's sessions.

    fetch_prices_sequential unions the calendars, so adding BTC/ETH puts NaN
    weekend rows under every equity/ETF. Then pct_change() is NaN on every
    Monday and rolling(21) windows (which need 21 valid rows) never fill, so
    vol/trend factors come out empty. Keeping only the anchor's trading days
    fixes both: 24/7 assets keep their close on those days and their weekend
    move shows up in the next session's close-to-close return, exactly like
    a holiday gap for equities.

    No-op when the anchor is absent or the frame is already exchange-only.
    """
    if frame is None or len(frame) == 0 or anchor not in frame.columns:
        return frame
    days = frame.index[frame[anchor].notna()]
    return frame.loc[days]


# Conservative release lags (calendar days from observation date to first
# public availability), from BLS / BEA / Federal Reserve release schedules.
# Point-in-time discipline: a macro print must not enter any feature before
# the day it was actually published. This table is the 80% fix; full
# ALFRED vintage retrieval (revision history) remains future work.
RELEASE_LAG_DAYS = {
    "DGS10": 1,
    "DGS2": 1,
    "T10YIE": 1,  # H.15, next business day
    "BAMLH0A0HYM2": 1,
    "BAMLC0A0CM": 1,  # ICE spreads, next day
    "NFCI": 7,
    "ANFCI": 7,  # Chicago Fed weekly (Wed)
    "STLFSI": 7,  # St. Louis Fed weekly
    "WALCL": 6,  # H.4.1 (Thu after Wed)
    "INDPRO": 16,  # mid-month, prior month
    "CPIAUCSL": 12,  # ~10-14d after month end
    "PAYEMS": 30,
    "UNRATE": 30,  # Employment Situation
    "M2SL": 25,  # ~3-4 weeks
}


def align_macro_to_daily(fred_df, price_index, point_in_time=True):
    """Align macro series onto the daily trading calendar, as-of style.

    With point_in_time=True (default), each series is first shifted by
    its release lag, so the value carried onto day t is the latest print
    that was PUBLIC by t -- the old behavior (forward-fill by observation
    date) leaked releases into features days to weeks early. Series not
    in RELEASE_LAG_DAYS are treated as available same-day.
    """
    if fred_df.empty:
        return fred_df
    df = fred_df.copy()
    df.index = pd.to_datetime(df.index)
    if point_in_time:
        shifted = {}
        for col in df.columns:
            s = df[col].dropna()
            lag = RELEASE_LAG_DAYS.get(col, 0)
            if lag:
                s.index = s.index + pd.Timedelta(days=int(lag))
            shifted[col] = s
        df = pd.DataFrame(shifted).sort_index()
    return df.reindex(price_index, method="ffill")


# ---------------------------------------------------------------------------
# 24/7 gold ("暗盘黄金") feed
# ---------------------------------------------------------------------------


def fetch_offhours(tickers=None, period="3mo", interval="1d", timeout=90):
    """Fetch 24/7 instruments (PAXG-USD etc.). Thin wrapper over fetch_prices."""
    from reflexive.core.config import OFFHOURS

    tickers = tickers or list(OFFHOURS)
    return fetch_prices(tickers, period=period, interval=interval, timeout=timeout)


def weekend_drift(paxg):
    """Friday-close -> Sunday-close drift of 24/7 gold, dated the next Monday.

    paxg: Series of daily closes *including weekends* (crypto bars).
    Positive = gold bid built over the weekend while futures were shut.
    This is the "暗盘" read: what the market did while COMEX/SGE slept.
    """
    p = paxg.asfreq("D").ffill()
    fri = p[p.index.day_of_week == 4]
    out = {}
    for dt, px_fri in fri.items():
        sun, mon = dt + pd.Timedelta(days=2), dt + pd.Timedelta(days=3)
        if sun in p.index and not pd.isna(p.loc[sun]) and px_fri:
            out[mon] = p.loc[sun] / px_fri - 1
    s = pd.Series(out).sort_index()
    s.index = pd.to_datetime(s.index)
    return s.rename("weekend_drift")


def weekend_fear_gauge(paxg, window=52, min_periods=12):
    """Z-scored weekend gold drift: the 24/7 fear gauge.

    Spikes when off-hours gold reprices aggressively while traditional
    venues are closed -- a pure expectations-channel read, uncontaminated
    by equity-session flows.
    """
    from reflexive.utils import zscore

    return zscore(weekend_drift(paxg), window=window, min_periods=min_periods).rename(
        "weekend_fear_z"
    )


def make_synthetic_paxg(gld_like, seed=7, weekend_vol=0.0012):
    """Synthetic 24/7 gold: a GLD-like path extended to a 7-day calendar."""
    rng = np.random.default_rng(seed)
    idx7 = pd.date_range(gld_like.index[0], gld_like.index[-1], freq="D")
    px = gld_like.reindex(idx7, method="ffill")
    px = px * (1 + weekend_vol * rng.standard_normal(len(idx7)))
    return px.rename("PAXG-USD")
