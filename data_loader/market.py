"""Data ingestion: yfinance, FRED, synthetic bars, 24/7 gold."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from hashlib import sha256

import numpy as np
import pandas as pd

from data_loader.macro_vintages import align_macro_vintages_to_daily
from data_loader.receipts import receipt_sha256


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


def _local_provider_receipt(
    source_id, source_version, identity, payload, event_time_semantics
):
    ingested_at = datetime.now(UTC)
    content_sha = sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    receipt = {
        "schema": "rfa/local-provider-panel-receipt/1",
        "source_id": source_id,
        "source_version": source_version or "unknown",
        "identity": identity,
        "event_time_semantics": event_time_semantics,
        "source_published_at": None,
        "first_available_at": None,
        "vendor_first_available_attested": False,
        "ingested_at": ingested_at.isoformat(),
        "revision_id": "unversioned",
        "license_id": "unknown",
        "license_terms_sha256": None,
        "redistribution_allowed": False,
        "attribution_required": True,
        "content_sha256": content_sha,
    }
    bound_payload_sha = sha256(
        json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    receipt["receipt_sha256"] = receipt_sha256(
        kind="provider-panel",
        identity=[str(source_id), str(identity)],
        recorded_at=ingested_at.isoformat(),
        payload_sha256=bound_payload_sha,
    )
    return receipt


def verify_local_provider_receipt(receipt):
    if (
        not isinstance(receipt, dict)
        or receipt.get("schema") != "rfa/local-provider-panel-receipt/1"
    ):
        raise ValueError("invalid local provider panel receipt")
    payload = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    bound_payload_sha = sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    expected = receipt_sha256(
        kind="provider-panel",
        identity=[str(receipt.get("source_id")), str(receipt.get("identity"))],
        recorded_at=receipt.get("ingested_at"),
        payload_sha256=bound_payload_sha,
    )
    if receipt.get("receipt_sha256") != expected:
        raise ValueError("local provider panel receipt checksum mismatch")


def require_provider_panel_redistributable(
    receipt, *, attribution_provided: bool = False
):
    verify_local_provider_receipt(receipt)
    if not isinstance(attribution_provided, bool):
        raise TypeError("attribution acknowledgement must be boolean")
    license_id = receipt.get("license_id")
    if (
        not isinstance(license_id, str)
        or license_id.lower() in {"", "unknown", "unverified"}
        or not receipt.get("license_terms_sha256")
        or receipt.get("redistribution_allowed") is not True
    ):
        raise PermissionError("provider panel license does not authorize redistribution")
    if receipt.get("attribution_required") is True and not attribution_provided:
        raise PermissionError("provider panel license requires attribution before redistribution")


def fetch_prices(tickers, period="10y", interval="1d", timeout=90):
    """Download OHLCV with a local receipt; vendor vintage and license remain unknown."""
    if isinstance(tickers, str):
        tickers = [tickers]
    tickers = list(tickers)
    data = _yf_download(tickers, period, interval, timeout)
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
    import yfinance as yf

    payload = {
        "close": close.to_json(orient="split", date_format="iso"),
        "volume": volume.to_json(orient="split", date_format="iso") if volume is not None else None,
        "ohlc": {
            key: value.to_json(orient="split", date_format="iso")
            for key, value in ohlc.items()
        },
    }
    receipt = _local_provider_receipt(
        "yfinance",
        getattr(yf, "__version__", "unknown"),
        ",".join(sorted(tickers)),
        payload,
        "provider_session_date_timezone_unresolved",
    )
    close.attrs["source_receipt"] = receipt
    if volume is not None:
        volume.attrs["source_receipt"] = receipt
    for panel in ohlc.values():
        panel.attrs["source_receipt"] = receipt
    return {"close": close, "volume": volume, "ohlc": ohlc, "source_receipt": receipt}


def fetch_prices_sequential(tickers, period="2y", interval="1d", timeout=60):
    """Fetch tickers one at a time and concatenate.

    Bulk yfinance downloads get rate-limited/timed-out from this VM; the
    sequential path is slower but reliable. Tickers that fail are skipped
    with a warning (reported, never silent).
    """
    if isinstance(tickers, str):
        tickers = [tickers]
    tickers = list(tickers)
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
    payload = {
        "close": close.to_json(orient="split", date_format="iso"),
        "volume": volume.to_json(orient="split", date_format="iso") if volume is not None else None,
    }
    import yfinance as yf

    receipt = _local_provider_receipt(
        "yfinance",
        getattr(yf, "__version__", "unknown"),
        ",".join(sorted(tickers)),
        payload,
        "provider_session_date_timezone_unresolved",
    )
    close.attrs["source_receipt"] = receipt
    if volume is not None:
        volume.attrs["source_receipt"] = receipt
    return {
        "close": close,
        "volume": volume,
        "ohlc": {},
        "failed": failed,
        "source_receipt": receipt,
    }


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
    """Pull raw FRED observations with local receipts, not vendor vintage proof.

    Credential order: Secure Vault (custom.fred) -> explicit api_key arg ->
    FRED_API_KEY env. Gracefully returns an empty DataFrame when nothing is
    available so the rest of the pipeline can run price-only.
    """
    from reflexive.core.config import FRED_SERIES

    if isinstance(series_ids, str):
        series_ids = [series_ids]
    series_ids = list(series_ids or list(FRED_SERIES))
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
            empty = pd.DataFrame()
            empty.attrs["source_receipt"] = _local_provider_receipt(
                "FRED",
                "unavailable",
                ",".join(sorted(series_ids)),
                {"observations": []},
                "observation_period_date_and_publication_time_unknown",
            )
            empty.attrs["source_vintage_records"] = None
            empty.attrs["vendor_vintages_attested"] = False
            empty.attrs["point_in_time_attested"] = False
            return empty
        from fredapi import Fred

        fred = Fred(api_key=key)
        for sid in series_ids:
            try:
                out[sid] = fred.get_series(sid)
            except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError) as e:  # one bad series shouldn't kill the batch
                print(f"[fred] {sid}: {e}")
    df = pd.DataFrame(out)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    payload = df.to_json(orient="split", date_format="iso")
    try:
        import fredapi

        provider_version = getattr(fredapi, "__version__", "unknown")
    except ImportError:
        provider_version = "FRED-API-observations-unversioned"
    receipt = _local_provider_receipt(
        "FRED",
        provider_version,
        ",".join(sorted(series_ids)),
        payload,
        "observation_period_date; publication_and_first_available_times_unattested",
    )
    df.attrs["source_receipt"] = receipt
    df.attrs["source_vintage_records"] = None
    df.attrs["vendor_vintages_attested"] = False
    df.attrs["point_in_time_attested"] = False
    return df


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


# Approximate release lags retained only for explicitly non-attested analysis.
# They are not a substitute for source-published/first-available timestamps,
# revision history or ALFRED-style vintage receipts.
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


def align_macro_to_daily(
    fred_df,
    price_index,
    point_in_time=True,
    *,
    vintage_records=None,
    decision_asof_index=None,
    source_id=None,
    allow_unattested_synthetic=False,
):
    """Align macro data without inferring availability from observation dates.

    Point-in-time mode requires immutable source-vintage receipts. The legacy
    same-day forward-fill path remains available only through the explicit
    point_in_time=False opt-out and is marked non-attested.
    """
    if fred_df is None or fred_df.empty:
        return pd.DataFrame(index=price_index)
    if point_in_time:
        records = vintage_records
        if records is None:
            records = fred_df.attrs.get("source_vintage_records")
        if records is None:
            raise ValueError(
                "point-in-time macro alignment requires source-vintage receipts; "
                "observation-date release-lag estimates are not an attestation"
            )
        return align_macro_vintages_to_daily(
            records,
            price_index,
            decision_asof_index=decision_asof_index,
            source_id=source_id,
            allow_unattested_synthetic=allow_unattested_synthetic,
        )
    aligned = fred_df.reindex(price_index, method="ffill")
    aligned.attrs["point_in_time_attested"] = False
    aligned.attrs["vendor_vintages_attested"] = False
    aligned.attrs["availability_policy"] = "explicit_non_point_in_time_forward_fill"
    return aligned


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
