"""Deterministic market anomaly scans independent of the portfolio book.

Price and relative-return signals are *observations*, not causal claims. A
news match is contextual evidence only. All rolling estimates exclude the
current bar, and scan_asof prevents future bars from entering a replay.
"""

from __future__ import annotations

import hashlib
import math
from datetime import datetime

import numpy as np
import pandas as pd


def _utc(value) -> pd.Timestamp:
    t = pd.Timestamp(value)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _observed_news_clock(story: object) -> pd.Timestamp | None:
    """First local availability, never a publisher-only backdated timestamp.

    This is an in-process historical replay guard. It cannot independently
    authenticate the vendor or the truth of the supplied first-known clock.
    """
    if not isinstance(story, dict):
        return None

    def aware(value: object) -> pd.Timestamp | None:
        if not isinstance(value, (str, datetime, pd.Timestamp)):
            return None
        try:
            ts = pd.Timestamp(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if pd.isna(ts) or ts.tzinfo is None:
            return None
        return ts.tz_convert("UTC")

    published = aware(story.get("published_at"))
    if published is None:
        return None
    has_revision = "available_at" in story
    has_fetch = "fetched_at" in story
    if not has_revision and not has_fetch:
        # A historical publisher print is not a first-observed source.
        return None
    first_known = aware(story.get("available_at")) if has_revision else None
    fetched = aware(story.get("fetched_at")) if has_fetch else None
    if has_revision and first_known is None or has_fetch and fetched is None:
        return None
    # A locally claimed first-known revision cannot precede the actually
    # supplied fetch/recorded observation. Refuse contradictory provenance.
    if first_known is not None and fetched is not None and first_known < fetched:
        return None
    observed = first_known if first_known is not None else fetched
    if observed is None or observed < published:
        return None
    return observed


def detect_anomalies(
    close: pd.DataFrame,
    *,
    asof: str | datetime,
    benchmark: str = "SPY",
    window: int = 30,
    threshold: float = 3.0,
    min_history: int = 20,
    news: list[dict] | None = None,
) -> list[dict]:
    """Return event candidates for the most recent completed observation.

    Assumes bars are *completed* as of their timestamps. A dataframe with
    missing/asynchronous bars does not silently forward-fill them. Relative
    residual is r_asset-r_benchmark on their common observed timestamps.
    Robust z scores use prior median/MAD and an std fallback for zero MAD.
    """
    if not isinstance(close, pd.DataFrame) or close.empty:
        return []
    if window < min_history or min_history < 5 or threshold <= 0:
        raise ValueError("invalid detector window/threshold")
    frame = close.copy()
    frame.index = pd.to_datetime(frame.index, utc=True)
    frame = frame.loc[frame.index <= _utc(asof)].sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    frame = frame.apply(pd.to_numeric, errors="coerce")
    frame = frame.where(frame > 0)
    if len(frame) < min_history + 2:
        return []
    returns = frame.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    current_ts = frame.index[-1]
    events: list[dict] = []
    for asset in sorted(frame.columns):
        if pd.isna(returns.at[current_ts, asset]):
            continue
        checks = {"absolute_return": returns[asset]}
        if benchmark in returns.columns and asset != benchmark:
            checks["benchmark_relative"] = (
                returns[asset] - returns[benchmark]
            ).dropna()
        for channel, series in checks.items():
            if current_ts not in series.index or not np.isfinite(
                series.loc[current_ts]
            ):
                continue
            prior = series.loc[series.index < current_ts].dropna().tail(window)
            if len(prior) < min_history:
                continue
            median = float(prior.median())
            mad = float(np.median(np.abs(prior.to_numpy() - median)))
            scale = 1.4826 * mad if mad > 1e-10 else float(prior.std(ddof=1))
            if not math.isfinite(scale) or scale <= 1e-10:
                continue
            actual = float(series.loc[current_ts])
            z = (actual - median) / scale
            if abs(z) < threshold:
                continue
            stamp = current_ts.isoformat()
            identifier = hashlib.sha256(
                f"{asset}|{channel}|{stamp}".encode()
            ).hexdigest()[:20]
            linked = []
            for item in news or []:
                first_known = _observed_news_clock(item)
                if first_known is None or first_known > current_ts:
                    continue
                if asset in (item.get("entities") or []):
                    linked.append(
                        str(
                            item.get("event_id")
                            or item.get("dedup_key")
                            or item.get("url")
                            or ""
                        )
                    )
            events.append(
                {
                    "event_id": identifier,
                    "status": "unexplained",
                    "first_observed_at": stamp,
                    "detected_at": _utc(asof).isoformat(),
                    "asset": asset,
                    "channel": channel,
                    "observed_return": round(actual, 8),
                    "expected_return": round(median, 8),
                    "robust_z": round(float(z), 4),
                    "severity": round(min(1.0, abs(z) / 8), 4),
                    "history_points": len(prior),
                    "news_refs": sorted(set(x for x in linked if x)),
                    "interpretation": "unexplained_anomaly_not_causal_attribution",
                }
            )
    return sorted(events, key=lambda x: (-abs(x["robust_z"]), x["asset"], x["channel"]))
