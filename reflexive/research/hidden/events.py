"""Event library: the Event x Asset response matrix.

An event is a VECTOR, not a label: factor-neutral cross-asset responses at
multiple horizons plus the latent factor state at event time. Events come
from three sources: price-shock detection, the news DB, and hand-labeled
case studies.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd


@dataclass
class EventRecord:
    event_id: str
    date: pd.Timestamp  # event date (trading day)
    label: str
    event_type: str  # newsdb EventType value, "price_shock", "labeled"
    response_1d: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    response_5d: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    factor_state: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    confidence: float = 0.5
    source: str = "price_detector"


def detect_price_shocks(
    close: pd.DataFrame, z_thresh: float = 3.0, min_assets: int = 3, merge_days: int = 2
) -> list[dict]:
    """Find market-wide shock days: >= min_assets breaching |z| > thresh.

    Nearby shock days (within merge_days) merge into one event dated at the
    max-shock day. Returns raw dicts; use make_events() to attach responses.
    """
    rets = close.pct_change()
    z = (rets - rets.rolling(252, min_periods=63).mean()) / rets.rolling(
        252, min_periods=63
    ).std()
    breadth = (z.abs() > z_thresh).sum(axis=1)
    shock_days = breadth[breadth >= min_assets].index
    if len(shock_days) == 0:
        return []
    # merge nearby days
    groups, cur = [], [shock_days[0]]
    for d in shock_days[1:]:
        if (d - cur[-1]).days <= merge_days:
            cur.append(d)
        else:
            groups.append(cur)
            cur = [d]
    groups.append(cur)
    events = []
    for g in groups:
        peak = max(g, key=lambda d: breadth.loc[d])
        events.append(
            {
                "date": peak,
                "label": f"price shock {peak.date()}",
                "event_type": "price_shock",
                "n_assets": int(breadth.loc[peak]),
                "confidence": min(0.9, 0.4 + 0.1 * breadth.loc[peak]),
                "source": "price_detector",
            }
        )
    return events


def _forward_response(
    neutral: pd.DataFrame, date: pd.Timestamp, horizon: int
) -> pd.Series:
    """Cumulative factor-neutral return over [date, date+horizon).

    The event day itself is INCLUDED: for a detected price shock, the
    shock-day move is the market's response, not pre-event information.
    """
    idx = neutral.index
    pos = idx.get_loc(date)
    if isinstance(pos, slice):
        pos = pos.start
    window = neutral.iloc[pos : pos + horizon]
    if window.empty:
        return pd.Series(np.nan, index=neutral.columns)
    return (1 + window.fillna(0)).prod() - 1


def make_events(
    raw_events: list[dict], neutral: pd.DataFrame, factors: pd.DataFrame
) -> list[EventRecord]:
    """Attach response vectors + factor state to raw event dicts."""
    recs = []
    for i, e in enumerate(raw_events):
        d = pd.Timestamp(e["date"])
        if d not in neutral.index:
            continue
        fstate = factors.loc[d] if d in factors.index else pd.Series(dtype=float)
        recs.append(
            EventRecord(
                event_id=f"EV-{d.strftime('%Y%m%d')}-{i:02d}",
                date=d,
                label=e.get("label", str(d.date())),
                event_type=e.get("event_type", "price_shock"),
                response_1d=_forward_response(neutral, d, 1),
                response_5d=_forward_response(neutral, d, 5),
                factor_state=fstate,
                confidence=float(e.get("confidence", 0.5)),
                source=e.get("source", "price_detector"),
            )
        )
    return recs


def build_event_matrix(
    events: list[EventRecord], assets: list[str], horizon: str = "5d"
) -> pd.DataFrame:
    """The central data structure: events (rows) x assets (columns).

    Values are FACTOR-NEUTRAL responses -- the noise-offset version of raw
    returns. NaNs (missing asset at event time) stay NaN: never zero-filled.
    """
    attr = "response_5d" if horizon == "5d" else "response_1d"
    rows = {}
    for e in events:
        r = getattr(e, attr).reindex(assets)
        rows[e.event_id] = r
    m = pd.DataFrame(rows).T
    m.index.name = "event_id"
    return m


def events_from_newsdb(
    db,
    close: pd.DataFrame,
    min_severity: float = 0.5,
    *,
    available_asof: datetime,
) -> list[dict]:
    """Local revision-aware as-of news; NOT witnessed provider first-known."""
    from data_loader import EventType

    if not isinstance(available_asof, datetime):
        raise ValueError("hidden news events require explicit aware as-of cutoff")
    cutoff = pd.Timestamp(available_asof)
    if pd.isna(cutoff) or cutoff.tzinfo is None:
        raise ValueError("hidden news events require explicit aware as-of cutoff")
    cutoff = cutoff.tz_convert("UTC")
    if (
        not isinstance(close, pd.DataFrame)
        or not isinstance(close.index, pd.DatetimeIndex)
        or close.index.hasnans
        or not close.index.is_unique
        or not close.index.is_monotonic_increasing
    ):
        raise ValueError("hidden news events require ordered source session dates")
    events = db.query(
        min_severity=min_severity, limit=2000, available_asof=cutoff.to_pydatetime()
    )
    idx = close.index
    # Aware instants are converted to NY session dates; naive price EOD
    # dates are only nominal session labels, not original market clocks.
    days = [
        (s.tz_convert("America/New_York").date() if idx.tz is not None else s.date())
        for s in idx
    ]
    raw = []
    for e in events:
        published = pd.Timestamp(e.published_at)
        first_seen = pd.Timestamp(e.fetched_at)
        if (
            pd.isna(published)
            or pd.isna(first_seen)
            or published.tzinfo is None
            or first_seen.tzinfo is None
            or published.tz_convert("UTC") > cutoff
            or first_seen.tz_convert("UTC") > cutoff
        ):
            raise ValueError("news revision not observed by historical as-of cutoff")
        next_idx = bisect_right(days, published.tz_convert("America/New_York").date())
        if next_idx >= len(idx):
            continue
        raw.append(
            {
                "date": idx[next_idx],
                "label": e.headline[:80],
                "event_type": (
                    e.event_type.value
                    if isinstance(e.event_type, EventType)
                    else str(e.event_type)
                ),
                "confidence": float(e.reliability),
                "source": "newsdb",
            }
        )
    return raw
