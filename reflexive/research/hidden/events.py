"""Event library: the Event x Asset response matrix.

An event is a VECTOR, not a label: factor-neutral cross-asset responses at
multiple horizons plus the latent factor state at event time. Events come
from three sources: price-shock detection, the news DB, and hand-labeled
case studies.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class EventRecord:
    event_id: str
    date: pd.Timestamp            # event date (trading day)
    label: str
    event_type: str               # newsdb EventType value, "price_shock", "labeled"
    response_1d: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    response_5d: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    factor_state: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    confidence: float = 0.5
    source: str = "price_detector"


def detect_price_shocks(close: pd.DataFrame, z_thresh: float = 3.0,
                        min_assets: int = 3, merge_days: int = 2) -> list[dict]:
    """Find market-wide shock days: >= min_assets breaching |z| > thresh.

    Nearby shock days (within merge_days) merge into one event dated at the
    max-shock day. Returns raw dicts; use make_events() to attach responses.
    """
    rets = close.pct_change()
    z = (rets - rets.rolling(252, min_periods=63).mean()) / \
        rets.rolling(252, min_periods=63).std()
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
        events.append({"date": peak, "label": f"price shock {peak.date()}",
                       "event_type": "price_shock",
                       "n_assets": int(breadth.loc[peak]),
                       "confidence": min(0.9, 0.4 + 0.1 * breadth.loc[peak]),
                       "source": "price_detector"})
    return events


def _forward_response(neutral: pd.DataFrame, date: pd.Timestamp,
                      horizon: int) -> pd.Series:
    """Complete horizon-session factor-neutral event response.

    The event-day return is INCLUDED; five sessions require five actual
    observed return rows. A missing constituent observation is UNKNOWN,
    not a zero-return asset. Do not transform a truncated or nonfinite
    response into a deceptively complete historical training label.
    """
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError("event response horizon must be a positive integer")
    idx = neutral.index
    if not idx.is_unique or not idx.is_monotonic_increasing:
        raise ValueError("event response dates must be unique and ordered")
    pos = idx.get_loc(date)
    if not isinstance(pos, (int, np.integer)):
        raise TypeError("event date must identify one session")
    window = neutral.iloc[pos:pos + horizon]
    if len(window) != horizon:
        return pd.Series(np.nan, index=neutral.columns, dtype=float)
    # Pandas' default .prod() skips missing values and, even with min_count,
    # a missing factor-neutral return can otherwise masquerade as 0%.
    with np.errstate(over="ignore", invalid="ignore"):
        response = (1 + window).prod(axis=0, min_count=horizon) - 1
    valid = pd.Series(np.isfinite(window.to_numpy(dtype=float)).all(axis=0),
                      index=neutral.columns)
    return response.where(valid & np.isfinite(response), np.nan)


def make_events(raw_events: list[dict], neutral: pd.DataFrame,
                factors: pd.DataFrame) -> list[EventRecord]:
    """Attach response vectors + factor state to raw event dicts."""
    recs = []
    for i, e in enumerate(raw_events):
        d = pd.Timestamp(e["date"])
        if d not in neutral.index:
            continue
        fstate = factors.loc[d] if d in factors.index else \
            pd.Series(dtype=float)
        recs.append(EventRecord(
            event_id=f"EV-{d.strftime('%Y%m%d')}-{i:02d}",
            date=d, label=e.get("label", str(d.date())),
            event_type=e.get("event_type", "price_shock"),
            response_1d=_forward_response(neutral, d, 1),
            response_5d=_forward_response(neutral, d, 5),
            factor_state=fstate,
            confidence=float(e.get("confidence", 0.5)),
            source=e.get("source", "price_detector")))
    return recs


def build_event_matrix(events: list[EventRecord], assets: list[str],
                       horizon: str = "5d") -> pd.DataFrame:
    """The central data structure: events (rows) x assets (columns).

    Only 1d/5d event-inclusive responses are defined. An unsupported 21d
    input must NEVER silently be relabeled as a 1d market outcome.
    Missing returns remain NaN, not observed zero-return responses.
    """
    if horizon not in ("1d", "5d"):
        raise ValueError("unimplemented event response horizon")
    attr = "response_5d" if horizon == "5d" else "response_1d"
    rows = {}
    for e in events:
        r = getattr(e, attr).reindex(assets)
        rows[e.event_id] = r
    m = pd.DataFrame(rows).T
    m.index.name = "event_id"
    return m


def events_from_newsdb(db, close: pd.DataFrame,
                       min_severity: float = 0.5) -> list[dict]:
    """News DB rows -> raw event dicts (response vectors attached later).

    Each qualifying news event is dated at the next trading day after
    publication (news breaks -> market responds the next session).
    """
    from data_loader import EventType
    if close.empty:
        return []
    # Research is on daily exchange-close bars. Midnight-naive dates label
    # a US equity session, not a valid instantaneous information cutoff.
    # Use that session's 16:00 New York close as a conservative cutoff.
    # Early closes / 24x7 instruments still require a versioned calendar.
    asof = pd.Timestamp(close.index[-1])
    if asof.tzinfo is None:
        if asof != asof.normalize():
            raise ValueError("intraday news replay needs timezone-aware closes")
        asof = asof.tz_localize("America/New_York") + pd.Timedelta(hours=16)
    evs = db.query_with_receipts(min_severity=min_severity, limit=2000,
                                 available_asof=asof.to_pydatetime())
    idx = close.index
    raw = []
    for e, recorded in evs:
        pub = pd.Timestamp(e.published_at)
        learned = max(pd.Timestamp(e.fetched_at), pd.Timestamp(recorded))
        # Market indexes are timezone-naive session dates. Interpret the
        # publication instant in New York time before selecting the next
        # trading session (UTC midnight can shift an after-hours story by a day).
        if pub.tzinfo is not None:
            pub = pub.tz_convert("America/New_York").tz_localize(None)
        nxt = idx[idx > pub.normalize()]
        if len(nxt) == 0:
            continue
        # This historical research adapter models US equity *next-session*
        # reaction. Evidence must exist by that session's 09:30 NY open;
        # a later imported/revised headline cannot be re-dated as a
        # tradable event at the prior session. Source-verified venue
        # calendars are still required before production use.
        putative_open = (pd.Timestamp(nxt[0])
                         .tz_localize("America/New_York")
                         + pd.Timedelta(hours=9, minutes=30))
        if learned > putative_open:
            continue
        raw.append({"date": nxt[0],
                    "label": e.headline[:80],
                    "event_type": e.event_type.value
                    if isinstance(e.event_type, EventType) else str(e.event_type),
                    "confidence": float(e.reliability),
                    "source": "newsdb"})
    return raw
