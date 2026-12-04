"""Event library: the Event x Asset response matrix.

An event is a VECTOR, not a label: factor-neutral cross-asset responses at
multiple horizons plus the latent factor state at event time. Events come
from three sources: price-shock detection, the news DB, and hand-labeled
case studies.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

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
    """Cumulative factor-neutral return over [date, date+horizon).

    The event day itself is INCLUDED: for a detected price shock, the
    shock-day move is the market's response, not pre-event information.
    """
    idx = neutral.index
    pos = idx.get_loc(date)
    if isinstance(pos, slice):
        pos = pos.start
    window = neutral.iloc[pos: pos + horizon]
    if window.empty:
        return pd.Series(np.nan, index=neutral.columns)
    return (1 + window.fillna(0)).prod() - 1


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
    db, close: pd.DataFrame, min_severity: float = 0.5,
    *, available_asof: datetime, venue_calendar=None,
    observed_bars=None, reference_asset: str | None = None,
) -> list[dict]:
    """Map locally witnessed news *revisions* to future venue EOD bars.

    No timestamp derived from a headline or publication day can substitute
    for the actual first-known revision receipt. Source bars and venue
    calendars here are local declared evidence, NOT independent original
    publisher/broker attestation or a claim of executable fills.
    """
    from data_loader import EventType, NewsEvent
    from data_loader.market_calendar import (
        ObservedClose, VenueCalendar, validate_observed_eod_panel,
    )

    if (not isinstance(available_asof, datetime)
            or available_asof.tzinfo is None
            or pd.isna(pd.Timestamp(available_asof))):
        raise ValueError("hidden news events require explicit aware as-of cutoff")
    cutoff = pd.Timestamp(available_asof).tz_convert("UTC")
    if (not isinstance(close, pd.DataFrame) or close.empty
            or not isinstance(close.index, pd.DatetimeIndex)
            or close.index.tz is None or close.index.hasnans
            or not close.index.is_unique
            or not close.index.is_monotonic_increasing
            or not close.columns.is_unique):
        raise ValueError("hidden news needs complete aware ordered source sessions")
    if (not isinstance(venue_calendar, VenueCalendar)
            or not isinstance(observed_bars, (tuple, list))
            or not isinstance(reference_asset, str)
            or reference_asset not in close.columns):
        raise ValueError("historical news event requires versioned venue and source receipts")
    if (type(min_severity) not in (int, float)
            or not np.isfinite(min_severity)
            or not 0 <= min_severity <= 1):
        raise ValueError("invalid historical news severity filter")
    # Direct API callers are held to the same complete price/calendar
    # receipt checks as the walk-forward model. Ignore future sessions
    # supplied in a longer archive, but never silently drop missing rows
    # from the actual historical price panel.
    needed = set()
    for asset in close.columns:
        venue = venue_calendar.venue_for(asset)
        if venue == "CRYPTO_UTC":
            raise ValueError("mixed 24/7 and exchange news clocks are unmodeled")
        zone = venue_calendar._venue_zones[venue]
        needed.update(
            (asset, stamp.tz_convert(zone).date().isoformat())
            for stamp in close.index
        )
    source_rows = [
        bar for bar in observed_bars
        if isinstance(bar, ObservedClose)
        and (bar.instrument, bar.session_date) in needed
    ]
    source_cutoffs = validate_observed_eod_panel(
        close, venue_calendar, source_rows,
    )
    if any(stamp > cutoff for stamp in source_cutoffs.values()):
        raise ValueError("source bar not available by historical news decision")
    if not callable(getattr(db, "query_with_receipts", None)):
        raise ValueError("historical news requires verified revision receipts")

    revisions = db.query_with_receipts(
        min_severity=min_severity, limit=2000,
        available_asof=cutoff.to_pydatetime(),
    )
    if not isinstance(revisions, list):
        raise ValueError("news revision view must be a list")
    raw = []
    idx = close.index.tz_convert("UTC")
    for item in revisions:
        if not isinstance(item, tuple) or len(item) != 2:
            raise ValueError("news evidence requires event and revision receipt")
        event, recorded_at = item
        if not isinstance(event, NewsEvent):
            raise ValueError("historical event has no typed news revision")
        # A typed Pydantic instance can be forged with model_copy(update=...).
        # Revalidate native fields before treating severity/reliability or
        # source timestamps as historical evidence; JSON serialization
        # would otherwise coerce a boolean reliability to a plausible 1.0.
        event = NewsEvent.model_validate(event.model_dump(mode="python"))
        stamps = []
        for stamp in (event.published_at, event.fetched_at, recorded_at):
            if (not isinstance(stamp, datetime) or stamp.tzinfo is None
                    or pd.isna(pd.Timestamp(stamp))):
                raise ValueError("news revision contains missing/naive source clock")
            stamps.append(pd.Timestamp(stamp).tz_convert("UTC"))
        published, fetched, recorded = stamps
        if (published > fetched or fetched > recorded
                or recorded > cutoff):
            raise ValueError("news revision not observed by historical as-of cutoff")
        first_known = max(stamps)
        # No full future session is observable after a last-source-bar
        # decision. Skip immature outcomes rather than backdating a price.
        if first_known >= idx[-1]:
            continue
        candidate = None
        for asset in close.columns:
            _, next_close = venue_calendar.next_scheduled_close(
                asset, first_known.to_pydatetime())
            candidate_close = pd.Timestamp(next_close).tz_convert("UTC")
            if candidate is None:
                candidate = candidate_close
            elif candidate != candidate_close:
                raise ValueError("cross-venue news event sessions do not align")
        if candidate > idx[-1]:
            continue
        if candidate not in idx:
            raise ValueError("missing first actionable venue source session")
        # A daily bar must actually have been witnessed; calendar-only
        # schedules or a future quote do not provide a price observation.
        ref = venue_calendar.next_observed_close(
            reference_asset, first_known.to_pydatetime(),
            source_rows, asof=cutoff.to_pydatetime())
        if pd.Timestamp(ref.observed_at).tz_convert("UTC") != candidate:
            raise ValueError("first actionable source-bar clock mismatch")
        if source_cutoffs[close.index[idx.get_loc(candidate)]] > cutoff:
            continue
        raw.append({
            "date": close.index[idx.get_loc(candidate)],
            "label": event.headline[:80],
            "event_type": (event.event_type.value
                           if isinstance(event.event_type, EventType)
                           else str(event.event_type)),
            "confidence": float(event.reliability), "source": "newsdb",
            "event_clock_schema": "rfa/hidden-news-first-known/1",
            "first_known_at": first_known.isoformat(),
            "revision_recorded_at": recorded.isoformat(),
            "source_venue_calendar_sha256": venue_calendar.source_sha256,
            "original_publisher_receipt_attested": False,
        })
    return raw
