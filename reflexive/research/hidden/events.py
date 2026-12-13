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

from .event_car import ArithmeticResidualCAR, cumulative_arithmetic_event_residual
from .price_shock_source import validated_price_shock_returns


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
    # Explicit research-only additive CAR; never alias legacy response_1d/5d.
    typed_car_1d: ArithmeticResidualCAR | None = None
    typed_car_5d: ArithmeticResidualCAR | None = None
    # Optional upstream declaration, NOT a signed source or first-known
    # receipt. Keep synthetic EV-date-ordinal local event IDs unchanged.
    original_source_event_id: str | None = None

    @property
    def event_car_family(self) -> str | None:
        """Disallow a half-present/mixed-family typed event response."""
        if self.typed_car_1d is None and self.typed_car_5d is None:
            return None
        first, second = self.typed_car_1d, self.typed_car_5d
        if (not isinstance(first, ArithmeticResidualCAR)
                or not isinstance(second, ArithmeticResidualCAR)
                or first.response_schema != second.response_schema
                or first.horizon_source_sessions != 1
                or second.horizon_source_sessions != 5
                or first.event_session != self.date
                or second.event_session != self.date
                or not first.abnormal_return_sum.index.equals(
                    second.abnormal_return_sum.index)):
            raise ValueError("mixed or incomplete typed event CAR family")
        return first.response_schema


def detect_price_shocks(close: pd.DataFrame, z_thresh: float = 3.0,
                        min_assets: int = 3, merge_days: int = 2) -> list[dict]:
    """Find market-wide shock days: >= min_assets breaching |z| > thresh.

    Nearby shock days (within merge_days) merge into one event dated at the
    max-shock day. Returns raw dicts; use make_events() to attach responses.
    """
    rets = validated_price_shock_returns(
        close, z_thresh=z_thresh, min_assets=min_assets, merge_days=merge_days)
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
                       "confidence": float(min(0.9, 0.4 + 0.1 * int(breadth.loc[peak]))),
                       "source": "price_detector"})
    return events


def _forward_response(neutral: pd.DataFrame, date: pd.Timestamp,
                      horizon: int) -> pd.Series:
    """Cumulative factor-neutral return over [date, date+horizon).

    The event day itself is INCLUDED: for a detected price shock, the
    shock-day move is the market's response, not pre-event information.
    """
    if type(horizon) is not int or horizon not in (1, 5):
        raise ValueError("only explicitly modeled one/five observed-session responses")
    if (not isinstance(neutral, pd.DataFrame)
            or not isinstance(neutral.index, pd.DatetimeIndex)
            or not neutral.index.is_unique or not neutral.index.is_monotonic_increasing
            or not neutral.columns.is_unique
            or any(getattr(t, "kind", "") not in "iuf"
                   for t in neutral.dtypes)):
        raise ValueError("hidden response needs typed unique session/asset source")
    pos = neutral.index.get_indexer([pd.Timestamp(date)])[0]
    if pos < 0:
        raise ValueError("event absent from observed source sessions")
    window = neutral.iloc[pos: pos + horizon]
    if len(window) != horizon:
        # Do not relabel a partial 5d response as 5d or pretend an
        # unavailable value is exactly zero return.
        return pd.Series(np.nan, index=neutral.columns, dtype=float)
    values = window.to_numpy(dtype=float)
    known = np.isfinite(values).all(axis=0)
    # A 100% price decline is valid (r=-1), while smaller than -100%
    # is not a valid long-only realized percentage return.
    known &= (values >= -1).all(axis=0)
    answer = np.full(len(neutral.columns), np.nan, dtype=float)
    if known.any():
        with np.errstate(invalid="ignore", over="ignore"):
            product = np.prod(1 + values[:, known], axis=0) - 1
        answer[known] = np.where(np.isfinite(product), product, np.nan)
    return pd.Series(answer, index=neutral.columns, dtype=float)


def make_events(raw_events: list[dict], neutral: pd.DataFrame,
                factors: pd.DataFrame, *,
                attach_arithmetic_car: bool = False) -> list[EventRecord]:
    """Attach either legacy responses or explicit *research-only* CAR snapshots.

    The opt-in path intentionally leaves legacy response_1d/5d as NaN rather
    than populating them with incompatible statistics. Historical consumers
    must fail closed until they explicitly opt into the typed response family.
    """
    if type(attach_arithmetic_car) is not bool:
        raise ValueError("typed event CAR mode must be a literal bool")
    if attach_arithmetic_car and (
            type(raw_events) is not list or len(raw_events) > 10000
            or not isinstance(neutral, pd.DataFrame)
            or not isinstance(factors, pd.DataFrame)
            or not isinstance(neutral.index, pd.DatetimeIndex)
            or neutral.index.tz is None
            or not factors.index.equals(neutral.index)):
        raise ValueError("typed event CAR requires aligned aware observed source clocks")
    if attach_arithmetic_car:
        # Copy the *bounded* plain source-event envelope before any H1/H5
        # arithmetic. Later edits to the caller's event list or metadata
        # must not create an extra contributor or rewrite an admitted record.
        # A shallow copy suffices for the outer inventory and builtin scalar
        # fields; this is not an atomic external-source custody receipt.
        if any(type(e) is not dict or "date" not in e or len(e) > 32
               for e in raw_events):
            raise ValueError("typed CAR requires bounded plain source event dict with date")
        raw_events = [e.copy() for e in raw_events]
        # A local EV-date-ordinal key must not conceal a duplicate original
        # document when the caller supplies a source event identifier.
        # Scope identifiers by the claimed upstream source namespace; this
        # is only local data integrity, not source authenticity.
        seen_source_ids: set[tuple[str, str]] = set()
        for e in raw_events:
            if "source_event_id" not in e:
                continue  # explicitly unknown; never fabricate source truth
            source_id = e["source_event_id"]
            issuer = e.get("source", "price_detector")
            if (type(source_id) is not str or not source_id.strip()
                    or len(source_id) > 128
                    or type(issuer) is not str or not issuer.strip()):
                raise ValueError("invalid source_event_id or source identity")
            identity = (issuer, source_id)
            if identity in seen_source_ids:
                raise ValueError("duplicate original source_event_id")
            seen_source_ids.add(identity)
    recs = []
    for i, e in enumerate(raw_events):
        d = pd.Timestamp(e["date"])
        if d not in neutral.index:
            if attach_arithmetic_car:
                raise ValueError("typed event CAR requires observed event source session")
            continue
        fstate = factors.loc[d] if d in factors.index else \
            pd.Series(dtype=float)
        source = e.get("source", "price_detector")
        if "confidence" in e:
            confidence = e["confidence"]
        elif source == "price_detector":
            # Legacy local-shock heuristic only, never external evidence.
            confidence = 0.5
        else:
            raise ValueError("missing raw event confidence")
        if (type(confidence) not in (int, float)
                or not 0 <= confidence <= 1
                or not np.isfinite(confidence)):
            raise ValueError("invalid raw event confidence")
        if attach_arithmetic_car:
            # The existing compounded residual is NOT a CAR, so never create
            # legacy-looking numerical evidence in this new typed mode.
            car_1d = cumulative_arithmetic_event_residual(
                neutral, d, horizon_source_sessions=1)
            car_5d = cumulative_arithmetic_event_residual(
                neutral, d, horizon_source_sessions=5)
            legacy_1d = pd.Series(np.nan, index=neutral.columns, dtype=float)
            legacy_5d = pd.Series(np.nan, index=neutral.columns, dtype=float)
        else:
            car_1d = car_5d = None
            legacy_1d = _forward_response(neutral, d, 1)
            legacy_5d = _forward_response(neutral, d, 5)
        recs.append(EventRecord(
            event_id=f"EV-{d.strftime('%Y%m%d')}-{i:02d}",
            date=d, label=e.get("label", str(d.date())),
            event_type=e.get("event_type", "price_shock"),
            response_1d=legacy_1d,
            response_5d=legacy_5d,
            factor_state=fstate,
            confidence=float(confidence),
            source=source,
            typed_car_1d=car_1d,
            typed_car_5d=car_5d,
            original_source_event_id=(e.get("source_event_id")
                                      if attach_arithmetic_car else None)))
    return recs


def complete_response(e: EventRecord, assets: list[str],
                      horizon: str = "5d") -> bool:
    """Whether an event has every observed, finite requested response.

    This is a mathematical completeness check, NOT a vendor data receipt.
    """
    if horizon not in ("1d", "5d") or not assets or len(set(assets)) != len(assets):
        raise ValueError("hidden analog requires explicit one/five-day horizon and assets")
    response = e.response_5d if horizon == "5d" else e.response_1d
    if (not isinstance(response, pd.Series) or not response.index.is_unique
            or set(assets) - set(response.index)
            or getattr(response.dtype, "kind", "") not in "iuf"):
        return False
    return bool(np.isfinite(response.reindex(assets).to_numpy(dtype=float)).all())


def build_event_matrix(events: list[EventRecord], assets: list[str],
                       horizon: str = "5d") -> pd.DataFrame:
    """Ordered historical event x asset matrix without identity overwrite.

    Fail closed on ambiguous input identities. NaN response is explicitly
    missing evidence (checked independently by complete_response), not zero.
    Empty events produce a typed empty research table, never an invented row.
    This is local structural integrity, not source first-known attestation.
    """
    if horizon not in ("1d", "5d"):
        raise ValueError("unsupported unmodeled synthetic response horizon")
    if (type(assets) is not list or not 1 <= len(assets) <= 1000
            or any(type(a) is not str or not a.strip() for a in assets)
            or len(set(assets)) != len(assets)):
        raise ValueError("invalid hidden event matrix asset identity")
    if (type(events) is not list or len(events) > 10000
            or len(events) * len(assets) > 250000):
        raise ValueError("invalid hidden event matrix source budget")
    attr = "response_5d" if horizon == "5d" else "response_1d"
    seen: set[str] = set()
    # Validate the whole event-ID envelope before assembling rows so the
    # dict below cannot silently replace an earlier, distinct observation.
    for e in events:
        if (not isinstance(e, EventRecord)
                or type(e.event_id) is not str or not e.event_id.strip()
                or e.event_id in seen):
            raise ValueError("invalid or duplicate hidden event identity")
        seen.add(e.event_id)
    if not events:
        empty = pd.DataFrame(columns=assets, dtype=float)
        empty.index = pd.Index([], name="event_id", dtype="object")
        return empty
    rows = {}
    for e in events:
        response = getattr(e, attr)
        if (not isinstance(response, pd.Series)
                or not response.index.is_unique
                or any(type(a) is not str or not a.strip()
                       for a in response.index)):
            raise ValueError("invalid hidden event response identity")
        # A numeric-looking string or a Boolean is NOT a measured return.
        # Preserve observed NaN as unknown for #177 maturity validation,
        # but neither +/-Infinity nor coercion can enter a research matrix.
        if getattr(response.dtype, "kind", "") not in "iuf":
            raise ValueError("invalid hidden event response measurement")
        try:
            selected = response.reindex(assets).to_numpy(
                dtype=float, na_value=np.nan)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("invalid hidden event response measurement") from exc
        if np.isinf(selected).any():
            raise ValueError("invalid hidden event response measurement")
        rows[e.event_id] = pd.Series(selected, index=assets, dtype=float)
    m = pd.DataFrame(rows).T.reindex(columns=assets)
    m.index.name = "event_id"
    return m


def events_from_newsdb(
    db, close: pd.DataFrame, min_severity: float = 0.5,
    *, available_asof: datetime,
) -> list[dict]:
    """Local revision-aware as-of news; NOT witnessed provider first-known."""
    from data_loader import EventType

    if not isinstance(available_asof, datetime):
        raise TypeError("hidden news events require explicit aware as-of cutoff")
    cutoff = pd.Timestamp(available_asof)
    if cutoff.nanosecond:
        raise ValueError("hidden news as-of precision exceeds Python datetime microseconds")
    if pd.isna(cutoff) or cutoff.tzinfo is None:
        raise ValueError("hidden news events require explicit aware as-of cutoff")
    cutoff = cutoff.tz_convert("UTC")
    if (not isinstance(close, pd.DataFrame)
            or not isinstance(close.index, pd.DatetimeIndex)
            or close.index.tz is None or close.index.hasnans
            or not close.index.is_unique
            or not close.index.is_monotonic_increasing):
        raise ValueError("hidden news requires ordered aware source sessions")
    # A source row is a completed EOD observation, not an arbitrary
    # publication calendar date. Two intraday marks are not two sessions.
    source_utc = close.index.tz_convert("UTC")
    if not source_utc.normalize().is_unique:
        raise ValueError("hidden news requires one observed source session per UTC day")
    query_receipts = getattr(db, "query_with_receipts", None)
    if not callable(query_receipts):
        raise TypeError("hidden news requires original revision receipts")
    revisions = query_receipts(
        min_severity=min_severity, limit=2000,
        available_asof=cutoff.to_pydatetime())
    raw = []
    for version in revisions:
        if not isinstance(version, tuple) or len(version) != 2:
            raise ValueError("hidden news requires event and recorded revision receipt")
        e, recorded_at = version
        try:
            published = pd.Timestamp(e.published_at)
            first_seen = pd.Timestamp(e.fetched_at)
            recorded = pd.Timestamp(recorded_at)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("news revision has invalid availability receipt") from exc
        if (any(pd.isna(stamp) or stamp.tzinfo is None
                for stamp in (published, first_seen, recorded))):
            raise ValueError("news revision requires aware availability receipts")
        published, first_seen, recorded = (
            stamp.tz_convert("UTC") for stamp in (published, first_seen, recorded))
        if (not published <= first_seen <= recorded
                or any(stamp > cutoff for stamp in (published, first_seen, recorded))):
            raise ValueError("news revision not observed by historical as-of cutoff")
        first_known = max(published, first_seen, recorded)
        # Choose the first *completed* source bar strictly after first-known.
        # At an identical close timestamp, no independent quote/news ordering
        # receipt exists, so the next completed bar is the conservative bound.
        next_idx = int(source_utc.searchsorted(first_known, side="right"))
        if next_idx >= len(source_utc) or source_utc[next_idx] > cutoff:
            continue
        raw.append({
            "date": close.index[next_idx], "label": e.headline[:80],
            "event_type": (e.event_type.value
                           if isinstance(e.event_type, EventType)
                           else str(e.event_type)),
            "confidence": float(e.reliability), "source": "newsdb",
        })
    return raw
