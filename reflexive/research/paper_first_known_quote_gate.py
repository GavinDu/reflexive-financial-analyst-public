"""Research-only first-known post-decision quote eligibility; NEVER a fill engine.

This checks caller-declared source observations, not original vendor custody,
venue calendars, executable depth, queue, fees, settlement or broker receipts.
Retrospective OHLC/volume is intentionally not accepted as an execution input.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
import json
from math import isfinite
import re

_ID = re.compile(r"[A-Za-z0-9_.:-]{1,128}\Z")
_DIGEST = re.compile(r"[a-f0-9]{64}\Z")
_AWARE = re.compile(
    r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:[.,]\d{1,6})?(?:Z|[+-]\d\d:\d\d)\Z"
)
_MAX_QUOTES = 4096


def _instant(value: object, field: str) -> datetime:
    if type(value) is not str or not _AWARE.fullmatch(value):
        raise ValueError(f"{field} must be an aware, microsecond-or-coarser ISO timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} contains an invalid timestamp") from exc
    if parsed.utcoffset() is None:
        raise ValueError(f"{field} must have an explicit UTC offset")
    return parsed.astimezone(UTC)


def _id(value: object, name: str) -> None:
    if type(value) is not str or not _ID.fullmatch(value):
        raise ValueError(f"{name} requires an exact bounded source identity")


def _digest(value: object, name: str) -> None:
    if type(value) is not str or not _DIGEST.fullmatch(value):
        raise ValueError(f"{name} requires a literal lowercase SHA256")


def _positive_number(value: object, name: str) -> None:
    if (type(value) not in (int, float) or abs(value) > 1e12
            or not isfinite(value) or value <= 0):
        raise ValueError(f"{name} must be a bounded finite positive number")


@dataclass(frozen=True, slots=True)
class FirstKnownQuote:
    """Caller-asserted quote receipt; venue or source authority NOT attested."""

    instrument: str
    venue: str
    session_id: str
    source_id: str
    source_sha256: str
    observed_at: str
    first_known_at: str
    bid: float
    ask: float
    bid_size: float
    ask_size: float
    venue_open: bool
    firm: bool

    def __post_init__(self) -> None:
        for field in ("instrument", "venue", "session_id", "source_id"):
            _id(getattr(self, field), field)
        _digest(self.source_sha256, "source_sha256")
        if type(self.venue_open) is not bool or type(self.firm) is not bool:
            raise ValueError("venue_open/firm must be literal boolean source assertions")
        for field in ("bid", "ask", "bid_size", "ask_size"):
            _positive_number(getattr(self, field), field)
        if self.bid > self.ask:
            raise ValueError("crossed quote cannot be claimed actionable")
        if _instant(self.first_known_at, "first_known_at") < _instant(
            self.observed_at, "observed_at"
        ):
            raise ValueError("quote cannot be known before source observation")


def select_first_known_quote(
    *, quotes: list[FirstKnownQuote], instrument: str, venue: str,
    session_id: str, source_calendar_sha256: str, decision_asof: str,
    submitted_at: str, replay_asof: str,
) -> dict:
    """Choose earliest observed AND first-known post-order quote, never a fill.

    Quotes not first-known by replay_asof are invisible and do not contribute
    to this as-of report digest. A halt, unfirm quote or a same-time source tie
    cannot be skipped for a more favorable subsequent quote.
    """
    if (type(quotes) is not list or len(quotes) > _MAX_QUOTES
            or any(type(q) is not FirstKnownQuote for q in quotes)):
        raise ValueError("quotes must be a bounded list of exact source receipts")
    for name, value in (("instrument", instrument), ("venue", venue),
                        ("session_id", session_id)):
        _id(value, name)
    _digest(source_calendar_sha256, "source_calendar_sha256")
    decision = _instant(decision_asof, "decision_asof")
    submission = _instant(submitted_at, "submitted_at")
    cutoff = _instant(replay_asof, "replay_asof")
    if not decision <= submission <= cutoff:
        raise ValueError("decision/submission/replay chronology invalid")

    eligible = []
    source_ids: set[str] = set()
    for q in quotes:
        known = _instant(q.first_known_at, "first_known_at")
        if known > cutoff:
            continue  # Not known at this as-of instant: NEVER enter report hash.
        if (q.instrument != instrument or q.venue != venue
                or q.session_id != session_id):
            raise ValueError("known source quote has incompatible security/venue/session")
        if q.source_id in source_ids:
            raise ValueError("duplicate first-known source quote ID")
        source_ids.add(q.source_id)
        observed = _instant(q.observed_at, "observed_at")
        if observed <= submission or known <= submission:
            continue  # Cannot backdate an otherwise favorable pre-order quote.
        eligible.append((known, observed, q))

    eligible.sort(key=lambda item: (item[0], item[1], item[2].source_id))
    selected = None
    status = "no_fill_no_post_order_quote"
    if eligible:
        earliest = eligible[0]
        # Multiple independent same-instant arrivals have no trusted order.
        if len(eligible) > 1 and eligible[1][0] == earliest[0]:
            status = "inconclusive_same_instant_sources"
        elif not earliest[2].venue_open:
            status = "no_fill_venue_closed_or_halted"
        elif not earliest[2].firm:
            status = "inconclusive_nonfirm_quote"
        else:
            status = "first_known_quote_admissible_research_only"
            q = earliest[2]
            selected = {
                "source_id": q.source_id,
                "source_sha256": q.source_sha256,
                "observed_at": earliest[1].isoformat(),
                "first_known_at": earliest[0].isoformat(),
                "bid": q.bid, "ask": q.ask,
                "bid_size": q.bid_size, "ask_size": q.ask_size,
            }
    body = {
        "schema": "rfa/first-known-post-order-quote-selection/1",
        "status": status,
        "instrument": instrument, "venue": venue, "session_id": session_id,
        "source_calendar_sha256": source_calendar_sha256,
        "decision_asof": decision.isoformat(),
        "submitted_at": submission.isoformat(),
        "replay_asof": cutoff.isoformat(),
        "selected_quote": selected,
        "original_source_first_known_attested": False,
        "venue_session_attested": False,
        "broker_ack_or_fill_attested": False,
        "bar_end_fills_are_causal": False,
        "tradable_execution_timing_verified": False,
        "execution_performed": False,
        "fees_and_slippage_applied": False,
        "broker_execution_allowed": False,
        "promotion_authorized": False,
    }
    body["report_sha256"] = sha256(json.dumps(
        body, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")).hexdigest()
    return body
