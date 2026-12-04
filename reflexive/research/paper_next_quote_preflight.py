"""Research-only first-known post-acceptance quote eligibility preflight.

This is a pure source-clock validator, NOT an executable quote, fill simulator,
venue-calendar validator, broker authorization, or capital decision. Caller
provided receipts and calendar hashes have NO independent attestation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
from math import isfinite
import re

_ID = re.compile(r"[A-Za-z0-9_.:-]{1,128}\Z")
_SHA = re.compile(r"[0-9a-f]{64}\Z")


def _id(value: object, field: str) -> str:
    if type(value) is not str or not _ID.fullmatch(value) or value.casefold() == "cash":
        raise ValueError(f"invalid {field} identity")
    return value


def _sha(value: object, field: str) -> str:
    if type(value) is not str or not _SHA.fullmatch(value):
        raise ValueError(f"invalid {field} SHA256")
    return value


def _utc(value: object) -> datetime:
    if type(value) is not str:
        raise ValueError("quote source requires ISO-8601 offset-aware clock")
    try:
        clock = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("quote source requires ISO-8601 offset-aware clock") from exc
    if clock.tzinfo is None or clock.utcoffset() is None:
        raise ValueError("quote source requires ISO-8601 offset-aware clock")
    return clock.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class FirstKnownQuote:
    """One caller-asserted quote vintage; not an authenticated venue receipt."""

    security_id: str
    venue_id: str
    session_id: str
    calendar_sha256: str
    receipt_id: str
    revision_id: str
    observed_at: str
    source_published_at: str
    first_available_at: str
    bid: float
    ask: float
    market_open: bool
    halted: bool
    source_sha256: str

    def __post_init__(self) -> None:
        for field in ("security_id", "venue_id", "session_id", "receipt_id", "revision_id"):
            _id(getattr(self, field), field)
        _sha(self.calendar_sha256, "calendar")
        _sha(self.source_sha256, "source")
        if type(self.market_open) is not bool or type(self.halted) is not bool:
            raise ValueError("quote status must be literal booleans")
        for key in ("bid", "ask"):
            v = getattr(self, key)
            if type(v) not in (int, float) or abs(v) > 1e9 or not isfinite(v) or v <= 0:
                raise ValueError("quote bid/ask must be bounded positive finite numbers")
        if self.ask < self.bid:
            raise ValueError("crossed quote")
        observed, published, known = map(_utc, (
            self.observed_at, self.source_published_at, self.first_available_at))
        if not observed <= published <= known:
            raise ValueError("quote observed/published/first-known clock order invalid")


def plan_first_known_quote_candidates(
    quotes: list[FirstKnownQuote], *, security_id: str, venue_id: str,
    session_id: str, calendar_sha256: str, decision_asof: str, submitted_at: str,
    accepted_at: str, replay_asof: str, max_quote_age_seconds: int = 120,
) -> dict:
    """Choose one unambiguous *research* source candidate, never simulate fills.

    Only vintages first known by replay_asof enter the output/digest. Thus an
    appended future-known correction cannot rewrite an earlier as-of report.
    Identical first-known candidate times refuse cherry-picked venue quotes.
    """
    security_id = _id(security_id, "security")
    venue_id = _id(venue_id, "venue")
    session_id = _id(session_id, "session")
    calendar_sha256 = _sha(calendar_sha256, "calendar")
    if type(quotes) is not list or len(quotes) > 252:
        raise ValueError("quote input must be a bounded typed list")
    # Snapshot the caller's mutable list before validation. A frozen dataclass
    # can be altered after __post_init__ via object.__setattr__; do not trust
    # constructor-only source checks at the historical replay boundary.
    source_rows = tuple(quotes)
    if len(source_rows) > 252 or any(type(q) is not FirstKnownQuote for q in source_rows):
        raise ValueError("quote input must be a bounded typed list")
    checked_rows = [FirstKnownQuote(**asdict(q)) for q in source_rows]
    if type(max_quote_age_seconds) is not int or not 1 <= max_quote_age_seconds <= 86400:
        raise ValueError("invalid quote-age policy")
    decision, submitted, accepted, cutoff = map(_utc, (
        decision_asof, submitted_at, accepted_at, replay_asof))
    if not decision <= submitted <= accepted <= cutoff:
        raise ValueError("invalid decision/submission/acceptance/as-of order")
    seen: set[tuple[str, str]] = set()
    records: list[dict] = []
    for q in checked_rows:
        if (q.security_id != security_id or q.venue_id != venue_id
                or q.session_id != session_id
                or q.calendar_sha256 != calendar_sha256):
            raise ValueError("quote security, venue, session or calendar fingerprint mismatch")
        # A later-known duplicate of a previously known receipt must not
        # retroactively poison the earlier as-of view. Validate the entire
        # source snapshot first, but enforce uniqueness only among receipts
        # actually known at this cutoff. As soon as both are known, fail closed.
        obs, pub, known = map(_utc, (q.observed_at, q.source_published_at,
                                    q.first_available_at))
        if known > cutoff:
            continue  # A future-known correction has no place in this as-of view.
        receipt_key = (q.receipt_id, q.revision_id)
        if receipt_key in seen:
            raise ValueError("duplicate quote receipt revision")
        seen.add(receipt_key)
        age_us = (known - obs) // timedelta(microseconds=1)
        if obs <= accepted:
            status = "not_post_acceptance"
        elif not q.market_open or q.halted:
            status = "venue_closed_or_halted"
        elif age_us > max_quote_age_seconds * 1_000_000:
            status = "stale_first_known_quote"
        else:
            status = "eligible_research_source_only"
        records.append({
            "receipt_id": q.receipt_id, "revision_id": q.revision_id,
            "session_id": q.session_id,
            "source_sha256": q.source_sha256,
            "observed_at": obs.isoformat(),
            "source_published_at": pub.isoformat(),
            "first_available_at": known.isoformat(),
            "bid": q.bid, "ask": q.ask,
            "market_open": q.market_open, "halted": q.halted,
            "status": status,
        })
    records.sort(key=lambda v: (v["first_available_at"], v["receipt_id"], v["revision_id"]))
    candidates = [r for r in records if r["status"] == "eligible_research_source_only"]
    if not candidates:
        verdict = "INCONCLUSIVE_NO_ELIGIBLE_QUOTE"
        chosen = None
    elif len(candidates) > 1 and candidates[0]["first_available_at"] == candidates[1]["first_available_at"]:
        verdict = "AMBIGUOUS_NO_FILL"
        chosen = None
    else:
        verdict = "RESEARCH_SOURCE_CANDIDATE_NO_FILL"
        chosen = {"receipt_id": candidates[0]["receipt_id"],
                  "revision_id": candidates[0]["revision_id"],
                  "first_available_at": candidates[0]["first_available_at"]}
    report = {
        "schema": "rfa/first-known-quote-preflight/1",
        "verdict": verdict,
        "security_id": security_id, "venue_id": venue_id,
        "session_id": session_id, "calendar_sha256": calendar_sha256,
        "decision_asof": decision.isoformat(),
        "submitted_at": submitted.isoformat(),
        "accepted_at": accepted.isoformat(),
        "replay_asof": cutoff.isoformat(),
        "max_quote_age_seconds": max_quote_age_seconds,
        "known_quote_vintages": records,
        "first_candidate": chosen,
        "venue_calendar_original_source_attested": False,
        "quote_first_known_original_source_attested": False,
        "order_ack_original_broker_attested": False,
        "quote_executable_at_venue_verified": False,
        "actual_fill_attested": False,
        "paper_orders_executed": False,
        "tradable_execution_timing_verified": False,
        "broker_execution_allowed": False,
        "new_risk_authorized": False,
        "promotion_authorized": False,
    }
    report["report_sha256"] = sha256(json.dumps(
        report, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()
    return report
