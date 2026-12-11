"""Causal, research-only observed-bar windows for later multi-bar paper replay.

This does NOT generate fills, submit orders, certify exchange-session coverage,
or replace the existing canonical cash/inventory paper ledger. Every source
clock is caller-asserted; authentic bar and quote receipts remain independent.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from hashlib import sha256
from math import isfinite

from reflexive.research._clock_precision import require_microsecond_clock

_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")


def _clock(value: str) -> datetime:
    if type(value) is not str:
        raise ValueError("paper source requires typed aware clock")
    if re.search(r"[.,][0-9]{7,}", value):
        raise ValueError("clock precision exceeds supported microseconds")
    require_microsecond_clock(value)
    try:
        result = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("paper source requires typed aware clock") from exc
    if result.tzinfo is None:
        raise ValueError("paper source requires typed aware clock")
    return result.astimezone(UTC)


def _numeric(value: float, name: str, *, allow_zero: bool = False) -> None:
    if type(value) not in (int, float):
        raise ValueError(f"paper source {name} must be typed finite numeric")
    # Bound integer magnitude *before* calling math.isfinite; converting a
    # gigantic Python int to double can itself raise OverflowError.
    ceiling = 1e15 if name == "volume" else (10 if name == "volatility" else 1e9)
    if (abs(value) > ceiling or not isfinite(value)
            or (value < 0 if allow_zero else value <= 0)):
        raise ValueError(f"paper source {name} must be typed finite numeric")


@dataclass(frozen=True, slots=True)
class ModeledBarReceipt:
    """One candidate source bar, with both market timestamps and local receipt clocks.

    These are not authenticated by an exchange or broker; the name denotes a
    caller-supplied local research record, not a signed original-source receipt.
    """

    symbol: str
    source_id: str
    start_at: str
    end_at: str
    first_available_at: str
    quote_at: str
    quote_first_available_at: str
    halted: bool
    bid: float
    ask: float
    volume: float
    volatility: float

    def __post_init__(self) -> None:
        if (type(self.symbol) is not str or not _ID.fullmatch(self.symbol)
                or self.symbol.casefold() == "cash"
                or type(self.source_id) is not str
                or not _ID.fullmatch(self.source_id)):
            raise ValueError("paper source requires exact security/bar identity")
        if type(self.halted) is not bool:
            raise ValueError("paper source halt flag must be literal bool")
        for name in ("bid", "ask", "volume"):
            _numeric(getattr(self, name), name)
        _numeric(self.volatility, "volatility", allow_zero=True)
        if self.ask < self.bid:
            raise ValueError("paper source crossed bid/ask book")
        q, qknown, start, end, known = (
            _clock(v) for v in (
                self.quote_at, self.quote_first_available_at,
                self.start_at, self.end_at, self.first_available_at,
            ))
        if not q <= qknown < start < end <= known:
            raise ValueError("paper source bar/quote availability out of order")


def plan_causal_bar_windows(
    bars: list[ModeledBarReceipt], *, symbol: str,
    submitted_at: str, decision_asof: str, replay_asof: str,
    cancellation_at: str | None = None,
    cancellation_requested_at: str | None = None,
    max_quote_age_seconds: int = 120,
) -> dict:
    """Fail-closed SOURCE schedule, not a fill/authorization or venue calendar.

    A bar's completed data must have been locally known before the *next* bar
    starts. Otherwise a later-bar response to an earlier fill cannot be
    deterministically replayed. A cancellation blocks bars whose result was
    not yet known, even if their quoted market interval has already ended.
    """
    if (type(bars) is not list or not 1 <= len(bars) <= 252
            or any(type(b) is not ModeledBarReceipt for b in bars)
            or type(symbol) is not str or not _ID.fullmatch(symbol)
            or symbol.casefold() == "cash"
            or type(max_quote_age_seconds) is not int
            or not 1 <= max_quote_age_seconds <= 86400):
        raise ValueError("invalid bounded paper source-bar schedule")
    # Frozen dataclasses can be changed after construction via object.__setattr__.
    # Rebuild each bounded source receipt once at replay ingress and use only
    # these validated snapshots for clocks, status, prices and digest fields.
    # A successful snapshot is NOT an authenticated vendor/bar receipt.
    checked_bars = tuple(ModeledBarReceipt(**asdict(b)) for b in bars)
    if not 1 <= len(checked_bars) <= 252:
        raise ValueError("invalid bounded paper source-bar schedule")
    decision, submitted, cutoff = (_clock(x) for x in (
        decision_asof, submitted_at, replay_asof))
    if not decision <= submitted <= cutoff:
        raise ValueError("paper source decision/submission/replay clock order invalid")
    cancellation = None if cancellation_at is None else _clock(cancellation_at)
    if cancellation is not None and not submitted < cancellation <= cutoff:
        raise ValueError("paper cancel clock must follow submission before replay cutoff")
    # A cancel request does not prove cancellation has taken effect.
    # Legacy cancellation_at is the modeled *effective* cancel instant.
    # Do not censor potential candidate bars solely on a pending request.
    if cancellation_requested_at is not None:
        request = _clock(cancellation_requested_at)
        if cancellation is None:
            raise ValueError("cancel request requires modeled effective cancel ack")
        if not submitted < request <= cancellation:
            raise ValueError("cancel request/ack clock order is invalid")
    else:
        request = None
    seen: set[str] = set()
    previous_end = None
    previous_known = None
    windows: list[dict] = []
    for b in checked_bars:
        if b.symbol != symbol:
            raise ValueError("paper source bar symbol is not the submitted security")
        if b.source_id in seen:
            raise ValueError("duplicate source bar identity")
        seen.add(b.source_id)
        start = _clock(b.start_at)
        end = _clock(b.end_at)
        known = _clock(b.first_available_at)
        quote = _clock(b.quote_at)
        quote_known = _clock(b.quote_first_available_at)
        if start <= submitted:
            raise ValueError("paper source cannot use pre-submission bar")
        if known > cutoff:
            raise ValueError("paper source future bar/receipt exceeds replay cutoff")
        if previous_end is not None:
            if start < previous_end:
                raise ValueError("paper source bars overlap or unordered")
            if start <= previous_known:
                raise ValueError("previous paper receipt not known before next source bar")
        # The existing paper event ledger checks quote age at the modeled
        # fill event, not merely the bar opening. A long bar must not be a
        # plausible candidate if the quote is already stale at its close.
        if not 0 < (end - quote).total_seconds() <= max_quote_age_seconds:
            raise ValueError("paper source quote outside declared source-age bound")
        if not quote <= quote_known < start:
            raise ValueError("paper source quote not first-known before bar")
        previous_end, previous_known = end, known
        if cancellation is not None and known >= cancellation:
            status = "canceled_before_receipt"
        elif b.halted:
            status = "halted_no_fill"
        else:
            status = "candidate_research_only"
        windows.append({
            "source_id": b.source_id,
            "status": status,
            "start_at": start.isoformat(),
            "end_at": end.isoformat(),
            "source_first_available_at": known.isoformat(),
            "quote_at": quote.isoformat(),
            "quote_first_available_at": quote_known.isoformat(),
            "bid": b.bid, "ask": b.ask,
            "volume": b.volume, "volatility": b.volatility,
            "halted": b.halted,
        })
    body = {
        "schema": "rfa/paper-causal-bar-source-windows/1",
        "source_bar_count": len(checked_bars),
        "instrument": symbol,
        "decision_asof": decision.isoformat(),
        "submitted_at": submitted.isoformat(),
        "replay_asof": cutoff.isoformat(),
        # Bind the source freshness policy to every deterministic replay digest.
        # Identical bar windows admitted under weaker/stricter quote clocks
        # are not interchangeable evidence for a historical research run.
        "max_quote_age_seconds": max_quote_age_seconds,
        "cancellation_at": None if cancellation is None else cancellation.isoformat(),
        "cancellation_requested_at": None if request is None else request.isoformat(),
        "bar_windows": windows,
        "candidate_bar_ids": [x["source_id"] for x in windows
                              if x["status"] == "candidate_research_only"],
        "source_vendor_attested": False,
        "original_source_first_known_attested": False,
        "quote_source_attested": False,
        "venue_calendar_attested": False,
        "modeled_fill_executed": False,
        "modeled_cancel_ack_source_attested": False,
        "broker_execution_allowed": False,
        "order_submission_authorized": False,
    }
    body["report_sha256"] = sha256(json.dumps(
        body, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode("utf-8")).hexdigest()
    return body
