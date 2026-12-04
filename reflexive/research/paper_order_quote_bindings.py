"""Bind a caller-asserted modeled order ACK to first-known quote preflight.

Offline research-only chronology and content fingerprint. The source and
order hashes are caller-provided, not signatures or authenticated broker logs.
No fill, order routing, capital permission, or native engine use occurs here.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import isfinite

from reflexive.research.paper_event_ledger import PaperOrder, order_plan_sha256
from reflexive.research.paper_next_quote_preflight import (
    FirstKnownQuote, _id, _sha, _utc, plan_first_known_quote_candidates,
)


def _positive(value: object, key: str) -> float:
    # Reject bool, decimal strings, arbitrary coerced numeric values, and
    # huge integers *before* float conversion. The underlying paper engine
    # also caps both order quantity and limit at 1e9.
    if (type(value) not in (float, int) or abs(value) > 1e9
            or not isfinite(value) or value <= 0):
        raise ValueError(f"invalid modeled order {key}")
    return float(value)


@dataclass(frozen=True, slots=True)
class ModeledAcceptanceReceipt:
    """One locally asserted order/acceptance receipt, NOT a real broker ACK."""

    order_id: str
    security_id: str
    venue_id: str
    session_id: str
    calendar_sha256: str
    side: str
    quantity: float
    limit_price: float
    order_plan_sha256: str
    acceptance_receipt_id: str
    acceptance_source_sha256: str
    submitted_at: str
    accepted_at: str
    acceptance_first_available_at: str

    def __post_init__(self) -> None:
        for field in ("order_id", "security_id", "venue_id", "session_id",
                      "acceptance_receipt_id"):
            _id(getattr(self, field), field)
        for field in ("calendar_sha256", "order_plan_sha256",
                      "acceptance_source_sha256"):
            _sha(getattr(self, field), field)
        if self.side not in ("BUY", "SELL") or type(self.side) is not str:
            raise ValueError("modeled order side must be literal BUY or SELL")
        _positive(self.quantity, "quantity")
        _positive(self.limit_price, "limit_price")
        submitted, accepted, known = map(_utc, (
            self.submitted_at, self.accepted_at,
            self.acceptance_first_available_at))
        if not submitted < accepted <= known:
            raise ValueError("modeled acceptance must occur after submission and before receipt")


def plan_order_bound_quote_candidates(
    *, order: PaperOrder, acceptance: ModeledAcceptanceReceipt,
    quotes: list[FirstKnownQuote],
    decision_asof: str, replay_asof: str, max_quote_age_seconds: int = 120,
) -> dict:
    """Pure adapter: require source-known acceptance before quote observation.

    Actual venue ACK timestamp can predate local availability. For this
    *conservative source-known* report, a quote first observed in that gap is
    not eligible even if a real order may have been live and filled then.
    Thus this guard can only be interpreted as a lower-evidence research
    candidate filter; it deliberately cannot prove actual executable fills.
    """
    if type(order) is not PaperOrder:
        raise TypeError("canonical typed PaperOrder required")
    # Validate the full real canonical order schema, not a caller-reported SHA
    # alone. This does not verify any human or broker order authorization.
    order_snapshot = PaperOrder.model_validate(order.model_dump())
    if type(acceptance) is not ModeledAcceptanceReceipt:
        raise TypeError("typed modeled acceptance receipt required")
    # Frozen dataclasses do not prevent all runtime mutation through
    # object.__setattr__. Revalidate even when the instance was created in
    # an earlier untrusted context.
    accepted_snapshot = ModeledAcceptanceReceipt(**asdict(acceptance))
    if (order_snapshot.order_id != accepted_snapshot.order_id
            or order_snapshot.symbol != accepted_snapshot.security_id
            or order_snapshot.side != accepted_snapshot.side
            or order_snapshot.quantity != accepted_snapshot.quantity
            or order_snapshot.limit_price != accepted_snapshot.limit_price
            or order_plan_sha256([order_snapshot]) != accepted_snapshot.order_plan_sha256):
        raise ValueError("modeled acceptance conflicts with canonical pinned PaperOrder")
    decision, submitted, accepted, known, cutoff = map(_utc, (
        decision_asof, accepted_snapshot.submitted_at, accepted_snapshot.accepted_at,
        accepted_snapshot.acceptance_first_available_at, replay_asof,
    ))
    if not decision <= submitted < accepted <= known:
        raise ValueError("decision/order submission/acceptance chronology invalid")
    if known > cutoff:
        raise ValueError("first-known acceptance beyond replay as-of cutoff")
    child = plan_first_known_quote_candidates(
        quotes, security_id=accepted_snapshot.security_id,
        venue_id=accepted_snapshot.venue_id,
        session_id=accepted_snapshot.session_id,
        calendar_sha256=accepted_snapshot.calendar_sha256,
        decision_asof=decision.isoformat(),
        submitted_at=submitted.isoformat(),
        # Source-known acceptance is deliberately stricter than venue ACK.
        accepted_at=known.isoformat(),
        replay_asof=cutoff.isoformat(),
        max_quote_age_seconds=max_quote_age_seconds,
    )
    report = {
        "schema": "rfa/order-bound-first-known-quote-preflight/1",
        "verdict": child["verdict"],
        "order_id": accepted_snapshot.order_id,
        "security_id": accepted_snapshot.security_id,
        "venue_id": accepted_snapshot.venue_id,
        "session_id": accepted_snapshot.session_id,
        "calendar_sha256": accepted_snapshot.calendar_sha256,
        "order_plan_sha256": accepted_snapshot.order_plan_sha256,
        "side": accepted_snapshot.side,
        "quantity": _positive(accepted_snapshot.quantity, "quantity"),
        "limit_price": _positive(accepted_snapshot.limit_price, "limit_price"),
        "acceptance_receipt_id": accepted_snapshot.acceptance_receipt_id,
        "acceptance_source_sha256": accepted_snapshot.acceptance_source_sha256,
        "decision_asof": decision.isoformat(),
        "submitted_at": submitted.isoformat(),
        "modeled_accepted_at": accepted.isoformat(),
        "acceptance_first_available_at": known.isoformat(),
        "replay_asof": cutoff.isoformat(),
        "max_quote_age_seconds": max_quote_age_seconds,
        "quote_source_report": child,
        "quote_source_report_sha256": child["report_sha256"],
        "acceptance_source_original_broker_attested": False,
        "original_order_accepted_attested": False,
        "original_quote_source_attested": False,
        "venue_calendar_attested": False,
        "paper_orders_executed": False,
        "actual_fill_attested": False,
        "tradable_execution_timing_verified": False,
        "broker_execution_allowed": False,
        "new_risk_authorized": False,
        "promotion_authorized": False,
    }
    report["report_sha256"] = sha256(json.dumps(
        report, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()
    return report
