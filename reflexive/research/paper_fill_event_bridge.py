"""Single-order bar-scenario -> existing deterministic paper ledger (research).

A modeled order SUBMIT/ACK/FILL is *fabricated for local conservation tests*.
No broker, venue, native NautilusTrader event, custody or external authorization
is ever observed or implied by this bridge.
"""
from __future__ import annotations

from datetime import UTC, datetime
from hashlib import sha256
from typing import Any

from reflexive.research._clock_precision import require_microsecond_clock
from reflexive.research.paper_event_ledger import (
    PaperLedgerPolicy,
    PaperOrder,
    PaperTransition,
    order_plan_sha256,
    replay_paper_events,
)
from reflexive.research.paper_fills import (
    FillAssumptions,
    simulate_limit_fill,
)


def _utc(value: str) -> datetime:
    if not isinstance(value, str):
        raise TypeError("modeled bar bridge requires offset-aware event clocks")
    require_microsecond_clock(value)
    try:
        if "Z" in value[:-1]:
            raise ValueError("invalid ISO timestamp: embedded Z")
        stamp = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("invalid modeled bar bridge event clock") from exc
    if stamp.tzinfo is None:
        raise ValueError("modeled bar bridge requires UTC-offset clock")
    return stamp.astimezone(UTC)


def _validated_utc(value: str) -> datetime:
    """Preserve the established invalid-clock ValueError boundary."""
    try:
        return _utc(value)
    except TypeError as exc:
        raise ValueError(str(exc)) from exc


def _synthetic_event_id(order_id: str, kind: str) -> str:
    """Deterministic, bounded event identity for all valid PaperOrder IDs.

    Retain legacy IDs when possible; when their appended suffix exceeds the
    PaperTransition 128-character maximum, digest the *entire* order ID and
    transition kind, not just a potentially colliding truncated prefix.
    The ID is a local idempotency key, never a broker-receipt attestation.
    """
    unbounded = f"{order_id}:{kind}"
    if len(unbounded) <= 128:
        return unbounded
    digest = sha256(unbounded.encode("ascii")).hexdigest()
    return f"{order_id[:40]}:{kind}:{digest}"


def replay_single_modeled_bar_fill(
    *, order: PaperOrder, bar: dict[str, Any],
    submitted_at: str, evaluated_at: str,
    assumptions: FillAssumptions,
    policy: PaperLedgerPolicy,
    initial_cash_usd: float, initial_shares: dict[str, float],
    lot_size: float = 1.0,
) -> dict:
    """Validate ONE bar fill against canonical funded cash/inventory replay.

    This function does not replay later bars or infer actual ACKs. Its two
    preliminary modeled transitions are explicitly synthetic, so consumers
    cannot treat their event receipts as original broker confirmations.
    """
    if (not isinstance(order, PaperOrder)
            or not isinstance(policy, PaperLedgerPolicy)
            or not isinstance(assumptions, FillAssumptions)
            or not isinstance(bar, dict)):
        raise TypeError("typed modeled bar and paper ledger inputs required")
    order = PaperOrder.model_validate(order.model_dump())
    policy = PaperLedgerPolicy.model_validate(policy.model_dump())
    if policy.order_plan_sha256 != order_plan_sha256([order]):
        raise ValueError("modeled bar paper plan SHA differs from pinned order")
    submitted = _validated_utc(submitted_at)
    evaluated = _validated_utc(evaluated_at)
    if (submitted < _validated_utc(policy.decision_asof)
            or evaluated > _validated_utc(policy.replay_asof)
            or evaluated < submitted):
        raise ValueError("modeled bar clocks outside pinned paper replay window")
    if isinstance(lot_size, bool) or type(lot_size) not in (int, float):
        raise ValueError("modeled bar lot size must be typed numeric")

    # Preserve the one *typed* order plan as the canonical quantity/side/limit.
    # No caller-provided second copy may override it between simulation and
    # the final funded/reconciled cash+owned-share ledger.
    ticket = {
        "order_id": order.order_id, "symbol": order.symbol,
        "side": order.side, "quantity": order.quantity,
        "limit_price": order.limit_price,
        "lot_size": lot_size, "submitted_at": submitted_at,
    }
    modeled = simulate_limit_fill(
        ticket, bar, assumptions=assumptions,
        evaluated_at=evaluated_at,
    )
    # No speculative ACK or fake zero-fill receipt if the bar is halted,
    # still open, unfunded, late or otherwise not executable in this model.
    if modeled["status"] not in ("paper_simulated_partial",
                                  "paper_simulated_full"):
        raise ValueError(
            "modeled bar has no eligible fill: " + modeled["reason_code"])

    if (_validated_utc(bar["end_at"]) > evaluated
            or _validated_utc(bar["quote_asof"]) > _validated_utc(bar["start_at"])):
        raise ValueError("modeled fill event or quote clock out of order")
    fill_kind = ("FILL" if modeled["status"] == "paper_simulated_full"
                 else "PARTIAL_FILL")
    transitions = [
        PaperTransition(
            event_id=_synthetic_event_id(order.order_id, "synthetic-submit"),
            order_id=order.order_id, sequence=1, kind="SUBMIT",
            occurred_at=submitted_at, known_at=submitted_at,
        ),
        PaperTransition(
            event_id=_synthetic_event_id(order.order_id, "synthetic-ack"),
            order_id=order.order_id, sequence=2, kind="ACK",
            occurred_at=submitted_at, known_at=submitted_at,
        ),
        PaperTransition(
            event_id=_synthetic_event_id(order.order_id, "synthetic-bar-fill"),
            order_id=order.order_id, sequence=3, kind=fill_kind,
            occurred_at=bar["end_at"], known_at=evaluated_at,
            fill_quantity=modeled["filled_quantity"],
            fill_price=modeled["fill_price"],
            fee_usd=modeled["commission"],
            quote_at=bar["quote_asof"],
        ),
    ]
    ledger = replay_paper_events(
        orders=[order], transitions=transitions,
        initial_cash_usd=initial_cash_usd,
        initial_shares=initial_shares,
        policy=policy,
    )
    if (len(ledger["fills"]) != 1
            or ledger["fills"][0]["quantity"] != modeled["filled_quantity"]
            or ledger["fills"][0]["price"] != modeled["fill_price"]
            or ledger["fills"][0]["modeled_fee_usd"] != modeled["commission"]
            or ledger["broker_execution_allowed"] is not False):
        raise ValueError("modeled fill and funded paper inventory differ")
    return {
        "schema": "rfa/single-bar-paper-reconciliation/1",
        "status": "research_only_modeled_single_bar",
        "model_receipt": modeled,
        "modeled_transitions": [entry.model_dump(mode="json")
                                for entry in transitions],
        "paper_replay": ledger,
        "event_origin": "fabricated_for_deterministic_scenario_replay",
        "source_bar_first_known_attested": False,
        "original_broker_ack_or_fill_attested": False,
        "native_nautilus_subfill_stream_attested": False,
        "multiple_bar_execution_reconciled": False,
        "venue_queue_priority_attested": False,
        "broker_execution_allowed": False,
        "new_risk_authorized": False,
        "promotion_authorized": False,
    }
