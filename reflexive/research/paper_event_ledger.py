"""Deterministic paper-order reservations and partial-fill state machine.

Research-only, modeled fills; no live adapter or paper execution authority.
The optional strict fee-budget mode reserves fee-inclusive open buy limits,
rejects fills above the declared commission cap and releases reservations
ONLY after an acknowledgement. Cost caps are local assumptions, not a
verified broker fee tariff or signed venue receipt.
All hard inventory and cash constraints are exact (no absolute tolerance
that could permit a negative small account or a negative fractional share).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime


def finite_nonnegative(x: float) -> float:
    if type(x) not in (int, float):
        raise ValueError("invalid numeric order event")
    try:
        result = float(x)
    except (OverflowError, ValueError) as exc:
        raise ValueError("invalid numeric order event") from exc
    if not math.isfinite(result) or result < 0:
        raise ValueError("invalid numeric order event")
    return result


def _finite_amount(x: float) -> float:
    if not math.isfinite(x) or x < 0:
        raise ValueError("paper event arithmetic overflow or negative balance")
    return x


def _notional(quantity: float, price: float) -> float:
    value = _finite_amount(quantity * price)
    if value == 0 and quantity > 0 and price > 0:
        raise ValueError("paper notional underflow")
    return value


def _reservation_sum(values) -> float:
    try:
        return _finite_amount(math.fsum(values))
    except OverflowError as exc:
        raise ValueError("paper reservation arithmetic overflow") from exc


def _symbol(value: str) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value != "CASH"


@dataclass(frozen=True)
class PaperEvent:
    event_id: str
    order_id: str
    kind: str
    quantity: float = 0.
    price: float = 0.
    fee: float = 0.
    symbol: str = ""
    side: str = ""
    # References the unique *_REQUEST event_id for *_ACK/*_REJECT.
    # Legacy local atomic CANCEL/REPLACE leave this blank.
    request_id: str = ""
    # Untrusted original and first-local-receipt clock claims. These are
    # required ONLY by the stricter, modeled acknowledgement replay.
    source_event_at: str = ""
    first_received_at: str = ""
    # Modeled maximum per-fill commission at order creation. For a strict
    # replay this is mandatory, including an explicit zero-fee assumption.
    # The cap is NOT a broker-signed fee schedule or execution evidence.
    max_fee_bps: float | None = None


def _event_clock(value: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("clocked event requires an explicit timestamp")
    try:
        instant = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("invalid event clock") from exc
    if instant.tzinfo is None:
        raise ValueError("event clocks require an explicit timezone")
    return instant.astimezone(UTC)


def replay_events(*, initial_cash: float, initial_positions: dict[str, float],
                  events: list[PaperEvent],
                  clocked_ack_protocol: bool = False,
                  require_fee_budget: bool = False) -> dict:
    if type(clocked_ack_protocol) is not bool:
        raise ValueError("clocked_ack_protocol must be a boolean")
    if type(require_fee_budget) is not bool:
        raise ValueError("require_fee_budget must be a boolean")
    cash = finite_nonnegative(initial_cash)
    if not isinstance(initial_positions, dict) or not isinstance(events, list):
        raise TypeError("invalid event replay inputs")
    if any(not _symbol(k) for k in initial_positions):
        raise ValueError("invalid initial position symbol")
    positions = {k: finite_nonnegative(v) for k, v in initial_positions.items()}
    orders: dict[str, dict] = {}
    seen: set[str] = set()
    previous_received: datetime | None = None
    for event in events:
        if (not isinstance(event, PaperEvent)
                or not isinstance(event.event_id, str) or not event.event_id.strip()
                or not isinstance(event.order_id, str) or not event.order_id.strip()
                or event.event_id in seen
                or not isinstance(event.request_id, str)):
            raise ValueError("invalid or duplicate event ID")
        if event.kind not in (
            "CANCEL_ACK", "CANCEL_REJECT", "REPLACE_ACK", "REPLACE_REJECT"
        ) and event.request_id:
            raise ValueError("unexpected external request reference")
        if clocked_ack_protocol:
            if event.kind in ("CANCEL", "REPLACE"):
                raise ValueError("clocked replay requires explicit order acknowledgement")
            original = _event_clock(event.source_event_at)
            received = _event_clock(event.first_received_at)
            if (original > received
                    or (previous_received is not None
                        and received <= previous_received)):
                raise ValueError("event received before source event or replay clock reordered")
            previous_received = received
        elif event.source_event_at != "" or event.first_received_at != "":
            raise ValueError("source event clocks require clocked_ack_protocol")
        seen.add(event.event_id)
        qty = finite_nonnegative(event.quantity)
        price = finite_nonnegative(event.price)
        fee = finite_nonnegative(event.fee)
        if event.max_fee_bps is not None:
            if (type(event.max_fee_bps) not in (int, float)
                    or not math.isfinite(event.max_fee_bps)
                    or not 0 <= event.max_fee_bps <= 1000):
                raise ValueError("invalid declared commission fee budget")
            if event.kind != "SUBMIT":
                raise ValueError("only SUBMIT may declare a commission fee budget")
        if event.kind == "SUBMIT":
            if (event.order_id in orders or not _symbol(event.symbol)
                    or event.side not in ("BUY", "SELL")
                    or qty <= 0 or price <= 0 or fee != 0):
                raise ValueError("invalid submit")
            if require_fee_budget and event.max_fee_bps is None:
                raise ValueError("strict order requires an explicit commission fee budget")
            _notional(qty, price)
            orders[event.order_id] = {
                "symbol": event.symbol, "side": event.side,
                "remaining": qty, "limit": price, "status": "OPEN",
                "pending": None, "max_fee_bps": event.max_fee_bps,
            }
        elif event.kind == "FILL":
            order = orders.get(event.order_id)
            if (not order or order["status"] != "OPEN"
                    or qty <= 0 or qty > order["remaining"] or price <= 0):
                raise ValueError("invalid fill")
            # FILL identity is established at SUBMIT, not from an untrusted
            # event's optional symbol/side declarations.
            if (event.symbol and event.symbol != order["symbol"]
                    or event.side and event.side != order["side"]):
                raise ValueError("fill identity differs from submitted order")
            if order["side"] == "BUY" and price > order["limit"]:
                raise ValueError("buy fill above limit")
            if order["side"] == "SELL" and price < order["limit"]:
                raise ValueError("sell fill below limit")
            notional = _notional(qty, price)
            if order["max_fee_bps"] is not None:
                max_fee = _finite_amount(
                    notional * order["max_fee_bps"] / 10000)
                if fee > max_fee:
                    raise ValueError("fill commission exceeds submitted fee budget")
            if order["side"] == "BUY":
                debit = _finite_amount(notional + fee)
                if cash < debit:
                    raise ValueError("insufficient cash")
                new_cash = _finite_amount(cash - debit)
                new_position = _finite_amount(positions.get(order["symbol"], 0.) + qty)
                cash = new_cash
                positions[order["symbol"]] = new_position
            else:
                current = positions.get(order["symbol"], 0.)
                if current < qty or fee > notional:
                    raise ValueError("insufficient inventory")
                proceeds = _finite_amount(notional - fee)
                new_cash = _finite_amount(cash + proceeds)
                positions[order["symbol"]] = _finite_amount(current - qty)
                cash = new_cash
            order["remaining"] = _finite_amount(order["remaining"] - qty)
            if order["remaining"] == 0:
                order["status"] = "FILLED"
        elif event.kind == "REPLACE":
            # A replace adjusts the still-unfilled quantity and limit in
            # place, retaining original order identity. Only exposure-
            # reducing replacements are permitted without a newly signed
            # budget/authority. A CANCEL releases the entire balance.
            order = orders.get(event.order_id)
            if (not order or order["status"] != "OPEN"
                    or qty <= 0 or qty > order["remaining"]
                    or order["pending"] is not None
                    or price <= 0 or fee != 0
                    or event.symbol or event.side
                    or (order["side"] == "BUY" and price > order["limit"])
                    or (order["side"] == "SELL" and price < order["limit"])):
                raise ValueError("invalid or risk-increasing order replacement")
            _notional(qty, price)
            order["remaining"] = qty
            order["limit"] = price
        elif event.kind == "CANCEL":
            order = orders.get(event.order_id)
            if (not order or order["status"] != "OPEN"
                    or order["pending"] is not None
                    or qty != 0 or price != 0 or fee != 0
                    or event.symbol or event.side):
                raise ValueError("invalid cancel")
            order["status"] = "CANCELED"
        elif event.kind in ("CANCEL_REQUEST", "REPLACE_REQUEST"):
            order = orders.get(event.order_id)
            if (not order or order["status"] != "OPEN"
                    or order["pending"] is not None
                    or event.symbol or event.side or fee != 0):
                raise ValueError("invalid or overlapping order request")
            if event.kind == "CANCEL_REQUEST":
                if qty != 0 or price != 0:
                    raise ValueError("invalid cancel request")
                order["pending"] = {
                    "kind": "CANCEL", "request_id": event.event_id,
                }
            else:
                if (qty <= 0 or qty > order["remaining"]
                        or price <= 0
                        or (order["side"] == "BUY" and price > order["limit"])
                        or (order["side"] == "SELL" and price < order["limit"])):
                    raise ValueError("invalid or risk-increasing replace request")
                _notional(qty, price)
                order["pending"] = {
                    "kind": "REPLACE", "request_id": event.event_id,
                    "quantity": qty, "price": price,
                }
            # Crucially, request does NOT mutate remaining, limit or
            # reservations. Original order may still fill while pending.
        elif event.kind in (
            "CANCEL_ACK", "CANCEL_REJECT", "REPLACE_ACK", "REPLACE_REJECT"
        ):
            order = orders.get(event.order_id)
            if (not order or not order["pending"]
                    or not event.request_id
                    or event.request_id != order["pending"]["request_id"]
                    or not event.kind.startswith(order["pending"]["kind"])
                    or qty != 0 or price != 0 or fee != 0
                    or event.symbol or event.side):
                raise ValueError("invalid, orphan or mismatched order acknowledgement")
            pending = order["pending"]
            if event.kind == "CANCEL_ACK" and order["status"] == "OPEN":
                order["status"] = "CANCELED"
            elif event.kind == "REPLACE_ACK" and order["status"] == "OPEN":
                # A partial fill between request and ACK has already
                # consumed shares/cash. Never resurrect filled quantity.
                order["remaining"] = min(order["remaining"], pending["quantity"])
                order["limit"] = pending["price"]
            # A completely filled order wins an in-flight ACK race.
            # Rejection leaves the original order OPEN at its old limits.
            order["pending"] = None
        else:
            raise ValueError("unsupported event")
        # Do not permit a second outstanding ticket to spend cash or shares
        # already committed elsewhere. math.fsum and finite checks reject
        # aggregate overflows before reporting a state as valid.
        reserved_cash = _reservation_sum(
            _finite_amount(
                _notional(o["remaining"], o["limit"])
                * (1 + (o["max_fee_bps"] or 0) / 10000)
            )
            for o in orders.values() if o["status"] == "OPEN" and o["side"] == "BUY"
        )
        if reserved_cash > cash:
            raise ValueError("pending buy reservations exceed free cash")
        for sym in {o["symbol"] for o in orders.values() if o["side"] == "SELL"}:
            reserved = _reservation_sum(
                o["remaining"] for o in orders.values()
                if o["status"] == "OPEN" and o["side"] == "SELL"
                and o["symbol"] == sym
            )
            if reserved > positions.get(sym, 0.):
                raise ValueError("pending sells exceed inventory")
    # Legacy no-fee-cap orders are informative simulations only. Strict
    # replay exposes its fee-inclusive reservation without granting order
    # authority. No phantom free cash from an in-flight cancel or replace.
    reserved_buy_cash = _reservation_sum(
        _finite_amount(
            _notional(o["remaining"], o["limit"])
            * (1 + (o["max_fee_bps"] or 0) / 10000)
        )
        for o in orders.values() if o["status"] == "OPEN" and o["side"] == "BUY"
    )
    return {
        "cash": cash, "positions": positions, "orders": orders,
        "reserved_buy_cash": reserved_buy_cash,
        "uncommitted_cash": _finite_amount(cash - reserved_buy_cash),
        "declared_fee_budgets_enforced": require_fee_budget,
        "all_open_orders_have_declared_fee_budgets": all(
            o["max_fee_bps"] is not None for o in orders.values()
            if o["status"] == "OPEN"
        ),
        "event_ids": sorted(seen),
        "pending_request_count": sum(o["pending"] is not None for o in orders.values()),
        "exchange_acknowledgements_attested": False,
        "source_timestamp_attested": False,
        "clocked_ack_protocol_enforced": clocked_ack_protocol,
        "execution_state_resolved": not any(
            o["pending"] is not None for o in orders.values()
        ),
        "broker_execution_allowed": False,
        "paper_execution_authorized": False,
        "cost_provenance": "modeled_not_observed",
    }
