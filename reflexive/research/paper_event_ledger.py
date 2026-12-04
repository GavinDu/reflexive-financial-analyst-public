"""Deterministic research-only event ledger for paper *fill scenarios*.

This is an invariant checker for modeled orders/subfills, not a broker,
execution service, Nautilus native subfill export or venue calendar.
A successful simulation ALWAYS leaves all order/market authority flags false.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import UTC, datetime, timedelta
from decimal import ROUND_CEILING, Decimal, localcontext
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from reflexive.research._clock_precision import require_microsecond_clock


def _utc(value: str) -> datetime:
    if not isinstance(value, str):
        raise TypeError("event ledger needs offset-aware clock strings")
    require_microsecond_clock(value)
    try:
        if "Z" in value[:-1]:
            raise ValueError("invalid ISO timestamp: embedded Z")
        dt = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("invalid order event clock") from exc
    if dt.tzinfo is None:
        raise ValueError("event ledger needs UTC offset")
    return dt.astimezone(UTC)


def _validated_utc(value: str) -> datetime:
    """Preserve the established invalid-clock ValueError boundary."""
    try:
        return _utc(value)
    except TypeError as exc:
        raise ValueError(str(exc)) from exc


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid",
                              allow_inf_nan=False)


class PaperOrder(_Strict):
    schema_version: Literal["rfa/paper-order/1"] = "rfa/paper-order/1"
    order_id: str = Field(min_length=1, max_length=128,
                          pattern=r"^[A-Za-z0-9_.:-]+$")
    symbol: str = Field(min_length=1, max_length=64,
                        pattern=r"^[A-Za-z0-9_.:-]+$")
    side: Literal["BUY", "SELL"]
    quantity: float = Field(gt=0, le=1e9)
    limit_price: float = Field(gt=0, le=1e9)

    @field_validator("symbol")
    @classmethod
    def forbid_base_currency_as_security(cls, symbol: str) -> str:
        # USD base-currency cash is tracked by initial_cash_usd and ledger
        # cash flows, never by a separate orderable CASH share inventory.
        if symbol.casefold() == "cash":
            raise ValueError("reserved base currency CASH is not an orderable security")
        return symbol


class PaperTransition(_Strict):
    """Every fill is scenario-generated; its 'known_at' is self-declared."""
    schema_version: Literal["rfa/paper-transition/1"] = "rfa/paper-transition/1"
    event_id: str = Field(min_length=1, max_length=128,
                          pattern=r"^[A-Za-z0-9_.:-]+$")
    order_id: str = Field(min_length=1, max_length=128)
    sequence: int = Field(ge=1, le=100000)
    kind: Literal["SUBMIT", "ACK", "PARTIAL_FILL", "FILL", "CANCEL", "REJECT"]
    occurred_at: str
    known_at: str
    fill_quantity: float = Field(default=0.0, ge=0, le=1e9)
    fill_price: float = Field(default=0.0, ge=0, le=1e9)
    fee_usd: float = Field(default=0.0, ge=0, le=1e9)
    quote_at: str | None = None

    @model_validator(mode="after")
    def validate_kind(self):
        if _validated_utc(self.known_at) < _validated_utc(self.occurred_at):
            raise ValueError("receipt clock predates order event")
        fill = self.kind in {"PARTIAL_FILL", "FILL"}
        if fill:
            if (self.fill_quantity <= 0 or self.fill_price <= 0
                    or self.quote_at is None):
                raise ValueError("fill requires priced quantity and quote clock")
            _validated_utc(self.quote_at)
        elif (self.fill_quantity != 0 or self.fill_price != 0
              or self.fee_usd != 0 or self.quote_at is not None):
            raise ValueError("non-fill event may not contain trade/fee fields")
        return self


class PaperLedgerPolicy(_Strict):
    schema_version: Literal["rfa/paper-ledger-policy/1"] = (
        "rfa/paper-ledger-policy/1")
    decision_asof: str
    replay_asof: str
    order_plan_sha256: str
    minimum_cash_usd: float = Field(ge=0, le=1e15)
    max_modeled_fee_bps: float = Field(ge=0, le=1000)
    max_quote_age_seconds: int = Field(ge=1, le=86400)
    # Stylized delay, NOT venue T+1/business-day/settlement confirmation.
    sell_proceeds_reuse_delay_seconds: int = Field(default=0, ge=0, le=604800)

    @model_validator(mode="after")
    def ensure_clocks(self):
        if _validated_utc(self.replay_asof) < _validated_utc(self.decision_asof):
            raise ValueError("replay cutoff before decision")
        if not re.fullmatch(r"[0-9a-f]{64}", self.order_plan_sha256):
            raise ValueError("invalid pinned local plan fingerprint")
        return self


def order_plan_sha256(orders: list[PaperOrder]) -> str:
    """Local content digest, not an externally signed order authorization."""
    if not orders or not all(isinstance(item, PaperOrder) for item in orders):
        raise ValueError("typed nonempty order candidates required")
    return _digest([x.model_dump(mode="json") for x in orders])


def replay_paper_events(
    *, orders: list[PaperOrder], transitions: list[PaperTransition],
    initial_cash_usd: float, initial_shares: dict[str, float],
    policy: PaperLedgerPolicy,
) -> dict:
    """Replay modeled orders with isolated exact funding arithmetic.

    A strictly positive typed float may be subnormal (~5e-324) while the
    account cash floor is 1e15; 28-digit decimal context would erase its
    positive cost when subtracting it from that floor. 800 digits cover
    both bounds, including a subnormal quantity times subnormal price.
    Never alter the caller's decimal context or allow epsilon overdrafts.
    """
    with localcontext() as ctx:
        ctx.prec = 800
        return _replay_paper_events_exact(
            orders=orders, transitions=transitions,
            initial_cash_usd=initial_cash_usd, initial_shares=initial_shares,
            policy=policy,
        )


def _replay_paper_events_exact(
    *, orders: list[PaperOrder], transitions: list[PaperTransition],
    initial_cash_usd: float, initial_shares: dict[str, float],
    policy: PaperLedgerPolicy,
) -> dict:
    """Replay strictly ordered, offline paper scenarios; no real order sends."""
    if not isinstance(policy, PaperLedgerPolicy):
        raise TypeError("validated paper ledger policy required")
    policy = PaperLedgerPolicy.model_validate(policy.model_dump())
    if (not isinstance(orders, list) or not orders or len(orders) > 1000
            or not isinstance(transitions, list)
            or len(transitions) > 50000
            or not isinstance(initial_shares, dict)):
        raise ValueError("invalid bounded research order/event inventory")
    orders = [PaperOrder.model_validate(x.model_dump()) if isinstance(x, PaperOrder)
              else PaperOrder.model_validate(x) for x in orders]
    events = [
        PaperTransition.model_validate(x.model_dump())
        if isinstance(x, PaperTransition) else PaperTransition.model_validate(x)
        for x in transitions
    ]
    if order_plan_sha256(orders) != policy.order_plan_sha256:
        raise ValueError("paper plan digest mismatch")
    if len({x.order_id for x in orders}) != len(orders):
        raise ValueError("duplicate paper order identifier")
    if (type(initial_cash_usd) not in (float, int)
            or initial_cash_usd > 1e15
            or not math.isfinite(initial_cash_usd)
            or initial_cash_usd < policy.minimum_cash_usd):
        raise ValueError("unfunded or nonfinite paper starting cash")
    for asset, qty in initial_shares.items():
        if isinstance(asset, str) and asset.casefold() == "cash":
            raise ValueError("base currency CASH cannot be held as modeled security shares")
        if (not isinstance(asset, str) or not asset.strip()
                or type(qty) not in (int, float)
                or qty > 1e12
                or not math.isfinite(qty) or qty < 0):
            raise ValueError("nonfinite or negative owned share evidence")
    # Exact decimal share quantities avoid fixed-absolute-tolerance micro-shorts
    # and binary-float residuals on legitimate fractional partial fills.
    owned = {x: Decimal(str(v)) for x, v in initial_shares.items()}
    # Cash and modeled reservations must use the same exact-decimal contract
    # as share inventory. Absolute dollar epsilons can fund fictitious BUYs.
    cash = Decimal(str(initial_cash_usd))
    minimum_cash = Decimal(str(policy.minimum_cash_usd))
    by_id = {x.order_id: x for x in orders}
    states = {
        x.order_id: {"status": "NEW", "sequence": 0,
                     "filled": 0.0, "remaining": x.quantity,
                     "modeled_fees": 0.0}
        for x in orders
    }
    remaining_exact = {x.order_id: Decimal(str(x.quantity)) for x in orders}
    filled_exact = {x.order_id: Decimal(0) for x in orders}
    fills = []
    seen: dict[str, dict] = {}
    last_at = _validated_utc(policy.decision_asof)
    last_known = last_at
    final_at = _validated_utc(policy.replay_asof)
    fee_rate = Decimal(str(policy.max_modeled_fee_bps)) / Decimal(10000)

    def buy_worst_case_cash(quantity: Decimal, limit_price: Decimal) -> Decimal:
        # The modeled fill source rounds each positive fee UP to eight
        # decimals. Reserving only the raw proportional fee permits a BUY
        # that cannot fund even one conservative modeled full fill.
        notional = quantity * limit_price
        rounded_fee = (notional * fee_rate).quantize(
            Decimal("0.00000001"), rounding=ROUND_CEILING)
        return notional + rounded_fee

    # Each modeled SELL fill may mature at a different time. Original
    # broker/custodian cash receipts are NOT available in this simulator.
    pending_sale_cash: list[tuple[datetime, Decimal]] = []

    def unsettled(at: datetime) -> tuple[Decimal, int]:
        future = [amount for released, amount in pending_sale_cash if released > at]
        return sum(future, Decimal(0)), len(future)

    def reserved() -> tuple[Decimal, dict[str, Decimal]]:
        buy_cash = Decimal(0)
        sell_shares: dict[str, Decimal] = {}
        for order_id, state in states.items():
            if state["status"] in {"SUBMITTED", "ACKNOWLEDGED", "PARTIALLY_FILLED"}:
                order = by_id[order_id]
                if order.side == "BUY":
                    buy_cash += buy_worst_case_cash(
                        remaining_exact[order_id], Decimal(str(order.limit_price)))
                else:
                    sell_shares[order.symbol] = (
                        sell_shares.get(order.symbol, Decimal(0))
                        + remaining_exact[order_id])
        return buy_cash, sell_shares

    for event in events:
        raw = event.model_dump(mode="json")
        if event.event_id in seen:
            if seen[event.event_id] != raw:
                raise ValueError("conflicting idempotency event receipt")
            continue
        seen[event.event_id] = raw
        if event.order_id not in by_id:
            raise ValueError("unknown order ID cannot be replayed")
        time = _validated_utc(event.occurred_at)
        known = _validated_utc(event.known_at)
        if time < last_at or known < last_known or known > final_at:
            raise ValueError("out-of-order, future or pre-decision event")
        last_at, last_known = time, known
        order = by_id[event.order_id]
        state = states[event.order_id]
        if event.sequence != state["sequence"] + 1:
            raise ValueError("missing, reordered or duplicated order transition")
        before_cash, before_sells = reserved()
        # A later observed or unsettled sale is not spendable BUY cash.
        pending_at_event, _ = unsettled(time)
        phase = state["status"]
        if event.kind == "SUBMIT":
            if phase != "NEW":
                raise ValueError("duplicate paper order submission")
            if order.side == "BUY":
                worst_case = buy_worst_case_cash(
                    Decimal(str(order.quantity)), Decimal(str(order.limit_price)))
                if cash - pending_at_event - before_cash - worst_case < minimum_cash:
                    raise ValueError("insufficient uncommitted cash for order and fees")
            elif (owned.get(order.symbol, Decimal(0))
                  - before_sells.get(order.symbol, Decimal(0))
                  < Decimal(str(order.quantity))):
                raise ValueError("insufficient free owned shares for sell order")
            state["status"] = "SUBMITTED"
        elif event.kind == "ACK":
            if phase != "SUBMITTED":
                raise ValueError("paper ACK requires submitted order")
            state["status"] = "ACKNOWLEDGED"
        elif event.kind in {"PARTIAL_FILL", "FILL"}:
            if phase not in {"ACKNOWLEDGED", "PARTIALLY_FILLED"}:
                raise ValueError("paper fill requires acknowledged open order")
            q = event.fill_quantity
            q_exact = Decimal(str(q))
            if q_exact > remaining_exact[event.order_id]:
                raise ValueError("fill exceeds remaining order quantity")
            leftover = remaining_exact[event.order_id] - q_exact
            # A terminal underfill may forgive at most 1e-12 shares as a
            # *non-traded* reservation dust remainder, never an oversell.
            # Keep actual measured cash and inventory based only on q_exact.
            if event.kind == "FILL" and leftover > Decimal("1e-12"):
                raise ValueError("FILL must exhaust outstanding order quantity")
            if event.kind == "PARTIAL_FILL" and leftover <= 0:
                raise ValueError("PARTIAL_FILL cannot exhaust order")
            # Without source sequence IDs, a quote stamped at the exact
            # FILL instant cannot be shown to have preceded that execution.
            # Require strictly older source-clock information in this
            # synthetic event ledger; native L2 event order is unverified.
            quote_age = (time - _validated_utc(event.quote_at)).total_seconds()
            if quote_age <= 0 or quote_age > policy.max_quote_age_seconds:
                raise ValueError("stale or future execution quote")
            # A fixed $1e-9 slack is not a tick size. It allows material
            # relative breaches on tiny prices and notional loss on large
            # orders. Compare the actual typed values with exact decimal
            # semantics; venue ticks require independent source evidence.
            fill_price_exact = Decimal(str(event.fill_price))
            limit_price_exact = Decimal(str(order.limit_price))
            if (order.side == "BUY" and fill_price_exact > limit_price_exact
                    or order.side == "SELL" and
                    fill_price_exact < limit_price_exact):
                raise ValueError("paper fill violates submitted limit price")
            notional = q_exact * Decimal(str(event.fill_price))
            fee = Decimal(str(event.fee_usd))
            # Fill-model fees are conservatively rounded UP to 1e-8 USD.
            # A fixed +1e-8 tolerance lets a zero-fee policy charge money;
            # apply only the actual permitted rounding tick instead.
            maximum_rounded_fee = (notional * fee_rate).quantize(
                Decimal("0.00000001"), rounding=ROUND_CEILING)
            if fee > maximum_rounded_fee:
                raise ValueError("modeled fee exceeds reserved policy maximum")
            # Negative net SELL cash is a liability, not pending sale proceeds.
            # Never subtract a negative pending credit (which would inflate
            # available cash) in this proceeds-only research ledger.
            if order.side == "SELL" and fee > notional:
                raise ValueError("negative modeled sale proceeds need explicit fee liability")
            if order.side == "BUY":
                cash -= notional + fee
                owned[order.symbol] = owned.get(order.symbol, Decimal(0)) + q_exact
            else:
                if owned.get(order.symbol, Decimal(0)) < q_exact:
                    raise ValueError("paper sell would create uncovered short")
                owned[order.symbol] -= q_exact
                credited = notional - fee
                cash += credited
                # Even under the zero-delay legacy model, a sale cannot
                # fund an order that occurred before the modeled sale receipt
                # was *known* to this replay.
                try:
                    settled_at = max(
                        time + timedelta(seconds=policy.sell_proceeds_reuse_delay_seconds),
                        known)
                except OverflowError as exc:
                    raise ValueError("modeled settlement clock overflow") from exc
                pending_sale_cash.append((settled_at, credited))
            filled_exact[event.order_id] += q_exact
            state["filled"] = float(filled_exact[event.order_id])
            # Tiny positive float roundoff can be accepted for a terminal
            # FILL, but it must never leave a hidden live reservation.
            remaining_exact[event.order_id] = (
                Decimal(0) if event.kind == "FILL" else leftover)
            state["remaining"] = float(remaining_exact[event.order_id])
            state["modeled_fees"] += event.fee_usd
            state["status"] = ("FILLED" if event.kind == "FILL"
                               else "PARTIALLY_FILLED")
            fills.append({
                "event_id": event.event_id, "order_id": event.order_id,
                "quantity": q, "price": event.fill_price,
                "modeled_fee_usd": event.fee_usd, "occurred_at": time.isoformat(),
                "source_truth_attested": False,
            })
        elif event.kind in {"CANCEL", "REJECT"}:
            if phase not in {"SUBMITTED", "ACKNOWLEDGED", "PARTIALLY_FILLED"}:
                raise ValueError("paper terminal event needs open order")
            state["status"] = ("CANCELED" if event.kind == "CANCEL"
                               else "REJECTED")
        state["sequence"] = event.sequence
        buy_reserve, sells = reserved()
        outstanding_cash, _ = unsettled(time)
        if (cash - outstanding_cash - buy_reserve
                < minimum_cash
                or any(owned.get(sym, Decimal(0)) < qty
                       for sym, qty in sells.items())
                or any(v < 0 for v in owned.values())):
            raise ValueError("paper subfill ledger violates reserved cash or inventory")
    buy_reserve, sell_reserve = reserved()
    unsettled_at_cutoff, pending_releases = unsettled(final_at)
    if cash - unsettled_at_cutoff - buy_reserve < minimum_cash:
        raise ValueError("paper replay has insufficient settled available cash")
    report = {
        "schema": "rfa/paper-event-replay/1",
        "status": "research_only_modeled_event_replay",
        "source_sha256": _digest({
            "policy": policy.model_dump(mode="json"),
            "orders": [x.model_dump(mode="json") for x in orders],
            "transitions": [x.model_dump(mode="json") for x in events],
            "initial_cash_usd": initial_cash_usd,
            "initial_shares": initial_shares,
        }),
        "event_count_applied": len(seen),
        "input_event_count": len(events),
        "orders": states,
        "fills": fills,
        "cash_total_usd": float(cash),
        "cash_reserved_usd": float(buy_reserve),
        "cash_settled_modeled_usd": float(cash - unsettled_at_cutoff),
        "cash_unsettled_modeled_usd": float(unsettled_at_cutoff),
        "modeled_sale_settlement_pending_count": pending_releases,
        "sell_proceeds_reuse_delay_seconds_model": (
            policy.sell_proceeds_reuse_delay_seconds),
        "cash_settlement_venue_calendar_verified": False,
        "cash_uncommitted_usd": float(cash - unsettled_at_cutoff - buy_reserve),
        "sell_reserved_shares": {sym: float(qty)
                                 for sym, qty in sell_reserve.items()},
        "owned_shares": {sym: float(qty)
                         for sym, qty in sorted(owned.items())},
        "modeled_total_fees_usd": math.fsum(x["modeled_fee_usd"] for x in fills),
        "subfills_local_scenario_count": len(fills),
        "subfills_attested_by_broker": False,
        "native_nautilus_subfill_stream_attested": False,
        "venue_queue_and_settlement_attested": False,
        "source_clock_independently_attested": False,
        "fills_are_synthetic_model_only": True,
        "new_risk_authorized": False,
        "order_submission_authorized": False,
        "broker_execution_allowed": False,
    }
    report["report_sha256"] = _digest(report)
    return report
