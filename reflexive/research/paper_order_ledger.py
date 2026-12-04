"""Deterministic MODEL-ONLY, no-broker paper intent reservation gate.

The ledger is a conservative local test model, NOT a broker, an exchange,
a custody record, a settled-cash account, a backtest engine, or a guarantee
that limit orders will fill. It never connects to an SDK or submits orders.
For actual capital see independent human release + PIT and broker gates.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, fields, replace
from datetime import UTC, datetime
from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)

_CAP = Decimal("1e30")
_ID = re.compile(r"[A-Za-z0-9._:-]{1,96}\Z")
_MAX_LIFECYCLE_EVENTS = 10000
_MAX_OPEN_ORDERS = 1024


def _model_context():
    """Fresh deterministic arithmetic context, independent of research callers."""
    return localcontext(Context(prec=128, rounding=ROUND_HALF_EVEN, Emin=-999999,
                                Emax=999999, capitals=1, clamp=0, flags=[],
                                traps=[InvalidOperation, DivisionByZero, Overflow]))


def _id(value: object, kind: str) -> str:
    if type(value) is not str or _ID.fullmatch(value) is None:
        raise ValueError(f"invalid {kind} identity")
    return value


def _clock(value: object) -> datetime:
    if (type(value) is not datetime or value.tzinfo is None
            or value.utcoffset() is None):
        raise ValueError("modeled lifecycle needs an exact aware event clock")
    return value.astimezone(UTC)


def _money(value: object, what: str, *, positive: bool) -> Decimal:
    if (type(value) is not Decimal or not value.is_finite()
            or value.copy_abs() >= _CAP
            or (value <= 0 if positive else value < 0)
            or len(value.as_tuple().digits) > 80
            or value.as_tuple().exponent < -18):
        raise ValueError(f"invalid typed Decimal {what}")
    return value


def _signature(obj: object) -> tuple:
    # Exact typed representation, not Decimal numeric equivalence: 1.0
    # must not masquerade as a byte-identical retry of the value 1.00.
    result = []
    for f in fields(obj):
        v = getattr(obj, f.name)
        result.append((f.name, type(v).__name__,
                       v.as_tuple() if type(v) is Decimal else
                       v.isoformat() if type(v) is datetime else v))
    return type(obj).__name__, tuple(result)


@dataclass(frozen=True, slots=True)
class OrderIntent:
    action_id: str
    order_id: str
    asset: str
    side: str
    qty: Decimal
    limit_px: Decimal
    fee_cap: Decimal
    at: datetime

    def __post_init__(self) -> None:
        _id(self.action_id, "action")
        _id(self.order_id, "order")
        _id(self.asset, "asset")
        if type(self.side) is not str or self.side not in ("BUY", "SELL"):
            raise ValueError("unsupported model-only order side")
        _money(self.qty, "order quantity", positive=True)
        _money(self.limit_px, "hard price limit", positive=True)
        _money(self.fee_cap, "maximum modeled fee", positive=False)
        _clock(self.at)


@dataclass(frozen=True, slots=True)
class ModeledFill:
    action_id: str
    order_id: str
    qty: Decimal
    px: Decimal
    fee: Decimal
    at: datetime

    def __post_init__(self) -> None:
        _id(self.action_id, "fill action")
        _id(self.order_id, "fill order")
        _money(self.qty, "filled quantity", positive=True)
        _money(self.px, "fill price", positive=True)
        _money(self.fee, "modeled fee", positive=False)
        _clock(self.at)


@dataclass(frozen=True, slots=True)
class CancelIntent:
    action_id: str
    order_id: str
    at: datetime

    def __post_init__(self) -> None:
        _id(self.action_id, "cancel action")
        _id(self.order_id, "cancel order")
        _clock(self.at)


@dataclass(frozen=True, slots=True)
class ReplaceIntent:
    """Hypothetical acknowledged replacement of remaining modeled quantity.

    No guarantee of real venue cancellation/acceptance or queue priority.
    The original filled quantity and cash movements are never reversed.
    """

    action_id: str
    old_order_id: str
    new_order_id: str
    remaining_qty: Decimal
    new_limit_px: Decimal
    new_fee_cap: Decimal
    at: datetime

    def __post_init__(self) -> None:
        _id(self.action_id, "replace action")
        _id(self.old_order_id, "old order")
        _id(self.new_order_id, "new order")
        if self.old_order_id == self.new_order_id:
            raise ValueError("replacement requires a distinct unspent order identity")
        _money(self.remaining_qty, "replacement remaining quantity", positive=True)
        _money(self.new_limit_px, "replacement hard price cap", positive=True)
        _money(self.new_fee_cap, "replacement fee cap", positive=False)
        _clock(self.at)


@dataclass(frozen=True, slots=True)
class ModelOnlySnapshot:
    modeled_cash: Decimal
    available_cash: Decimal
    positions: tuple[tuple[str, Decimal], ...]
    available_positions: tuple[tuple[str, Decimal], ...]
    open_orders: tuple[tuple[str, str, Decimal], ...]
    filled_event_count: int
    lifecycle_event_count: int
    last_modeled_event_at: datetime | None
    model_only: bool = True
    source_first_known_attested: bool = False
    broker_execution_allowed: bool = False
    promotion_authorized: bool = False

    def __post_init__(self) -> None:
        if (self.model_only is not True
                or self.source_first_known_attested is not False
                or self.broker_execution_allowed is not False
                or self.promotion_authorized is not False):
            raise ValueError("forged modeled paper ledger source or broker authority")


@dataclass(slots=True)
class _OrderState:
    request: OrderIntent
    remaining: Decimal
    fee_left: Decimal
    status: str = "ACCEPTED"


class PaperOrderReservationLedger:
    """Serial deterministic limit-order intent model with no external IO.

    No explicit exchange settlement delay, interest or borrow facility is
    represented. Modeled cash credits on sells are immediate *hypothetical*
    ledger movements, never settled buying power at a real broker.
    """

    def __init__(self, cash: Decimal, positions: dict[str, Decimal] | None = None):
        self._cash = _money(cash, "initial cash", positive=False)
        if positions is None:
            positions = {}
        if type(positions) is not dict or len(positions) > 256:
            raise ValueError("invalid initial modeled inventory")
        self._positions: dict[str, Decimal] = {}
        for asset, qty in positions.items():
            _id(asset, "asset")
            self._positions[asset] = _money(qty, "initial inventory", positive=False)
        self._orders: dict[str, _OrderState] = {}
        self._actions: dict[str, tuple] = {}
        self._clock: datetime | None = None
        self._fills = 0

    def _available_cash(self) -> Decimal:
        with _model_context():
            reserved = sum((s.fee_left +
                            (s.request.limit_px * s.remaining if s.request.side == "BUY" else Decimal(0))
                            for s in self._orders.values()
                            if s.status in ("ACCEPTED", "PARTIAL")), Decimal(0))
            return self._cash - reserved

    def _available_position(self, asset: str) -> Decimal:
        with _model_context():
            reserved = sum((s.remaining for s in self._orders.values()
                            if s.status in ("ACCEPTED", "PARTIAL")
                            and s.request.side == "SELL" and s.request.asset == asset), Decimal(0))
            return self._positions.get(asset, Decimal(0)) - reserved

    def snapshot(self) -> ModelOnlySnapshot:
        with _model_context():
            assets = set(self._positions)
            assets.update(s.request.asset for s in self._orders.values())
            positions = tuple(sorted((a, self._positions.get(a, Decimal(0))) for a in assets))
            available = tuple((a, self._available_position(a)) for a, _ in positions)
            open_orders = tuple(sorted(
                (oid, s.status, s.remaining) for oid, s in self._orders.items()
                if s.status in ("ACCEPTED", "PARTIAL")
            ))
            return ModelOnlySnapshot(
                self._cash, self._available_cash(), positions, available,
                open_orders, self._fills, len(self._actions), self._clock,
            )

    def _preflight(self, action: object) -> bool:
        sig = _signature(action)
        action_id = action.action_id
        if action_id in self._actions:
            if self._actions[action_id] != sig:
                raise ValueError("conflicting duplicate lifecycle action identity")
            return True  # Exact previously accepted replay: no second effect.
        if len(self._actions) >= _MAX_LIFECYCLE_EVENTS:
            raise ValueError("bounded modeled lifecycle event budget exhausted")
        at = _clock(action.at)
        if self._clock is not None and at < self._clock:
            raise ValueError("out-of-order modeled execution event clock")
        return False

    def _record(self, action: object) -> ModelOnlySnapshot:
        self._actions[action.action_id] = _signature(action)
        self._clock = _clock(action.at)
        return self.snapshot()

    def submit(self, intent: OrderIntent) -> ModelOnlySnapshot:
        if type(intent) is not OrderIntent:
            raise ValueError("untyped paper order intent")
        # Revalidate and detach the accepted order from caller-owned state.
        intent = replace(intent)
        if self._preflight(intent):
            return self.snapshot()
        if intent.order_id in self._orders:
            raise ValueError("order identity already submitted or terminal")
        if sum(s.status in ("ACCEPTED", "PARTIAL") for s in self._orders.values()) >= _MAX_OPEN_ORDERS:
            raise ValueError("bounded modeled open-order budget exhausted")
        with _model_context():
            required_cash = intent.fee_cap + (
                intent.qty * intent.limit_px if intent.side == "BUY" else Decimal(0))
            if required_cash > self._available_cash():
                raise ValueError("insufficient unreserved modeled cash")
            if intent.side == "SELL" and intent.qty > self._available_position(intent.asset):
                raise ValueError("insufficient unreserved modeled inventory")
            self._orders[intent.order_id] = _OrderState(intent, intent.qty, intent.fee_cap)
            return self._record(intent)

    def fill(self, execution: ModeledFill) -> ModelOnlySnapshot:
        if type(execution) is not ModeledFill:
            raise ValueError("untyped modeled execution receipt")
        execution = replace(execution)
        if self._preflight(execution):
            return self.snapshot()
        state = self._orders.get(execution.order_id)
        if state is None or state.status not in ("ACCEPTED", "PARTIAL"):
            raise ValueError("modeled fill references unknown or terminal order")
        with _model_context():
            order = state.request
            if (_clock(execution.at) < _clock(order.at)
                    or execution.qty > state.remaining
                    or execution.fee > state.fee_left):
                raise ValueError("unfunded, overfilled or out-of-order modeled execution")
            if (order.side == "BUY" and execution.px > order.limit_px
                    or order.side == "SELL" and execution.px < order.limit_px):
                raise ValueError("modeled fill violates hard order price limit")
            notional = execution.qty * execution.px
            impact = notional + execution.fee if order.side == "BUY" else execution.fee - notional
            new_cash = self._cash - impact
            new_qty = self._positions.get(order.asset, Decimal(0)) + (
                execution.qty if order.side == "BUY" else -execution.qty)
            if new_cash < 0 or new_cash >= _CAP or new_qty < 0 or new_qty >= _CAP:
                raise ValueError("modeled execution would create unfinanced cash/inventory")
            state.remaining -= execution.qty
            state.fee_left -= execution.fee
            state.status = "FILLED" if state.remaining == 0 else "PARTIAL"
            self._cash = new_cash
            self._positions[order.asset] = new_qty
            self._fills += 1
            return self._record(execution)

    def replace(self, replacement: ReplaceIntent) -> ModelOnlySnapshot:
        """Atomic hypothetical cancel/replace of *unfilled* remaining quantity.

        All previous partial fills stay executed in model holdings and cash.
        New exposure is reserved only if funds and shares remain feasible
        AFTER release of the old outstanding reservation. This is a model
        event, NOT a broker cancel/replace acknowledgement or order send.
        """
        if type(replacement) is not ReplaceIntent:
            raise ValueError("untyped modeled replacement intent")
        replacement = replace(replacement)
        if self._preflight(replacement):
            return self.snapshot()
        old = self._orders.get(replacement.old_order_id)
        if old is None or old.status not in ("ACCEPTED", "PARTIAL"):
            raise ValueError("replacement references unknown or terminal old order")
        if replacement.new_order_id in self._orders:
            raise ValueError("replacement new order identity already used")
        if _clock(replacement.at) < _clock(old.request.at):
            raise ValueError("replacement event predates old order")
        # Construct/validate the hypothetical successor *before* any state
        # mutation. Original instrument and side are immutable across replace.
        successor = OrderIntent(
            replacement.action_id, replacement.new_order_id,
            old.request.asset, old.request.side, replacement.remaining_qty,
            replacement.new_limit_px, replacement.new_fee_cap, replacement.at,
        )
        with _model_context():
            old_cash_reserved = old.fee_left + (
                old.request.limit_px * old.remaining
                if old.request.side == "BUY" else Decimal(0))
            free_if_old_released = self._available_cash() + old_cash_reserved
            new_cash_reserved = successor.fee_cap + (
                successor.limit_px * successor.qty
                if successor.side == "BUY" else Decimal(0))
            if new_cash_reserved > free_if_old_released:
                raise ValueError("replacement lacks unreserved modeled cash")
            if successor.side == "SELL" and (
                    successor.qty > self._available_position(successor.asset) + old.remaining):
                raise ValueError("replacement lacks unreserved modeled inventory")
            old.status = "REPLACED"
            self._orders[successor.order_id] = _OrderState(
                successor, successor.qty, successor.fee_cap)
            return self._record(replacement)

    def cancel(self, cancel: CancelIntent) -> ModelOnlySnapshot:
        if type(cancel) is not CancelIntent:
            raise ValueError("untyped modeled cancel intent")
        cancel = replace(cancel)
        if self._preflight(cancel):
            return self.snapshot()
        state = self._orders.get(cancel.order_id)
        if state is None or state.status not in ("ACCEPTED", "PARTIAL"):
            raise ValueError("modeled cancel references unknown or terminal order")
        if _clock(cancel.at) < _clock(state.request.at):
            raise ValueError("cancel event predates original intent")
        state.status = "CANCELLED"
        return self._record(cancel)
