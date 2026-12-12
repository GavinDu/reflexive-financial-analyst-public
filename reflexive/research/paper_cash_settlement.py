"""Source-session delayed cash *availability* for an offline paper model.

This is not a broker cash balance, a settlement-service receipt, source-PIT
attestation, exchange calendar, nor live/paper trading approval. The session
schedule and fill events are unverified caller-supplied MODEL inputs.

The original PaperOrderReservationLedger remains unchanged: this opt-in
model excludes pending positive SELL credits from buying power until an
explicit source-session-settlement event is accepted. Modeled PnL cash can
include an unsettled receivable; it is not custodied/settled cash.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from itertools import pairwise

from .decimal_context import decimal_context
from .paper_order_ledger import (
    ModeledFill,
    ModelOnlySnapshot,
    PaperOrderReservationLedger,
    _clock,
    _id,
    _money,
)


def _validate_pending_settlement_snapshot(
    account: ModelOnlySnapshot,
    pending: tuple[tuple[str, datetime, Decimal], ...],
    unsettled: Decimal,
) -> None:
    """Validate the internal consistency of a model-only pending-cash view."""
    if type(account) is not ModelOnlySnapshot:
        raise ValueError("invalid model-only settlement account snapshot")
    if type(pending) is not tuple or len(pending) > 10000:
        raise ValueError("invalid modeled pending settlement rows")
    modeled_cash = _money(account.modeled_cash, "snapshot modeled cash", positive=False)
    available_cash = _money(account.available_cash, "snapshot available cash", positive=False)
    total_due = _money(unsettled, "unsettled positive sell cash", positive=False)
    if modeled_cash < 0 or available_cash < 0 or total_due < 0:
        raise ValueError("invalid negative modeled settlement cash")
    seen = set()
    with decimal_context() as ctx:
        ctx.prec = 128
        total = Decimal(0)
        for entry in pending:
            if type(entry) is not tuple or len(entry) != 3:
                raise ValueError("invalid modeled pending settlement row")
            fill_id = _id(entry[0], "settlement fill")
            _clock(entry[1])
            amount = _money(entry[2], "pending settlement cash", positive=True)
            if fill_id in seen:
                raise ValueError("duplicate modeled pending settlement identity")
            seen.add(fill_id)
            total += amount
        if total != total_due:
            raise ValueError("inconsistent pending settlement cash total")
        if available_cash + total_due > modeled_cash:
            raise ValueError("pending settlement cash creates an impossible available-cash view")
    if type(account.filled_event_count) is not int or account.filled_event_count < len(pending):
        raise ValueError("pending settlement rows exceed accepted fill event count")


@dataclass(frozen=True, slots=True)
class SettlementIntent:
    """Hypothetical explicit source-bar settlement receipt, no external IO."""

    action_id: str
    at: datetime

    def __post_init__(self) -> None:
        _id(self.action_id, "settlement action")
        _clock(self.at)


@dataclass(frozen=True, slots=True)
class SettlementModelView:
    """Defensive value snapshot. Cash receivable is never broker evidence."""

    account: ModelOnlySnapshot
    pending: tuple[tuple[str, datetime, Decimal], ...]
    unsettled_positive_sell_cash: Decimal
    settlement_lag_source_sessions: int
    model_only: bool = True
    source_first_known_attested: bool = False
    broker_execution_allowed: bool = False
    promotion_authorized: bool = False

    def __post_init__(self) -> None:
        if (type(self.account) is not ModelOnlySnapshot
                or self.account.model_only is not True
                or self.account.broker_execution_allowed is not False
                or self.account.source_first_known_attested is not False
                or self.account.promotion_authorized is not False
                or self.model_only is not True
                or self.source_first_known_attested is not False
                or self.broker_execution_allowed is not False
                or self.promotion_authorized is not False):
            raise ValueError("forged model-only cash/settlement authority")
        _validate_pending_settlement_snapshot(
            self.account, self.pending, self.unsettled_positive_sell_cash
        )
        if (type(self.settlement_lag_source_sessions) is not int
                or not 1 <= self.settlement_lag_source_sessions <= 5):
            raise ValueError("invalid settlement lag")


class SettlementAwarePaperLedger(PaperOrderReservationLedger):
    """Opt-in conservative EOD source-row settlement of modeled SELL credits.

    A future EOD row in the caller's schedule is NOT evidence that a venue
    session actually opened, that the price was first known, or that a
    depository settled funds. Only explicit settle() releases buying power.
    """

    def __init__(self, cash: Decimal, positions: dict[str, Decimal] | None = None,
                 *, source_sessions: tuple[datetime, ...],
                 settlement_lag_source_sessions: int = 1) -> None:
        if (type(settlement_lag_source_sessions) is not int
                or not 1 <= settlement_lag_source_sessions <= 5):
            raise ValueError("settlement requires bounded positive source-session lag")
        if (type(source_sessions) is not tuple
                or not 2 <= len(source_sessions) <= 50000
                or any(type(s) is not datetime for s in source_sessions)):
            raise ValueError("settlement requires bounded exact source-session clocks")
        sessions = tuple(_clock(s) for s in source_sessions)
        if (any(left >= right for left, right in pairwise(sessions))
                or len({s.date() for s in sessions}) != len(sessions)):
            raise ValueError("settlement source rows must be unique increasing EOD sessions")
        super().__init__(cash, positions)
        self._source_sessions = sessions
        self._source_positions = {s: i for i, s in enumerate(sessions)}
        self._settlement_lag = settlement_lag_source_sessions
        self._unsettled: dict[str, tuple[datetime, Decimal]] = {}

    def _available_cash(self) -> Decimal:
        with decimal_context() as ctx:
            ctx.prec = 128
            old_available = super()._available_cash()
            unsettled = sum((amount for _, amount in self._unsettled.values()),
                            Decimal(0))
            return old_available - unsettled

    def fill(self, execution: ModeledFill) -> ModelOnlySnapshot:
        if type(execution) is not ModeledFill:
            raise ValueError("untyped modeled settlement fill")
        execution.__post_init__()
        # Already accepted retry cannot create a second unsettled credit.
        # The parent validates the exact original typed action signature.
        if execution.action_id in self._actions:
            return super().fill(execution)
        state = self._orders.get(execution.order_id)
        credit = Decimal(0)
        due = None
        if state is not None and state.request.side == "SELL":
            bar = _clock(execution.at)
            pos = self._source_positions.get(bar)
            if pos is None:
                raise ValueError("modeled SELL fill clock not an exact EOD source session")
            due_pos = pos + self._settlement_lag
            if due_pos >= len(self._source_sessions):
                raise ValueError("modeled SELL has no complete future settlement source row")
            due = self._source_sessions[due_pos]
            with decimal_context() as ctx:
                ctx.prec = 128
                net = execution.qty * execution.px - execution.fee
                if net > 0:
                    credit = net
                    _money(credit, "unsettled modeled SELL credit", positive=True)
        # Parent mutates only if order/fee/quantity/clock/limit/buying-power
        # validation passes; our source/settlement checks above are preflight.
        super().fill(execution)
        if due is not None and credit > 0:
            self._unsettled[execution.action_id] = (due, credit)
        return self.snapshot()

    def settle(self, receipt: SettlementIntent) -> ModelOnlySnapshot:
        if type(receipt) is not SettlementIntent:
            raise ValueError("untyped modeled settlement receipt")
        receipt.__post_init__()
        if self._preflight(receipt):
            return self.snapshot()
        now = _clock(receipt.at)
        if now not in self._source_positions:
            raise ValueError("settlement requires an exact observed modeled source session")
        releasable = [fill_id for fill_id, (due, _) in self._unsettled.items()
                      if due <= now]
        if not releasable:
            raise ValueError("no matured modeled SELL credits to settle")
        for fill_id in releasable:
            del self._unsettled[fill_id]
        return self._record(receipt)

    def settlement_view(self) -> SettlementModelView:
        with decimal_context() as ctx:
            ctx.prec = 128
            pending = tuple(sorted((fid, due, amount)
                                   for fid, (due, amount) in self._unsettled.items()))
            amount = sum((value for _, _, value in pending), Decimal(0))
            return SettlementModelView(
                self.snapshot(), pending, amount, self._settlement_lag)
