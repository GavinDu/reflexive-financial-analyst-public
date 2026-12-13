"""Fail-closed callback sequencing for an offline Nautilus reference replay.

This controller does not submit native orders. A backtest adapter must bind the
actual client order ID before submission, pass native fill/account witnesses,
and qualify its own callback ordering. No venue or settlement claims follow.
"""
from __future__ import annotations

from datetime import UTC, datetime

from .execution_schedule import CloseMark, build_reference_schedule
from .execution_sizing import OrderIntent


class ReferenceSequence:
    """Complete marks, one outstanding order, full fill before next submission."""

    def __init__(self, *, sessions, symbols, marks, targets_ppm,
                 starting_cash_cents, cost_bps, reserved_cash_cents=0):
        self.reference = build_reference_schedule(
            sessions=sessions, symbols=symbols, marks=marks, targets_ppm=targets_ppm,
            starting_cash_cents=starting_cash_cents, cost_bps=cost_bps,
            reserved_cash_cents=reserved_cash_cents,
        )
        if any('.' in s for s in symbols):
            raise ValueError('reference sequence unsupported Nautilus symbol')
        self._cash = starting_cash_cents
        self._reserve = reserved_cash_cents
        self._shares = dict.fromkeys(symbols, 0)
        self._index = 0
        self._marks = set()
        self._cursor = 0
        self._pending: str | None = None
        self._seen_ids: set[str] = set()
        self._failed = False
        self._finished = False

    def _fail(self, reason: str):
        self._failed = True
        raise ValueError(f'reference sequence {reason}')

    def _active(self):
        if self._failed or self._finished:
            self._fail('is terminal')

    def _row(self):
        return self.reference.sessions[self._index]

    def _orders(self):
        plan = self._row().plan
        return plan.orders if plan is not None else ()

    def _advance(self):
        row = self._row()
        if self._cash != row.cash_cents or self._shares != dict(row.shares):
            self._fail('internal account mismatch')
        self._index += 1
        self._marks.clear()
        self._cursor = 0

    def observe_mark(self, mark: CloseMark) -> None:
        self._active()
        if self._index == len(self.reference.sessions):
            self._fail('extra source mark')
        row = self._row()
        prices = dict(row.marks_cents)
        if (type(mark) is not CloseMark or type(mark.session) is not datetime
                or mark.session.tzinfo is not UTC or mark.session != row.session
                or type(mark.symbol) is not str or mark.symbol not in prices
                or mark.symbol in self._marks or type(mark.price_cents) is not int
                or mark.price_cents != prices[mark.symbol]):
            self._fail('invalid, duplicate or out-of-order source mark')
        self._marks.add(mark.symbol)
        if len(self._marks) == len(prices) and not self._orders():
            self._advance()

    def next_intent(self) -> OrderIntent | None:
        """Peek without submitting or consuming an intent."""
        self._active()
        if (self._index == len(self.reference.sessions) or self._pending is not None
                or len(self._marks) != len(self._row().marks_cents)):
            return None
        return self._orders()[self._cursor]

    def _check_account(self, cash_cents, free_cash_cents, shares):
        if (type(cash_cents) is not int or type(free_cash_cents) is not int
                or cash_cents != self._cash or free_cash_cents != self._cash
                or type(shares) is not dict or set(shares) != set(self._shares)
                or any(type(v) is not int for v in shares.values())
                or shares != self._shares):
            self._fail('native account witness mismatch')

    def register_submission(self, client_order_id: str, *, cash_cents: int,
                            free_cash_cents: int, shares: dict[str, int]) -> OrderIntent:
        """Bind a unique native order ID before passing the order to the engine."""
        intent = self.next_intent()
        if (intent is None or type(client_order_id) is not str or not client_order_id.strip()
                or client_order_id in self._seen_ids):
            self._fail('submission not eligible')
        self._check_account(cash_cents, free_cash_cents, shares)
        self._pending = client_order_id
        self._seen_ids.add(client_order_id)
        return intent

    def acknowledge_fill(self, client_order_id: str, *, session: datetime,
                         symbol: str, signed_quantity: int, price_cents: int,
                         fee_cents: int) -> None:
        """Consume exactly one complete matching fill; partials fail closed."""
        self._active()
        if self._pending is None or type(client_order_id) is not str or client_order_id != self._pending:
            self._fail('unexpected fill identity')
        intent = self._orders()[self._cursor]
        if (type(session) is not datetime or session.tzinfo is not UTC or session != self._row().session
                or type(symbol) is not str or symbol != intent.symbol
                or any(type(v) is not int for v in (signed_quantity, price_cents, fee_cents))
                or (signed_quantity, price_cents, fee_cents) != (intent.signed_quantity, intent.price_cents, intent.fee_cents)):
            self._fail('fill terms mismatch')
        self._cash -= signed_quantity * price_cents + fee_cents
        self._shares[symbol] += signed_quantity
        if self._cash < self._reserve or self._shares[symbol] < 0:
            self._fail('cash or inventory deficit')
        self._pending = None
        self._cursor += 1
        if self._cursor == len(self._orders()):
            self._advance()

    def reject(self, client_order_id: str) -> None:
        """Any native rejection/cancellation/denial invalidates this replay."""
        self._active()
        self._fail(f'native rejection or cancellation: {client_order_id}')

    def finish(self, *, cash_cents: int, free_cash_cents: int, shares: dict[str, int]) -> dict:
        self._active()
        if self._index != len(self.reference.sessions) or self._pending is not None:
            self._fail('incomplete replay')
        self._check_account(cash_cents, free_cash_cents, shares)
        self._finished = True
        return {
            'modeled_callback_sequence_matched': True,
            'matched_sessions': self._index, 'matched_orders': len(self._seen_ids),
            'native_execution_attested': False, 'settlement_attested': False,
            'source_truth_attested': False, 'parity_certified': False,
            'broker_execution_allowed': False, 'promotion_authorized': False,
        }
