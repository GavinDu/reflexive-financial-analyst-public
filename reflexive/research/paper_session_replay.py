"""Offline EOD decision-to-next-observed-session paper execution gate.

Actual venue actionability, first-known receipts, broker fills, intraday
price priority, and time-of-order submission are NOT attested. Each source
session is one user-provided EOD observation. No external IO or live orders.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from .paper_order_ledger import (
    CancelIntent, ModelOnlySnapshot, ModeledFill, OrderIntent,
    PaperOrderReservationLedger, ReplaceIntent, _clock, _id, _signature,
)


@dataclass(frozen=True, slots=True)
class SignalOrderIntent:
    """Modeled signal observed at a source bar, submitted next source bar."""

    signal_id: str
    decision_at: datetime
    order: OrderIntent

    def __post_init__(self) -> None:
        _id(self.signal_id, 'signal')
        _clock(self.decision_at)
        if type(self.order) is not OrderIntent:
            raise ValueError('model-only replay requires a typed limit order')


@dataclass(frozen=True, slots=True)
class SessionReplaySnapshot:
    account: ModelOnlySnapshot
    order_lineage: tuple[tuple[str, str, datetime, datetime], ...]
    modeled_source_sessions: int
    model_only: bool = True
    original_source_first_known_attested: bool = False
    broker_execution_allowed: bool = False
    promotion_authorized: bool = False

    def __post_init__(self) -> None:
        if (type(self.account) is not ModelOnlySnapshot
                or self.account.model_only is not True
                or self.account.source_first_known_attested is not False
                or self.account.broker_execution_allowed is not False
                or self.account.promotion_authorized is not False
                or self.model_only is not True
                or self.original_source_first_known_attested is not False
                or self.broker_execution_allowed is not False
                or self.promotion_authorized is not False):
            raise ValueError('forged model-only EOD source or broker permission')


class SourceSessionPaperReplay:
    """Conservative source-row EOD replay using actual model reservation API.

    Unlike intraday exchanges, this simplified EOD replay accepts fills only
    at an explicitly supplied EOD source timestamp. The ordered schedule is
    not signed first-known market data and may contain future assumed bars.
    The next source row is NOT necessarily the venue's actual next open.
    """

    def __init__(self, cash: Decimal, positions: dict[str, Decimal] | None = None,
                 *, source_sessions: tuple[datetime, ...]):
        if (type(source_sessions) is not tuple
                or not 2 <= len(source_sessions) <= 50000
                or any(type(s) is not datetime for s in source_sessions)):
            raise ValueError('EOD replay requires bounded aware source session tuple')
        sessions = tuple(_clock(s) for s in source_sessions)
        if (any(left >= right for left, right in zip(sessions, sessions[1:]))
                or len({s.date() for s in sessions}) != len(sessions)):
            raise ValueError('EOD replay requires one ordered source observation per UTC date')
        self._sessions = sessions
        self._at = {bar: pos for pos, bar in enumerate(sessions)}
        self._ledger = PaperOrderReservationLedger(cash, positions)
        self._signals: dict[str, tuple] = {}
        # Order lineage is retained for terminal orders and replacements;
        # a reused order ID is never authorized by a second signal.
        self._lineage: dict[str, tuple[str, datetime, datetime]] = {}

    def snapshot(self) -> SessionReplaySnapshot:
        lines = tuple(sorted((oid, sid, decision, first)
                             for oid, (sid, decision, first) in self._lineage.items()))
        return SessionReplaySnapshot(self._ledger.snapshot(), lines, len(self._sessions))

    def _source_pos(self, when: datetime) -> int:
        at = self._at.get(_clock(when))
        if at is None:
            raise ValueError('EOD event clock is not an exact observed source session')
        return at

    def submit(self, intent: SignalOrderIntent) -> SessionReplaySnapshot:
        if type(intent) is not SignalOrderIntent:
            raise ValueError('EOD replay requires typed signal-to-order intent')
        # A duplicate signal is valid only for a *byte-identical* payload,
        # including its underlying order (no change of decision clock).
        sig = (intent.signal_id, _clock(intent.decision_at), _signature(intent.order))
        previous = self._signals.get(intent.signal_id)
        if previous is not None:
            if previous != sig:
                raise ValueError('conflicting signal replay identity or clock')
            return self.snapshot()
        if intent.order.order_id in self._lineage:
            raise ValueError('source replay order ID was already used')
        decision_pos = self._source_pos(intent.decision_at)
        if decision_pos + 1 >= len(self._sessions):
            raise ValueError('no observed successor session after signal decision')
        expected = self._sessions[decision_pos + 1]
        if _clock(intent.order.at) != expected:
            raise ValueError('modeled EOD order must start exactly on next observed source session')
        # Underlying budget/identity/clock check happens before any new
        # signal or lineage records are committed.
        self._ledger.submit(intent.order)
        self._signals[intent.signal_id] = sig
        self._lineage[intent.order.order_id] = (
            intent.signal_id, _clock(intent.decision_at), expected)
        return self.snapshot()

    def fill(self, receipt: ModeledFill) -> SessionReplaySnapshot:
        if type(receipt) is not ModeledFill:
            raise ValueError('EOD replay requires typed modeled fill')
        pos = self._source_pos(receipt.at)
        entry = self._lineage.get(receipt.order_id)
        if entry is None:
            raise ValueError('modeled EOD fill has no accepted decision lineage')
        if self._sessions[pos] < entry[2]:
            raise ValueError('modeled fill precedes first observed successor source bar')
        self._ledger.fill(receipt)
        return self.snapshot()

    def cancel(self, cancel: CancelIntent) -> SessionReplaySnapshot:
        if type(cancel) is not CancelIntent:
            raise ValueError('EOD replay requires typed cancel')
        self._source_pos(cancel.at)
        if cancel.order_id not in self._lineage:
            raise ValueError('cancel has no accepted decision lineage')
        self._ledger.cancel(cancel)
        return self.snapshot()

    def replace(self, replacement: ReplaceIntent) -> SessionReplaySnapshot:
        if type(replacement) is not ReplaceIntent:
            raise ValueError('EOD replay requires typed replacement')
        self._source_pos(replacement.at)
        old = self._lineage.get(replacement.old_order_id)
        if old is None:
            raise ValueError('replacement has no accepted decision lineage')
        if (replacement.new_order_id in self._lineage
                and replacement.action_id not in self._ledger._actions):
            raise ValueError('replacement reuses an existing order identity')
        # The inherited ledger performs atomic reserve preflight. Keep
        # lineage unchanged if its replacement fails.
        self._ledger.replace(replacement)
        if replacement.new_order_id not in self._lineage:
            self._lineage[replacement.new_order_id] = old
        return self.snapshot()
