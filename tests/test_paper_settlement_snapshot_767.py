"""Pending-cash evidence must be internally consistent in both model views."""
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from reflexive.research.paper_cash_settlement import (
    SettlementAwarePaperLedger,
    SettlementIntent,
)
from reflexive.research.paper_order_ledger import ModeledFill, OrderIntent
from reflexive.research.paper_session_replay import (
    SignalOrderIntent,
    SourceSessionPaperReplay,
)

D = Decimal
BARS = tuple(datetime(2026, 11, 16, 16, tzinfo=UTC) + timedelta(days=i) for i in range(4))


def view(kind):
    intent = OrderIntent('submit', 'order', 'SPY', 'SELL', D('2'), D('100'), D('0'), BARS[1])
    if kind == 'settlement':
        ledger = SettlementAwarePaperLedger(D('5'), {'SPY': D('2')}, source_sessions=BARS)
        ledger.submit(intent)
    else:
        ledger = SourceSessionPaperReplay(D('5'), {'SPY': D('2')}, source_sessions=BARS,
                                          settlement_lag_source_sessions=1)
        ledger.submit(SignalOrderIntent('signal', BARS[0], intent))
    for name in ('fill-a', 'fill-b'):
        ledger.fill(ModeledFill(name, 'order', D('1'), D('100'), D('0'), BARS[1]))
    if kind == 'settlement':
        return ledger, ledger.settlement_view(), 'pending'
    return ledger, ledger.snapshot(), 'pending_settlements'


@pytest.mark.parametrize('kind', ['settlement', 'replay'])
@pytest.mark.parametrize('case', ['duplicate', 'invalid_id', 'naive_clock', 'mutable_rows',
                                  'cash_gap', 'wrong_total', 'fill_count'])
def test_contradictory_pending_snapshot_refused(kind, case):
    _, snapshot, field = view(kind)
    a, b = getattr(snapshot, field)
    changes = {
        'duplicate': {field: (a, a)},
        'invalid_id': {field: (('bad id', a[1], a[2]), b)},
        'naive_clock': {field: ((a[0], a[1].replace(tzinfo=None), a[2]), b)},
        'mutable_rows': {field: [a, b]},
        'cash_gap': {'account': replace(snapshot.account, available_cash=D('205'))},
        'wrong_total': {'unsettled_positive_sell_cash': D('199')},
        'fill_count': {'account': replace(snapshot.account, filled_event_count=1)},
    }
    with pytest.raises(ValueError):
        replace(snapshot, **changes[case])


@pytest.mark.parametrize('lag', [True, 0, 6])
def test_settlement_view_rejects_invalid_lag(lag):
    _, snapshot, _ = view('settlement')
    with pytest.raises(ValueError, match='lag'):
        replace(snapshot, settlement_lag_source_sessions=lag)


@pytest.mark.parametrize('kind', ['settlement', 'replay'])
def test_valid_due_credit_is_withheld_then_released(kind):
    ledger, snapshot, field = view(kind)
    assert snapshot.account.modeled_cash == D('205')
    assert snapshot.account.available_cash == D('5')
    assert snapshot.unsettled_positive_sell_cash == D('200')
    assert len(getattr(snapshot, field)) == 2
    ledger.settle(SettlementIntent('settle', BARS[2]))
    after = ledger.settlement_view() if kind == 'settlement' else ledger.snapshot()
    assert after.account.available_cash == D('205')
    assert after.unsettled_positive_sell_cash == 0
    assert getattr(after, field) == ()
    assert after.broker_execution_allowed is False
