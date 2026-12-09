"""Regression for revalidation at the source-session replay boundary."""
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal as D

import pytest

from reflexive.research.paper_cash_settlement import SettlementIntent
from reflexive.research.paper_order_ledger import (
    CancelIntent,
    ModeledFill,
    OrderIntent,
    ReplaceIntent,
)
from reflexive.research.paper_session_replay import (
    SignalOrderIntent,
    SourceSessionPaperReplay,
)

BARS = tuple(datetime(2026, 11, 16, 16, tzinfo=UTC) + timedelta(days=i) for i in range(4))


def book():
    return SourceSessionPaperReplay(D(5), {'SPY': D(2)}, source_sessions=BARS,
                                    settlement_lag_source_sessions=1)


def signal():
    return SignalOrderIntent('signal-1', BARS[0], OrderIntent(
        'submit-1', 'order-1', 'SPY', 'SELL', D(2), D(80), D(5), BARS[1]))


def fill():
    return ModeledFill('fill-1', 'order-1', D(1), D(80), D(2), BARS[1])


@pytest.mark.parametrize('bad', ['', 'with space', True, None, []])
def test_invalid_signal_identity_does_not_create_lineage(bad):
    ledger = book()
    intent = signal()
    object.__setattr__(intent, 'signal_id', bad)
    before = ledger.snapshot()
    with pytest.raises(ValueError, match='signal identity'):
        ledger.submit(intent)
    assert ledger.snapshot() == before


@pytest.mark.parametrize('bad', [None, 'not an order', {'qty': 2}])
def test_invalid_nested_order_fails_with_typed_validation(bad):
    ledger = book()
    intent = signal()
    object.__setattr__(intent, 'order', bad)
    before = ledger.snapshot()
    with pytest.raises(ValueError, match='typed limit order'):
        ledger.submit(intent)
    assert ledger.snapshot() == before


@pytest.mark.parametrize('field,value', [('qty', D(-2)), ('action_id', ''), ('side', 'SHORT')])
def test_nested_order_is_revalidated_before_lineage_commit(field, value):
    ledger = book()
    intent = signal()
    object.__setattr__(intent.order, field, value)
    before = ledger.snapshot()
    with pytest.raises(ValueError):
        ledger.submit(intent)
    assert ledger.snapshot() == before


def test_replay_detaches_accepted_order_and_preserves_retry_contract():
    ledger = book()
    intent = signal()
    accepted = ledger.submit(intent)
    object.__setattr__(intent.order, 'side', 'BUY')
    assert ledger.snapshot() == accepted
    with pytest.raises(ValueError, match='conflicting signal'):
        ledger.submit(intent)
    assert ledger.submit(signal()) == accepted
    filled = ledger.fill(fill())
    assert filled.account.modeled_cash == D(83)
    assert filled.account.available_cash == D(2)
    assert filled.unsettled_positive_sell_cash == D(78)
    assert ledger.fill(fill()) == filled
    successor = ReplaceIntent('replace-1', 'order-1', 'order-2', D(1), D(80), D(0), BARS[2])
    replaced = ledger.replace(successor)
    assert replaced.order_lineage == (
        ('order-1', 'signal-1', BARS[0], BARS[1]),
        ('order-2', 'signal-1', BARS[0], BARS[1]))
    assert replaced.account.available_cash == D(5)
    assert ledger.replace(successor) == replaced
    settled = ledger.settle(SettlementIntent('settle-1', BARS[2]))
    assert settled.account.available_cash == D(83)
    assert not settled.pending_settlements
    cancelled = ledger.cancel(CancelIntent('cancel-1', 'order-2', BARS[3]))
    assert cancelled.account.available_cash == D(83)
    assert cancelled.broker_execution_allowed is False
    assert cancelled.promotion_authorized is False


def test_invalid_nested_retry_cannot_bypass_validation():
    ledger = book()
    accepted = ledger.submit(signal())
    invalid = replace(signal())
    object.__setattr__(invalid.order, 'fee_cap', D(-1))
    with pytest.raises(ValueError, match='invalid typed Decimal'):
        ledger.submit(invalid)
    assert ledger.snapshot() == accepted
