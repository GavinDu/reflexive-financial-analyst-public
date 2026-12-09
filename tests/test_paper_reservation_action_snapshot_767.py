"""Regression: caller mutation must not rewrite model-only accepted actions."""
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal as D

import pytest

from reflexive.research.paper_cash_settlement import (
    SettlementAwarePaperLedger,
    SettlementIntent,
)
from reflexive.research.paper_order_ledger import (
    CancelIntent,
    ModeledFill,
    OrderIntent,
    PaperOrderReservationLedger,
    ReplaceIntent,
)

T0 = datetime(2026, 11, 16, 16, tzinfo=UTC)
T1 = T0 + timedelta(days=1)


def order(side="BUY", qty="1", limit="80", fee="5"):
    return OrderIntent("submit-1", "order-1", "SPY", side, D(qty), D(limit), D(fee), T0)


def fill():
    return ModeledFill("fill-1", "order-1", D(1), D(80), D(2), T0)


@pytest.mark.parametrize("field,value", [
    ("limit_px", D(1)), ("side", "SELL"), ("asset", "TLT"),
])
def test_accepted_buy_is_not_aliased_to_caller(field, value):
    ledger = PaperOrderReservationLedger(D(100))
    original = order()
    accepted = ledger.submit(original)
    object.__setattr__(original, field, value)
    assert ledger.snapshot() == accepted
    assert ledger.snapshot().available_cash == D(15)
    with pytest.raises(ValueError, match="cash"):
        ledger.submit(OrderIntent("submit-2", "order-2", "TLT", "BUY",
                                  D(1), D(16), D(0), T0))
    with pytest.raises(ValueError, match="conflicting duplicate"):
        ledger.submit(original)
    assert ledger.snapshot() == accepted
    assert ledger.fill(fill()).modeled_cash == D(18)


def test_accepted_sell_keeps_original_inventory_reservation():
    ledger = PaperOrderReservationLedger(D(100), {"SPY": D(1)})
    original = order(side="SELL")
    accepted = ledger.submit(original)
    object.__setattr__(original, "asset", "TLT")
    assert ledger.snapshot() == accepted
    with pytest.raises(ValueError, match="inventory"):
        ledger.submit(OrderIntent("submit-2", "order-2", "SPY", "SELL",
                                  D(1), D(80), D(0), T0))


@pytest.mark.parametrize("field,value", [
    ("qty", D(-1)), ("px", D(-1)), ("fee", D(-2)),
    ("action_id", ""),
])
def test_invalid_mutated_fill_rejected_without_state_change(field, value):
    ledger = PaperOrderReservationLedger(D(100))
    ledger.submit(order())
    before = ledger.snapshot()
    receipt = fill()
    object.__setattr__(receipt, field, value)
    with pytest.raises(ValueError, match="invalid"):
        ledger.fill(receipt)
    assert ledger.snapshot() == before


def test_invalid_mutated_order_rejected_before_reservation():
    ledger = PaperOrderReservationLedger(D(100))
    original = order()
    object.__setattr__(original, "side", "INVALID")
    before = ledger.snapshot()
    with pytest.raises(ValueError, match="side"):
        ledger.submit(original)
    assert ledger.snapshot() == before


@pytest.mark.parametrize("operation,action", [
    ("cancel", CancelIntent("cancel-1", "order-1", T0)),
    ("replace", ReplaceIntent("replace-1", "order-1", "order-2",
                              D(1), D(75), D(1), T0)),
])
def test_cancel_and_replace_revalidate_action_identity(operation, action):
    ledger = PaperOrderReservationLedger(D(100))
    ledger.submit(order())
    before = ledger.snapshot()
    object.__setattr__(action, "action_id", "")
    with pytest.raises(ValueError, match="invalid"):
        getattr(ledger, operation)(action)
    assert ledger.snapshot() == before


def test_settlement_preserves_original_sell_and_rejects_mutated_receipts():
    ledger = SettlementAwarePaperLedger(D(5), {"SPY": D(1)}, source_sessions=(T0, T1))
    original = order(side="SELL")
    ledger.submit(original)
    object.__setattr__(original, "side", "BUY")
    before = ledger.settlement_view()
    invalid = replace(fill(), action_id="bad-fill")
    object.__setattr__(invalid, "fee", D(-2))
    with pytest.raises(ValueError, match="invalid"):
        ledger.fill(invalid)
    assert ledger.settlement_view() == before
    ledger.fill(fill())
    pending = ledger.settlement_view()
    assert pending.account.modeled_cash == D(83)
    assert pending.account.available_cash == D(5)
    assert pending.unsettled_positive_sell_cash == D(78)
    invalid_settle = SettlementIntent("settle-1", T1)
    object.__setattr__(invalid_settle, "action_id", "")
    with pytest.raises(ValueError, match="invalid"):
        ledger.settle(invalid_settle)
    assert ledger.settlement_view() == pending
    settled = ledger.settle(SettlementIntent("settle-1", T1))
    assert settled.available_cash == D(83)
    assert settled.broker_execution_allowed is False
