"""P29 challenger: reconcile durable paper orders, fills and receivables."""
import pytest

from reflexive.research.paper_ledger import PaperLedger


T0 = "2026-11-11T14:59:00Z"
T1 = "2026-11-11T15:00:00Z"
T2 = "2026-11-12T15:00:00Z"


def _ticket(side, qty=2, order_id="o"):
    return {
        "mode": "paper_only", "order_id": order_id, "symbol": "SPY",
        "side": side, "quantity": qty, "limit_price": 100,
        "commission_bps": 2, "submitted_at": T0,
    }


def _buy(tmp_path):
    ledger = PaperLedger(tmp_path / "ledger.db")
    ledger.initialize(cash=1000)
    ledger.stage(_ticket("BUY"))
    ledger.fill(fill_id="f1", order_id="o", quantity=1,
                price=99, observed_at=T1)
    return ledger


def _sell(tmp_path):
    ledger = PaperLedger(tmp_path / "ledger.db")
    ledger.initialize(cash=100, positions={"SPY": 3})
    ledger.stage(_ticket("SELL"))
    ledger.fill(fill_id="f1", order_id="o", quantity=1,
                price=101, observed_at=T1, settles_at=T2)
    return ledger


def test_missing_fill_refuses_snapshot_and_new_ticket(tmp_path):
    ledger = _buy(tmp_path)
    ledger.conn.execute("DELETE FROM paper_fills")
    ledger.conn.commit()
    with pytest.raises(ValueError, match="paper fill totals"):
        ledger.snapshot()
    with pytest.raises(ValueError, match="paper fill totals"):
        ledger.stage(_ticket("BUY", 1, "new"))
    ledger.close()


@pytest.mark.parametrize("field,value", [
    ("price", 100.00001),
    ("commission", 0),
    ("quantity", 1.1),
    ("created_at", "2026-11-11T14:00:00+00:00"),
])
def test_forged_fill_economics_fail_closed(tmp_path, field, value):
    ledger = _buy(tmp_path)
    ledger.conn.execute(f"UPDATE paper_fills SET {field}=?", (value,))
    ledger.conn.commit()
    with pytest.raises(ValueError, match="paper fill"):
        ledger.snapshot()
    ledger.close()


def test_forged_order_fill_total_fails_closed(tmp_path):
    ledger = _buy(tmp_path)
    ledger.conn.execute("UPDATE paper_orders SET filled_quantity=0.9")
    ledger.conn.commit()
    with pytest.raises(ValueError, match="paper fill totals"):
        ledger.snapshot()
    ledger.close()


@pytest.mark.parametrize("op", ["delete", "amount", "settled", "date"])
def test_orphaned_or_tampered_sell_receivable_fails_closed(tmp_path, op):
    ledger = _sell(tmp_path)
    if op == "delete":
        ledger.conn.execute("DELETE FROM paper_settlements")
    elif op == "amount":
        ledger.conn.execute("UPDATE paper_settlements SET amount=1000")
    elif op == "settled":
        ledger.conn.execute("UPDATE paper_settlements SET settled=7")
    else:
        ledger.conn.execute(
            "UPDATE paper_settlements SET settles_at='2026-11-10T15:00:00+00:00'")
    ledger.conn.commit()
    with pytest.raises(ValueError, match="paper sell fill missing|paper settlement history"):
        ledger.snapshot()
    ledger.close()


def test_orphaned_fill_without_known_order_fails_closed(tmp_path):
    ledger = _buy(tmp_path)
    ledger.conn.execute("UPDATE paper_fills SET order_id='unknown'")
    ledger.conn.commit()
    with pytest.raises(ValueError, match="orphaned"):
        ledger.snapshot()
    ledger.close()


def test_valid_partial_cancellation_and_settlement_still_replay(tmp_path):
    buy = _buy(tmp_path)
    assert buy.cancel("o", cancelled_at="2026-11-11T15:01:00Z")
    assert buy.snapshot()["orders"][0]["state"] == "CANCELLED"
    assert buy.snapshot()["reserved_buy_cash"] == 0
    buy.close()

    sell = PaperLedger(tmp_path / "sell.db")
    sell.initialize(cash=100, positions={"SPY": 3})
    sell.stage(_ticket("SELL"))
    sell.fill(fill_id="f1", order_id="o", quantity=2,
              price=101, observed_at=T1, settles_at=T2)
    assert sell.snapshot()["orders"][0]["state"] == "FILLED"
    assert sell.settle(asof=T2) == pytest.approx(201.9596)
    assert sell.snapshot()["cash_settled"] == pytest.approx(301.9596)
    sell.close()
    reopened = PaperLedger(tmp_path / "sell.db")
    assert reopened.snapshot()["unsettled_sell_proceeds"] == 0
    reopened.close()
