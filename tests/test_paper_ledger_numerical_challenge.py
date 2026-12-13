"""Principal-quant P28: the transactional paper ledger must fail closed."""
import pytest

from reflexive.research.paper_ledger import PaperLedger

STAGE = "2026-11-11T14:59:00Z"
FILL = "2026-11-11T15:00:00Z"
SETTLE = "2026-11-12T15:00:00Z"


def ticket(name="o", side="SELL", qty=1, price=1):
    return {"mode": "paper_only", "order_id": name, "symbol": "SPY",
            "side": side, "quantity": qty, "limit_price": price,
            "commission_bps": 0, "submitted_at": STAGE}


def ledger(tmp_path, *, cash=1, positions=None):
    db = PaperLedger(tmp_path / "paper.db")
    db.initialize(cash=cash, positions=positions)
    return db


def test_subcent_buy_overdraft_cannot_be_staged(tmp_path):
    db = ledger(tmp_path)
    with pytest.raises(ValueError, match="insufficient settled"):
        db.stage(ticket(side="BUY", qty=1 + 5e-9))
    assert db.snapshot()["orders"] == []
    assert db.snapshot()["latest_event_at"] is None
    db.close()


def test_subnanoshare_oversell_cannot_be_staged(tmp_path):
    db = ledger(tmp_path, positions={"SPY": 1})
    with pytest.raises(ValueError, match="unreserved long"):
        db.stage(ticket(qty=1 + 5e-11))
    assert db.snapshot()["orders"] == []
    db.close()


def test_small_positive_remainder_must_not_be_marked_filled(tmp_path):
    db = ledger(tmp_path, positions={"SPY": 1})
    assert db.stage(ticket())
    assert db.fill(fill_id="partial", order_id="o", quantity=1 - 5e-10,
                   price=1, observed_at=FILL, settles_at=SETTLE)
    order = db.snapshot()["orders"][0]
    assert order["state"] == "OPEN"
    assert order["filled_quantity"] < order["quantity"]
    assert db.snapshot()["broker_execution_allowed"] is False
    db.close()


def test_tiny_overfill_fails_atomically(tmp_path):
    db = ledger(tmp_path, positions={"SPY": 1})
    db.stage(ticket())
    before = db.snapshot()
    with pytest.raises(ValueError, match="exceeds outstanding"):
        db.fill(fill_id="over", order_id="o", quantity=1 + 5e-10,
                price=1, observed_at=FILL, settles_at=SETTLE)
    assert db.snapshot() == before
    db.close()


def test_small_negative_cash_not_hidden_by_old_tolerance(tmp_path):
    db = ledger(tmp_path)
    db.conn.execute("UPDATE paper_account SET cash=?", (-5e-9,))
    db.conn.commit()
    with pytest.raises(ValueError, match="unreconciled paper account cash"):
        db.snapshot()
    db.close()


def test_small_reserved_cash_tamper_is_rejected(tmp_path):
    db = ledger(tmp_path, cash=1000)
    db.stage(ticket(side="BUY", qty=100))
    db.conn.execute("UPDATE paper_account SET reserved_cash=reserved_cash+?", (5e-7,))
    db.conn.commit()
    with pytest.raises(ValueError, match="reservations do not reconcile"):
        db.snapshot()
    db.close()


def test_unrelated_oversold_open_ticket_blocks_other_order(tmp_path):
    db = ledger(tmp_path, cash=1000, positions={"SPY": 1})
    db.stage(ticket(qty=0.5))
    db.conn.execute("UPDATE paper_orders SET quantity=1.5 WHERE order_id='o'")
    db.conn.commit()
    with pytest.raises(ValueError, match="outstanding sells exceed"):
        db.snapshot()
    with pytest.raises(ValueError, match="outstanding sells exceed"):
        db.stage(ticket("new", side="BUY", qty=1))
    db.close()


def test_exact_sell_fill_settlement_still_valid(tmp_path):
    db = ledger(tmp_path, cash=100, positions={"SPY": 1})
    db.stage(ticket())
    db.fill(fill_id="f", order_id="o", quantity=1, price=1,
            observed_at=FILL, settles_at=SETTLE)
    state = db.snapshot()
    assert state["orders"][0]["state"] == "FILLED"
    assert state["positions"]["SPY"] == 0
    assert state["cash_settled"] == 100
    assert state["unsettled_sell_proceeds"] == 1
    assert db.settle(asof=SETTLE) == 1
    assert db.snapshot()["cash_settled"] == 101
    assert db.snapshot()["broker_execution_allowed"] is False
    db.close()


def test_partial_buy_cancel_derives_exact_zero_not_float_residue(tmp_path):
    db = ledger(tmp_path, cash=1000)
    assert db.stage({"mode": "paper_only", "order_id": "b", "symbol": "SPY",
                     "side": "BUY", "quantity": 5, "limit_price": 100,
                     "commission_bps": 2, "submitted_at": STAGE})
    assert db.fill(fill_id="part", order_id="b", quantity=2,
                   price=99, observed_at=FILL)
    assert db.snapshot()["reserved_buy_cash"] == pytest.approx(300.06)
    assert db.cancel("b", cancelled_at="2026-11-11T15:01:00Z")
    assert db.snapshot()["reserved_buy_cash"] == 0
    assert db.snapshot()["available_buy_cash"] == pytest.approx(
        1000 - 198 - 0.0396)
    db.close()


def test_last_full_buy_fill_rebuilds_exact_zero_reservation(tmp_path):
    db = ledger(tmp_path, cash=1000)
    assert db.stage({"mode": "paper_only", "order_id": "b", "symbol": "SPY",
                     "side": "BUY", "quantity": 5, "limit_price": 100,
                     "commission_bps": 2, "submitted_at": STAGE})
    assert db.fill(fill_id="all", order_id="b", quantity=5,
                   price=99, observed_at=FILL)
    assert db.snapshot()["orders"][0]["state"] == "FILLED"
    assert db.snapshot()["reserved_buy_cash"] == 0
    assert db.snapshot()["positions"]["SPY"] == 5
    db.close()
