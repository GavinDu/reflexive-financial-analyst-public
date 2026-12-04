"""P32 challenger: an opening paper book must reconcile all subsequent cashflows."""
import sqlite3

import pytest

from reflexive.research.paper_ledger import PaperLedger


T0 = "2026-11-11T14:59:00Z"
T1 = "2026-11-11T15:00:00Z"
T2 = "2026-11-12T15:00:00Z"


def _ticket(oid, side, symbol, qty, limit=100):
    return {"mode": "paper_only", "order_id": oid, "symbol": symbol,
            "side": side, "quantity": qty, "limit_price": limit,
            "commission_bps": 2, "submitted_at": T0}


def _ledger(tmp_path):
    db = PaperLedger(tmp_path / "book.db")
    db.initialize(cash=1000, positions={"SPY": 3, "VOO": 5})
    return db


@pytest.mark.parametrize("tamper", [1, 0.001, -0.01])
def test_unearned_finite_cash_can_never_be_spent(tmp_path, tamper):
    db = _ledger(tmp_path)
    db.conn.execute("UPDATE paper_account SET cash=cash+? WHERE id=1",
                    (tamper,))
    db.conn.commit()
    with pytest.raises(ValueError, match="cash does not reconcile"):
        db.snapshot()
    with pytest.raises(ValueError, match="cash does not reconcile"):
        db.stage(_ticket("b", "BUY", "GLD", 1))
    assert db.conn.execute("SELECT COUNT(*) FROM paper_orders").fetchone()[0] == 0
    db.close()


def test_finite_untraded_share_balance_change_is_detected(tmp_path):
    db = _ledger(tmp_path)
    db.conn.execute(
        "UPDATE paper_positions SET quantity=quantity+0.1 WHERE symbol='VOO'")
    db.conn.commit()
    with pytest.raises(ValueError, match="positions do not reconcile"):
        db.snapshot()
    with pytest.raises(ValueError, match="positions do not reconcile"):
        db.stage(_ticket("b", "BUY", "GLD", 1))
    db.close()


def test_deleted_or_tampered_genesis_is_rejected(tmp_path):
    db = _ledger(tmp_path)
    db.conn.execute("DELETE FROM paper_genesis_positions WHERE symbol='VOO'")
    db.conn.commit()
    with pytest.raises(ValueError, match="genesis digest"):
        db.snapshot()
    db.close()


def test_changed_genesis_cash_without_new_digest_is_rejected(tmp_path):
    db = _ledger(tmp_path)
    db.conn.execute("UPDATE paper_genesis SET opening_cash=2000")
    db.conn.commit()
    with pytest.raises(ValueError, match="genesis digest"):
        db.snapshot()
    db.close()


def test_missing_genesis_row_blocks_account_and_order(tmp_path):
    db = _ledger(tmp_path)
    db.conn.execute("DELETE FROM paper_genesis")
    db.conn.commit()
    with pytest.raises(ValueError, match="paper genesis missing"):
        db.snapshot()
    with pytest.raises(ValueError, match="paper genesis missing"):
        db.stage(_ticket("b", "BUY", "GLD", 1))
    db.close()
    with pytest.raises(ValueError, match="original genesis; quarantine"):
        PaperLedger(tmp_path / "book.db")


def test_empty_legacy_schema_is_initializable_but_old_account_quarantines(tmp_path):
    path = tmp_path / "pre-genesis.db"
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE paper_account "
                "(id INTEGER PRIMARY KEY, cash REAL, reserved_cash REAL)")
    old.execute("INSERT INTO paper_account VALUES(1,1000,0)")
    old.commit()
    old.close()
    with pytest.raises(ValueError, match="original genesis; quarantine"):
        PaperLedger(path)
    blank = PaperLedger(tmp_path / "new.db")
    blank.initialize(cash=100)
    assert blank.snapshot()["cash_settled"] == 100
    blank.close()


def test_replayed_buy_sell_settlement_and_restart_are_self_financing(tmp_path):
    db = _ledger(tmp_path)
    db.stage(_ticket("b", "BUY", "GLD", 2))
    db.fill(fill_id="buy", order_id="b", quantity=2,
            price=99, observed_at=T1)
    db.stage({**_ticket("s", "SELL", "SPY", 1),
              "submitted_at": "2026-11-11T15:00:00Z"})
    db.fill(fill_id="sell", order_id="s", quantity=1,
            price=101, observed_at=T1, settles_at=T2)
    before = db.snapshot()
    assert before["cash_settled"] == pytest.approx(1000 - 198.0396)
    assert before["positions"] == {"SPY": 2, "VOO": 5, "GLD": 2}
    assert before["unsettled_sell_proceeds"] == pytest.approx(100.9798)
    assert db.settle(asof=T2) == pytest.approx(100.9798)
    after = db.snapshot()
    assert after["cash_settled"] == pytest.approx(902.9402)
    db.close()
    reopened = PaperLedger(tmp_path / "book.db")
    assert reopened.snapshot() == after
    reopened.close()
