"""P30 principal quant challenge: terminal event clocks and replay custody."""
import sqlite3

import pytest

from reflexive.research.paper_ledger import PaperLedger

T0 = "2026-11-11T14:59:00Z"
T1 = "2026-11-11T15:00:00Z"
T2 = "2026-11-11T15:01:00Z"
T3 = "2026-11-12T15:00:00Z"


def _ticket(side):
    return {"mode": "paper_only", "order_id": "o", "symbol": "SPY",
            "side": side, "quantity": 2, "limit_price": 100,
            "commission_bps": 2, "submitted_at": T0}


def _cancelled(tmp_path):
    db = PaperLedger(tmp_path / "cancel.db")
    db.initialize(cash=1000)
    db.stage(_ticket("BUY"))
    db.fill(fill_id="f", order_id="o", quantity=1, price=99,
            observed_at=T1)
    assert db.cancel("o", cancelled_at=T2)
    return db


def _settled(tmp_path):
    db = PaperLedger(tmp_path / "settle.db")
    db.initialize(cash=100, positions={"SPY": 2})
    db.stage(_ticket("SELL"))
    db.fill(fill_id="f", order_id="o", quantity=2, price=101,
            observed_at=T1, settles_at=T3)
    assert db.settle(asof=T3) == pytest.approx(201.9596)
    return db


@pytest.mark.parametrize("when", [None, "2026-11-11T14:00:00+00:00",
                                  "2026-11-12T14:00:00+00:00"])
def test_missing_backdated_and_future_cancellation_fail_closed(tmp_path, when):
    db = _cancelled(tmp_path)
    db.conn.execute("UPDATE paper_orders SET cancelled_at=? WHERE order_id='o'",
                    (when,))
    db.conn.commit()
    with pytest.raises(ValueError, match="invalid paper order and fill state|clock"):
        db.snapshot()
    with pytest.raises(ValueError):
        db.stage({**_ticket("BUY"), "order_id": "other"})
    db.close()


def test_fill_after_cancelled_at_cannot_reappear_in_replay(tmp_path):
    db = _cancelled(tmp_path)
    db.conn.execute(
        "UPDATE paper_fills SET created_at='2026-11-11T15:02:00+00:00'")
    db.conn.commit()
    with pytest.raises(ValueError, match="paper fill history"):
        db.snapshot()
    db.close()


@pytest.mark.parametrize("when", [None, "2026-11-11T15:00:00+00:00",
                                  "2026-11-13T15:00:00+00:00"])
def test_completed_settlement_requires_actual_chronological_receipt(tmp_path, when):
    db = _settled(tmp_path)
    db.conn.execute("UPDATE paper_settlements SET settled_at=?", (when,))
    db.conn.commit()
    with pytest.raises(ValueError, match="paper settlement history|clock"):
        db.snapshot()
    db.close()


def test_unsettled_receivable_cannot_claim_completion_time(tmp_path):
    db = PaperLedger(tmp_path / "pending.db")
    db.initialize(cash=100, positions={"SPY": 2})
    db.stage(_ticket("SELL"))
    db.fill(fill_id="f", order_id="o", quantity=1, price=101,
            observed_at=T1, settles_at=T3)
    db.conn.execute("UPDATE paper_settlements SET settled_at=?", (T2,))
    db.conn.commit()
    with pytest.raises(ValueError, match="paper settlement history"):
        db.snapshot()
    db.close()


def test_backdated_local_watermark_cannot_authorize_order(tmp_path):
    db = _cancelled(tmp_path)
    db.conn.execute(
        "UPDATE paper_event_clock SET latest_event_at='2026-11-11T14:59:00+00:00'")
    db.conn.commit()
    with pytest.raises(ValueError, match="paper event clock inconsistent"):
        db.snapshot()
    with pytest.raises(ValueError, match="paper event clock inconsistent"):
        db.stage({**_ticket("BUY"), "order_id": "new",
                  "submitted_at": T1})
    db.close()


def test_unrelated_nonfinite_holding_blocks_account_mutation(tmp_path):
    db = PaperLedger(tmp_path / "positions.db")
    db.initialize(cash=1000, positions={"SPY": 1, "VOO": 2})
    db.conn.execute("UPDATE paper_positions SET quantity=? WHERE symbol='VOO'",
                    (float("inf"),))
    db.conn.commit()
    with pytest.raises(ValueError, match="nonfinite or negative paper position"):
        db.stage(_ticket("BUY"))
    db.close()


@pytest.mark.parametrize("bad", ["2", True, float("inf"), -1])
def test_initial_inventory_must_be_uncoerced_and_finite(tmp_path, bad):
    db = PaperLedger(tmp_path / "init.db")
    with pytest.raises(ValueError, match="invalid initial long-only"):
        db.initialize(cash=100, positions={"SPY": bad})
    db.close()


@pytest.mark.parametrize("table,ddl,entry,expected", [
    ("paper_orders",
     ("CREATE TABLE paper_orders (order_id TEXT PRIMARY KEY, "
     "submitted_at TEXT, approval_nonce TEXT, state TEXT)"),
     ("INSERT INTO paper_orders VALUES ('o', '2026-11-11T14:59:00+00:00', "
     "NULL, 'CANCELLED')"), "legacy cancelled"),
    ("paper_settlements",
     ("CREATE TABLE paper_settlements (fill_id TEXT PRIMARY KEY, "
     "settled INTEGER)"),
     "INSERT INTO paper_settlements VALUES ('f', 1)", "legacy settled"),
])
def test_unverifiable_terminal_migration_is_quarantined(
        tmp_path, table, ddl, entry, expected):
    path = tmp_path / f"{table}.db"
    conn = sqlite3.connect(path)
    conn.execute(ddl)
    conn.execute(entry)
    conn.commit()
    conn.close()
    with pytest.raises(ValueError, match=expected):
        PaperLedger(path)


def test_valid_partial_cancel_and_sale_settlement_restart(tmp_path):
    cancel = _cancelled(tmp_path)
    snap = cancel.snapshot()
    assert snap["orders"][0]["cancelled_at"] == "2026-11-11T15:01:00+00:00"
    cancel.close()
    reopened = PaperLedger(tmp_path / "cancel.db")
    assert reopened.snapshot()["orders"][0]["state"] == "CANCELLED"
    reopened.close()

    settle = _settled(tmp_path)
    pending = settle.conn.execute(
        "SELECT settled,settled_at FROM paper_settlements").fetchone()
    assert (pending["settled"], pending["settled_at"]) == (
        1, "2026-11-12T15:00:00+00:00")
    settle.close()
    reopened = PaperLedger(tmp_path / "settle.db")
    assert reopened.snapshot()["unsettled_sell_proceeds"] == 0
    assert reopened.snapshot()["broker_execution_allowed"] is False
    reopened.close()
