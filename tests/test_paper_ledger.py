"""Durable, idempotent offline paper cash/position/settlement tests."""
from __future__ import annotations

import json
import math

import pytest

from reflexive.research.paper_ledger import PaperLedger

NOW = "2026-11-11T15:00:00Z"
TOMORROW = "2026-11-12T15:00:00Z"


def _buy(**overrides):
    return {
        "mode": "paper_only",
        "order_id": "b-1", "symbol": "SPY", "side": "BUY",
        "quantity": 5.0, "limit_price": 100.0,
        "commission_bps": 2.0,
        "submitted_at": "2026-11-11T14:59:00Z",
        **overrides,
    }


def _sell(**overrides):
    return {
        "mode": "paper_only",
        "order_id": "s-1", "symbol": "SPY", "side": "SELL",
        "quantity": 4.0, "limit_price": 110.0,
        "commission_bps": 2.0,
        "submitted_at": "2026-11-11T14:59:00Z",
        **overrides,
    }


def test_partial_buy_reserves_actual_cash_and_duplicate_fill_is_idempotent(tmp_path):
    db = PaperLedger(tmp_path / "paper.sqlite3")
    db.initialize(cash=1000.0)
    assert db.stage(_buy())
    assert db.stage(_buy()) is False
    before = db.snapshot()
    assert before["reserved_buy_cash"] == pytest.approx(500.1)
    assert before["available_buy_cash"] == pytest.approx(499.9)
    assert db.fill(fill_id="fill-1", order_id="b-1", quantity=2,
                   price=99.0, observed_at=NOW)
    assert not db.fill(fill_id="fill-1", order_id="b-1", quantity=2,
                       price=99.0, observed_at=NOW)
    with pytest.raises(ValueError, match="conflicting"):
        db.fill(fill_id="fill-1", order_id="b-1", quantity=2,
                price=98.0, observed_at=NOW)
    state = db.snapshot()
    assert state["positions"]["SPY"] == pytest.approx(2)
    assert state["reserved_buy_cash"] == pytest.approx(300.06)
    assert state["cash_settled"] == pytest.approx(1000-198-0.0396)
    assert state["orders"][0]["state"] == "OPEN"
    assert db.cancel("b-1", cancelled_at="2026-11-11T15:01:00Z")
    assert not db.cancel("b-1", cancelled_at="2026-11-11T15:01:00Z")
    after = db.snapshot()
    assert after["reserved_buy_cash"] == pytest.approx(0)
    assert after["orders"][0]["state"] == "CANCELLED"
    assert after["broker_execution_allowed"] is False
    db.close()


def test_oversell_conflicting_order_and_overfill_block(tmp_path):
    db = PaperLedger(tmp_path / "paper.sqlite3")
    db.initialize(cash=200, positions={"SPY": 5})
    assert db.stage(_sell())
    with pytest.raises(ValueError, match="unreserved long"):
        db.stage(_sell(order_id="s-2", quantity=2))
    with pytest.raises(ValueError, match="different intent"):
        db.stage(_sell(quantity=2))
    with pytest.raises(ValueError, match="outstanding"):
        db.fill(fill_id="fill-large", order_id="s-1",
                quantity=5, price=110, observed_at=NOW,
                settles_at=TOMORROW)
    with pytest.raises(ValueError, match="violates limit"):
        db.fill(fill_id="bad-limit", order_id="s-1",
                quantity=1, price=109, observed_at=NOW,
                settles_at=TOMORROW)
    assert db.snapshot()["positions"]["SPY"] == 5
    assert not db.snapshot()["fills"]
    db.close()


def test_sale_proceeds_unsettled_until_explicit_maturity(tmp_path):
    db = PaperLedger(tmp_path / "paper.sqlite3")
    db.initialize(cash=100, positions={"SPY": 4})
    db.stage(_sell())
    db.fill(fill_id="sell-fill", order_id="s-1",
            quantity=4, price=111.0, observed_at=NOW,
            settles_at=TOMORROW)
    state = db.snapshot()
    assert state["cash_settled"] == 100
    assert state["unsettled_sell_proceeds"] == pytest.approx(444 - 0.0888)
    assert state["positions"]["SPY"] == 0
    with pytest.raises(ValueError, match="insufficient settled"):
        db.stage(_buy(submitted_at="2026-11-11T15:01:00Z"))
    assert db.settle(asof="2026-11-11T23:00:00Z") == 0
    assert db.settle(asof=TOMORROW) == pytest.approx(444-0.0888)
    assert db.settle(asof=TOMORROW) == 0
    # A BUY dated *before* the settlement must not consume its proceeds.
    with pytest.raises(ValueError, match="event clock moved backward"):
        db.stage(_buy())
    assert db.stage(_buy(submitted_at="2026-11-12T15:01:00Z"))
    db.close()
    reopened = PaperLedger(tmp_path / "paper.sqlite3")
    assert reopened.snapshot()["orders"][-1]["order_id"] == "s-1"
    assert reopened.snapshot()["unsettled_sell_proceeds"] == pytest.approx(0)
    assert reopened.snapshot()["reserved_buy_cash"] == pytest.approx(500.1)
    reopened.close()


def test_paper_ledger_refuses_duplicate_init_and_nonpaper_orders(tmp_path):
    db = PaperLedger(tmp_path / "paper.sqlite3")
    db.initialize(cash=200)
    with pytest.raises(ValueError, match="already"):
        db.initialize(cash=1000)
    with pytest.raises(ValueError, match="PAPER-ONLY"):
        db.stage(_buy(mode="broker_order"))
    with pytest.raises(ValueError, match="insufficient settled"):
        db.stage(_buy())
    with pytest.raises(ValueError, match="strictly positive"):
        db.stage(_buy(quantity=0))
    assert db.snapshot()["cash_settled"] == 200
    db.close()


def test_rfa_paper_ledger_cli_is_offline_and_idempotent(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    source = tmp_path / "paper_ledger.sqlite3"
    payload = tmp_path / "initial.json"
    payload.write_text(json.dumps({"cash": 1000, "positions": {"SPY": 3}}))
    def call(operation, content=None):
        if content is not None:
            payload.write_text(json.dumps(content))
        args = [sys.executable, "scripts/rfa-paper-ledger",
                "--db", str(source), "--operation", operation]
        if operation != "snapshot":
            args += ["--payload", str(payload)]
        executed = subprocess.run(
            args, input=json.dumps({"schema": "rfa/1"}),
            cwd=repo, text=True, capture_output=True, check=True)
        return json.loads(executed.stdout)["paper_ledger"]
    initial = call("init")
    assert initial["state"]["cash_settled"] == 1000
    assert initial["broker_execution_allowed"] is False
    staged = call("stage", _buy())
    assert staged["applied"] is True
    fill = call("fill", {"fill_id": "first", "order_id": "b-1",
                         "quantity": 1, "price": 99,
                         "observed_at": NOW})
    assert fill["state"]["positions"]["SPY"] == 4
    again = call("fill", {"fill_id": "first", "order_id": "b-1",
                          "quantity": 1, "price": 99,
                          "observed_at": NOW})
    assert again["applied"] is False
    assert call("snapshot")["state"]["fills"][0]["fill_id"] == "first"


def test_fill_timestamps_and_settlement_idempotency_are_strict(tmp_path):
    ledger = PaperLedger(tmp_path / "paper.sqlite3")
    ledger.initialize(cash=100, positions={"SPY": 4})
    ledger.stage(_sell())
    with pytest.raises(ValueError, match="predates order"):
        ledger.fill(fill_id="preorder", order_id="s-1", quantity=1,
                    price=111, observed_at="2026-11-11T14:00:00Z",
                    settles_at=TOMORROW)
    assert ledger.fill(fill_id="partial", order_id="s-1", quantity=1,
                       price=111, observed_at=NOW, settles_at=TOMORROW)
    with pytest.raises(ValueError, match="conflicting"):
        ledger.fill(fill_id="partial", order_id="s-1", quantity=1,
                    price=111, observed_at=NOW,
                    settles_at="2026-11-13T15:00:00Z")
    with pytest.raises(ValueError, match="moved backward"):
        ledger.fill(fill_id="backdated", order_id="s-1", quantity=1,
                    price=111, observed_at="2026-11-11T14:59:30Z",
                    settles_at=TOMORROW)
    assert ledger.snapshot()["positions"]["SPY"] == 3
    ledger.close()


def test_legacy_nonempty_paper_orders_refuse_synthetic_timestamp_migration(tmp_path):
    import sqlite3
    db_path = tmp_path / "old.sqlite3"
    connection = sqlite3.connect(db_path)
    connection.execute(
        "CREATE TABLE paper_orders (order_id TEXT PRIMARY KEY)")
    connection.execute("INSERT INTO paper_orders VALUES ('legacy-order')")
    connection.commit()
    connection.close()
    with pytest.raises(ValueError, match="quarantine and replay"):
        PaperLedger(db_path)


def test_future_noop_settlement_cannot_backdate_new_paper_order(tmp_path):
    ledger = PaperLedger(tmp_path / "clock.sqlite3")
    ledger.initialize(cash=1000)
    assert ledger.settle(asof="2026-11-12T15:00:00Z") == 0
    with pytest.raises(ValueError, match="event clock moved backward"):
        ledger.stage(_buy(submitted_at="2026-11-11T15:01:00Z"))
    assert ledger.snapshot()["orders"] == []
    assert ledger.snapshot()["latest_event_at"] == "2026-11-12T15:00:00+00:00"
    assert ledger.stage(_buy(submitted_at="2026-11-12T15:01:00Z"))
    # Legitimate exact retry does not attempt a second timestamp mutation.
    assert not ledger.stage(_buy(submitted_at="2026-11-12T15:01:00Z"))
    ledger.close()


def test_cancel_requires_explicit_event_clock_and_cannot_rewind(tmp_path):
    ledger = PaperLedger(tmp_path / "cancel-clock.sqlite3")
    ledger.initialize(cash=1000)
    ledger.stage(_buy())
    with pytest.raises(TypeError, match="cancelled_at"):
        ledger.cancel("b-1")
    with pytest.raises(ValueError, match="event clock moved backward"):
        ledger.cancel("b-1", cancelled_at="2026-11-11T14:00:00Z")
    assert ledger.cancel("b-1", cancelled_at="2026-11-11T15:01:00Z")
    assert not ledger.cancel("b-1", cancelled_at="2026-11-11T15:01:00Z")
    with pytest.raises(ValueError, match="event clock moved backward"):
        ledger.stage(_buy(order_id="new-buy", submitted_at=NOW))
    assert ledger.snapshot()["reserved_buy_cash"] == pytest.approx(0.0)
    ledger.close()


def test_old_populated_paper_ledger_without_event_receipts_must_quarantine(tmp_path):
    import sqlite3

    path = tmp_path / "legacy.sqlite3"
    ledger = PaperLedger(path)
    ledger.initialize(cash=1000)
    ledger.close()
    conn = sqlite3.connect(path)
    conn.execute(
        "INSERT INTO paper_orders(order_id,symbol,side,quantity,"
        "limit_price,commission_bps,submitted_at) "
        "VALUES('old-order','SPY','BUY',1,100,2,'2026-11-11T14:59:00Z')")
    conn.commit()
    conn.close()
    with pytest.raises(ValueError, match="quarantine and replay"):
        PaperLedger(path)


@pytest.mark.parametrize("bad", [True, "2", float("nan"), float("inf")])
def test_untyped_paper_ticket_quantities_cannot_be_coerced_into_positions(tmp_path, bad):
    ledger = PaperLedger(tmp_path / "typed.sqlite3")
    ledger.initialize(cash=1000)
    with pytest.raises((TypeError, ValueError), match="strictly positive"):
        ledger.stage(_buy(quantity=bad))
    with pytest.raises((TypeError, ValueError), match="malformed paper order commission"):
        ledger.stage(_buy(commission_bps=bad))
    assert ledger.snapshot()["orders"] == []
    assert ledger.snapshot()["latest_event_at"] is None
    ledger.close()


def test_paper_ledger_exact_limit_and_explicit_buy_settlement_contract(tmp_path):
    ledger = PaperLedger(tmp_path / "limits.sqlite3")
    ledger.initialize(cash=1000)
    ledger.stage(_buy())
    with pytest.raises(ValueError, match="violates limit"):
        ledger.fill(fill_id="over-buy-limit", order_id="b-1",
                    quantity=1, price=100.000000005, observed_at=NOW)
    with pytest.raises(ValueError, match="cannot specify"):
        ledger.fill(fill_id="unmodeled-buy-settle", order_id="b-1",
                    quantity=1, price=100, observed_at=NOW,
                    settles_at=TOMORROW)
    assert ledger.snapshot()["fills"] == []
    assert ledger.snapshot()["reserved_buy_cash"] == pytest.approx(500.1)
    ledger.close()


def test_finite_order_fields_cannot_overflow_paper_cash_or_notional(tmp_path):
    ledger = PaperLedger(tmp_path / "overflow.sqlite3")
    ledger.initialize(cash=1e308, positions={"SPY": 1e308})
    with pytest.raises(ValueError, match="notional overflow"):
        ledger.stage(_buy(quantity=1e308, limit_price=1e308))
    with pytest.raises(ValueError, match="notional overflow"):
        ledger.stage(_sell(quantity=1e308, limit_price=1e308))
    assert not ledger.snapshot()["orders"]
    assert ledger.snapshot()["latest_event_at"] is None
    ledger.close()


def test_finite_but_overflowed_sell_fill_does_not_credit_infinite_receivable(tmp_path):
    ledger = PaperLedger(tmp_path / "overflow-fill.sqlite3")
    ledger.initialize(cash=1e5, positions={"SPY": 1e200})
    assert ledger.stage(_sell(quantity=1e200, limit_price=1e100))
    with pytest.raises(ValueError, match="cashflow overflow"):
        ledger.fill(
            fill_id="overflow-fill", order_id="s-1",
            quantity=1e200, price=1e200, observed_at=NOW,
            settles_at=TOMORROW)
    state = ledger.snapshot()
    assert state["unsettled_sell_proceeds"] == 0
    assert state["positions"]["SPY"] == 1e200
    assert not state["fills"]
    assert state["latest_event_at"] == "2026-11-11T14:59:00+00:00"
    ledger.close()


def test_replay_id_cannot_hide_small_absolute_but_large_notional_changes(tmp_path):
    """One ID means identical economics, not merely within a float epsilon."""
    ledger = PaperLedger(tmp_path / "strict-replay.sqlite3")
    ledger.initialize(cash=2_000_000.0)
    assert ledger.stage(_buy())
    before = ledger.snapshot()
    # Previous tolerance of 1e-10 silently accepted a different ticket.
    with pytest.raises(ValueError, match="different intent"):
        ledger.stage(_buy(limit_price=100.0 + 5e-11))
    assert ledger.snapshot() == before
    assert ledger.fill(fill_id="strict-fill", order_id="b-1", quantity=1,
                       price=99.0, observed_at=NOW)
    after_fill = ledger.snapshot()
    with pytest.raises(ValueError, match="conflicting economic data"):
        ledger.fill(fill_id="strict-fill", order_id="b-1", quantity=1,
                    price=99.0 + 5e-11, observed_at=NOW)
    assert ledger.snapshot() == after_fill
    assert ledger.stage(_buy()) is False
    assert ledger.fill(fill_id="strict-fill", order_id="b-1", quantity=1,
                       price=99.0, observed_at=NOW) is False
    ledger.close()



def test_challenger_two_finite_sell_receivables_cannot_overflow_settlement_cash(tmp_path):
    """Two individually finite pending proceeds must not create INF buying power."""
    ledger = PaperLedger(tmp_path / "aggregate-overflow.sqlite3")
    ledger.initialize(cash=1000.0, positions={"SPY": 2e154})
    ledger.stage(_sell(order_id="s-big-1", quantity=1e154, limit_price=1e154))
    ledger.stage(_sell(order_id="s-big-2", quantity=1e154, limit_price=1e154))
    ledger.fill(fill_id="big-sell-1", order_id="s-big-1", quantity=1e154,
                price=1e154, observed_at=NOW, settles_at=TOMORROW)
    ledger.fill(fill_id="big-sell-2", order_id="s-big-2", quantity=1e154,
                price=1e154, observed_at=NOW, settles_at=TOMORROW)
    # A SQL SUM would yield inf even though BOTH settlements individually
    # have finite proceeds; the credit must fail atomically.
    with pytest.raises(ValueError, match="aggregate overflow"):
        ledger.snapshot()
    clock_before = ledger.conn.execute(
        "SELECT latest_event_at FROM paper_event_clock WHERE id=1").fetchone()[0]
    with pytest.raises(ValueError, match="aggregate overflow"):
        ledger.settle(asof=TOMORROW)
    assert ledger.conn.execute(
        "SELECT COUNT(*) FROM paper_settlements WHERE settled=0").fetchone()[0] == 2
    assert ledger.conn.execute(
        "SELECT cash FROM paper_account WHERE id=1").fetchone()[0] == 1000.0
    assert ledger.conn.execute(
        "SELECT latest_event_at FROM paper_event_clock WHERE id=1").fetchone()[0] == clock_before
    ledger.close()


def test_challenger_buy_fill_cannot_overflow_durable_share_quantity(tmp_path):
    ledger = PaperLedger(tmp_path / "position-overflow.sqlite3")
    ledger.initialize(cash=1.5e308, positions={"SPY": 1.5e308})
    ledger.stage(_buy(quantity=1e308, limit_price=1.0))
    before = ledger.snapshot()
    with pytest.raises(ValueError, match="paper position overflow"):
        ledger.fill(fill_id="position-overflow", order_id="b-1",
                    quantity=1e308, price=1.0, observed_at=NOW)
    assert ledger.snapshot() == before
    ledger.close()


def test_challenger_nonfinite_paper_cash_or_position_never_authorizes_orders(tmp_path):
    ledger = PaperLedger(tmp_path / "tamper.sqlite3")
    ledger.initialize(cash=1000.0, positions={"SPY": 5.0})
    ledger.conn.execute("UPDATE paper_account SET cash=? WHERE id=1",
                        (float("inf"),))
    ledger.conn.commit()
    with pytest.raises(ValueError, match="nonfinite or unreconciled"):
        ledger.snapshot()
    with pytest.raises(ValueError, match="nonfinite or unreconciled"):
        ledger.stage(_buy())
    assert ledger.conn.execute("SELECT COUNT(*) FROM paper_orders").fetchone()[0] == 0
    ledger.conn.execute("UPDATE paper_account SET cash=1000 WHERE id=1")
    ledger.conn.execute("UPDATE paper_positions SET quantity=? WHERE symbol='SPY'",
                        (float("inf"),))
    ledger.conn.commit()
    with pytest.raises(ValueError, match="nonfinite or negative paper position"):
        ledger.snapshot()
    with pytest.raises(ValueError, match="nonfinite or negative paper position"):
        ledger.stage(_sell())
    ledger.close()



def test_challenger_open_buy_reservations_recomputed_from_durable_order_intents(tmp_path):
    """Removing a cash reservation must never make pending orders affordable."""
    ledger = PaperLedger(tmp_path / "reservation-corruption.sqlite3")
    ledger.initialize(cash=1000)
    assert ledger.stage(_buy())
    correct = ledger.snapshot()
    assert correct["reserved_buy_cash"] == pytest.approx(500.1)
    ledger.conn.execute(
        "UPDATE paper_account SET reserved_cash=0 WHERE id=1")
    ledger.conn.commit()
    with pytest.raises(ValueError, match="reservations do not reconcile"):
        ledger.snapshot()
    with pytest.raises(ValueError, match="reservations do not reconcile"):
        ledger.stage(_buy(order_id="b-2", quantity=5))
    assert ledger.conn.execute("SELECT COUNT(*) FROM paper_orders").fetchone()[0] == 1
    ledger.close()
