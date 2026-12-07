from __future__ import annotations

import pandas as pd
import pytest

from reflexive.research.nautilus_settlement import build_observed_session_settlement


def _sessions(n=5):
    return pd.bdate_range("2026-12-01", periods=n, tz="UTC")


def _fill(trade_id, order_id, side, day, qty, px, fee=0.0):
    ts = pd.Timestamp(day)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return {
        "trade_id": trade_id,
        "client_order_id": order_id,
        "instrument_id": "SPY.SIM",
        "side": side,
        "qty": qty,
        "px": px,
        "fee": fee,
        "ts_ns": int(ts.value),
    }


def test_sell_proceeds_remain_unsettled_and_unavailable_until_next_session():
    sessions = _sessions()
    fills = pd.DataFrame([
        _fill("sell-1", "order-s", "SELL", sessions[0], 5, 100, 1),
    ])
    daily, receipts = build_observed_session_settlement(
        fills, sessions, starting_cash_usd=100, settlement_lag_sessions=1,
    )
    assert daily.iloc[0]["settled_cash_usd"] == pytest.approx(100)
    assert daily.iloc[0]["unsettled_cash_net_usd"] == pytest.approx(499)
    assert daily.iloc[0]["pending_sale_receivables_usd"] == pytest.approx(499)
    assert daily.iloc[0]["available_cash_usd"] == pytest.approx(100)
    assert daily.iloc[0]["total_cash_usd"] == pytest.approx(599)
    assert daily.iloc[1]["settled_cash_usd"] == pytest.approx(599)
    assert daily.iloc[1]["unsettled_cash_net_usd"] == 0
    assert receipts.iloc[0]["settlement_status"] == "SETTLED"


def test_buy_cannot_consume_same_session_unsettled_sell_proceeds():
    sessions = _sessions()
    fills = pd.DataFrame([
        _fill("sell-1", "order-s", "SELL", sessions[0], 5, 100, 0),
        _fill("buy-1", "order-b", "BUY", sessions[0], 4, 100, 0),
    ])
    with pytest.raises(ValueError, match="unavailable settled cash"):
        build_observed_session_settlement(
            fills, sessions, starting_cash_usd=100, settlement_lag_sessions=1,
        )


def test_buy_can_use_sale_proceeds_only_after_observed_settlement_session():
    sessions = _sessions()
    fills = pd.DataFrame([
        _fill("sell-1", "order-s", "SELL", sessions[0], 5, 100, 0),
        _fill("buy-1", "order-b", "BUY", sessions[1], 4, 100, 0),
    ])
    daily, _ = build_observed_session_settlement(
        fills, sessions, starting_cash_usd=100, settlement_lag_sessions=1,
    )
    assert daily.loc[sessions[1], "settled_cash_usd"] == pytest.approx(600)
    assert daily.loc[sessions[1], "available_cash_usd"] == pytest.approx(200)
    assert daily.loc[sessions[1], "total_cash_usd"] == pytest.approx(200)


def test_each_partial_fill_receives_its_own_settlement_receipt():
    sessions = _sessions()
    fills = pd.DataFrame([
        _fill("sell-1a", "order-s", "SELL", sessions[0], 2, 100, 1),
        _fill("sell-1b", "order-s", "SELL", sessions[1], 3, 101, 1),
    ])
    daily, receipts = build_observed_session_settlement(
        fills, sessions, starting_cash_usd=100, settlement_lag_sessions=1,
    )
    observed_days = sessions.tz_convert("UTC").tz_localize(None)
    assert receipts["settlement_session"].tolist() == [observed_days[1], observed_days[2]]
    assert daily.loc[sessions[1], "settled_cash_usd"] == pytest.approx(299)
    assert daily.loc[sessions[1], "unsettled_cash_net_usd"] == pytest.approx(302)
    assert daily.loc[sessions[2], "settled_cash_usd"] == pytest.approx(601)
    assert daily.loc[sessions[2], "unsettled_cash_net_usd"] == 0


def test_unsettled_buy_payable_is_reserved_from_available_cash():
    sessions = _sessions()
    fills = pd.DataFrame([
        _fill("buy-1", "order-b", "BUY", sessions[0], 2, 40, 1),
    ])
    daily, _ = build_observed_session_settlement(
        fills, sessions, starting_cash_usd=100, settlement_lag_sessions=1,
    )
    assert daily.iloc[0]["settled_cash_usd"] == pytest.approx(100)
    assert daily.iloc[0]["unsettled_cash_net_usd"] == pytest.approx(-81)
    assert daily.iloc[0]["pending_buy_payables_usd"] == pytest.approx(81)
    assert daily.iloc[0]["available_cash_usd"] == pytest.approx(19)
    assert daily.iloc[1]["settled_cash_usd"] == pytest.approx(19)
    assert daily.iloc[1]["unsettled_cash_net_usd"] == 0


def test_end_of_scenario_keeps_unsettled_cash_explicit():
    sessions = _sessions(1)
    fills = pd.DataFrame([
        _fill("sell-1", "order-s", "SELL", sessions[0], 1, 50, 0.5),
    ])
    daily, receipts = build_observed_session_settlement(
        fills, sessions, starting_cash_usd=100, settlement_lag_sessions=1,
    )
    assert daily.iloc[-1]["settled_cash_usd"] == pytest.approx(100)
    assert daily.iloc[-1]["unsettled_cash_net_usd"] == pytest.approx(49.5)
    assert daily.iloc[-1]["pending_settlement_count"] == 1
    assert receipts.iloc[0]["settlement_status"] == "PENDING"


def test_duplicate_native_execution_id_is_rejected():
    sessions = _sessions()
    fills = pd.DataFrame([
        _fill("same", "order-s", "SELL", sessions[0], 1, 50),
        _fill("same", "order-s", "SELL", sessions[0], 1, 50),
    ])
    with pytest.raises(ValueError, match="duplicate"):
        build_observed_session_settlement(
            fills, sessions, starting_cash_usd=100,
        )
