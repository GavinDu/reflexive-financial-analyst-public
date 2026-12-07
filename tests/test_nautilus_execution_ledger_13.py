from __future__ import annotations

import pandas as pd
import pytest

from reflexive.research.nautilus_execution_ledger import (
    native_order_state_supported,
    normalize_native_execution_receipts,
)
from reflexive.research.nautilus_report_coverage import require_execution_coverage


def _reports(*, status="FILLED", filled=10, qty=10, executions=None, commissions=None):
    first = pd.Timestamp("2026-12-01T14:31:00Z")
    second = pd.Timestamp("2026-12-01T14:32:00Z")
    if executions is None:
        executions = [
            {"trade_id": "trade-a", "client_order_id": "order-a",
             "instrument_id": "SPY.SIM", "order_side": "BUY",
             "last_qty": "2", "last_px": "100.00", "currency": "USD",
             "ts_event": first, "commission": "0.10 USD"},
            {"trade_id": "trade-b", "client_order_id": "order-a",
             "instrument_id": "SPY.SIM", "order_side": "BUY",
             "last_qty": "8", "last_px": "101.00", "currency": "USD",
             "ts_event": second, "commission": "0.40 USD"},
        ]
    report = pd.DataFrame(executions).set_index("client_order_id")
    order = pd.DataFrame([{
        "status": status, "quantity": str(qty), "filled_qty": str(filled),
        "avg_px": "100.80", "ts_init": int(first.value), "ts_last": int(second.value),
        "side": "BUY", "instrument_id": "SPY.SIM",
        "commissions": ["0.10 USD", "0.40 USD"] if commissions is None else commissions,
    }], index=pd.Index(["order-a"], name="client_order_id"))
    return order, report


def test_native_two_fill_order_is_preserved_and_reconciled():
    orders, executions = _reports()
    assert native_order_state_supported(orders.iloc[0])
    require_execution_coverage(orders, executions, 1)
    normalized = normalize_native_execution_receipts(
        orders, executions, cost_bps=5.0
    )
    assert normalized["trade_id"].tolist() == ["trade-a", "trade-b"]
    assert normalized["qty"].tolist() == [2.0, 8.0]
    assert normalized["px"].tolist() == [100.0, 101.0]
    assert normalized["fee"].tolist() == [0.1, 0.4]
    assert normalized["native_report_sequence"].tolist() == [0, 1]
    assert normalized["ts_ns"].tolist() == [
        int(pd.Timestamp("2026-12-01T14:31:00Z").value),
        int(pd.Timestamp("2026-12-01T14:32:00Z").value),
    ]


def test_native_partial_order_retains_remaining_quantity():
    orders, executions = _reports(
        status="PARTIALLY_FILLED", filled=5, qty=10,
        executions=[{
            "trade_id": "trade-a", "client_order_id": "order-a",
            "instrument_id": "SPY.SIM", "order_side": "BUY",
            "last_qty": "5", "last_px": "100.00", "currency": "USD",
            "ts_event": pd.Timestamp("2026-12-01T14:32:00Z"),
            "commission": "0.25 USD",
        }],
        commissions=["0.25 USD"],
    )
    orders.loc["order-a", "avg_px"] = "100.00"
    assert native_order_state_supported(orders.iloc[0])
    normalized = normalize_native_execution_receipts(
        orders, executions, cost_bps=5.0
    )
    assert normalized["qty"].sum() == 5
    assert float(orders.iloc[0]["quantity"]) - normalized["qty"].sum() == 5


def test_cancelled_after_partial_is_supported_but_unfilled_rejection_is_not():
    orders, _ = _reports(
        status="CANCELED", filled=5, qty=10,
        executions=[{
            "trade_id": "trade-a", "client_order_id": "order-a",
            "instrument_id": "SPY.SIM", "order_side": "BUY",
            "last_qty": "5", "last_px": "100.00", "currency": "USD",
            "ts_event": pd.Timestamp("2026-12-01T14:32:00Z"),
            "commission": "0.25 USD",
        }],
        commissions=["0.25 USD"],
    )
    orders.loc["order-a", "avg_px"] = "100.00"
    assert native_order_state_supported(orders.iloc[0])
    orders.loc["order-a", "status"] = "REJECTED"
    assert native_order_state_supported(orders.iloc[0])
    orders.loc["order-a", "filled_qty"] = "0"
    assert not native_order_state_supported(orders.iloc[0])


def test_cumulative_quantity_mismatch_is_rejected():
    orders, executions = _reports()
    orders.loc["order-a", "status"] = "PARTIALLY_FILLED"
    orders.loc["order-a", "filled_qty"] = "9"
    with pytest.raises(ValueError, match="quantity sum"):
        normalize_native_execution_receipts(orders, executions, cost_bps=5.0)


def test_weighted_average_mismatch_is_rejected():
    orders, executions = _reports()
    orders.loc["order-a", "avg_px"] = "100.00"
    with pytest.raises(ValueError, match="VWAP"):
        normalize_native_execution_receipts(orders, executions, cost_bps=5.0)


def test_aggregated_order_commission_total_reconciles_to_per_fill_fees():
    orders, executions = _reports(commissions=["0.50 USD"])
    normalized = normalize_native_execution_receipts(
        orders, executions, cost_bps=5.0
    )
    assert normalized["fee"].sum() == pytest.approx(0.50)


def test_incorrect_aggregated_order_commission_total_is_rejected():
    orders, executions = _reports(commissions=["0.49 USD"])
    with pytest.raises(ValueError, match="commission total"):
        normalize_native_execution_receipts(orders, executions, cost_bps=5.0)


def test_duplicate_trade_id_is_rejected_even_when_order_index_repeats():
    orders, executions = _reports()
    executions.iloc[1, executions.columns.get_loc("trade_id")] = "trade-a"
    with pytest.raises(ValueError, match="trade_id"):
        normalize_native_execution_receipts(orders, executions, cost_bps=5.0)


def test_missing_execution_for_partial_order_is_rejected():
    orders, executions = _reports()
    executions = executions.iloc[:1]
    with pytest.raises(ValueError, match="quantity sum"):
        normalize_native_execution_receipts(orders, executions, cost_bps=5.0)
