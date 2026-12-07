from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip(
    "nautilus_trader", reason="native engine is installed in its dedicated CI job"
)

from reflexive.research.nautilus import run_nautilus_backtest


def test_native_nautilus_preserves_partial_market_order_and_t_plus_one_receipts():
    sessions = pd.bdate_range("2026-12-01", periods=6, tz="UTC")
    close = pd.DataFrame({"SPY": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0]}, index=sessions)
    targets = pd.DataFrame({"SPY": [0.5]}, index=sessions[:1])
    # Small deterministic native bar volume forces the real matching engine
    # to retain an incomplete market order across the scenario horizon.
    volume = pd.DataFrame({"SPY": [1, 1, 1, 1, 1, 1]}, index=sessions)

    result = run_nautilus_backtest(
        close,
        targets,
        volume=volume,
        starting_balance=100_000.0,
        cost_bps=0.0,
    )

    orders = result["fills"]
    assert len(orders) == 1
    order = orders.iloc[0]
    assert order["status"] == "PARTIALLY_FILLED"
    assert 0 < float(order["filled_qty"]) < float(order["quantity"])
    assert float(result["order_lifecycle_report"].iloc[0]["remaining_qty"]) > 0

    executions = result["native_fill_ledger"]
    assert len(executions) > 1
    assert executions["client_order_id"].nunique() == 1
    assert executions["trade_id"].is_unique
    assert executions["qty"].sum() == pytest.approx(float(order["filled_qty"]))
    assert result["native_execution_count"] == len(executions)
    assert result["native_simulated_fill_sequence_retained"] is True

    settlement = result["settlement_ledger"]
    assert settlement.iloc[-1]["unsettled_cash_net_usd"] < 0
    assert settlement.iloc[-1]["available_cash_usd"] < settlement.iloc[-1]["settled_cash_usd"]
    assert result["settlement_cash_reconciled"] is True
    assert result["security_settlement_attested"] is False
    assert result["settlement_calendar_verified"] is False
    assert result["broker_execution_allowed"] is False
    assert result["promotion_authorized"] is False
