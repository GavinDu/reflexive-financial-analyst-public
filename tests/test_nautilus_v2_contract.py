"""NautilusTrader 2.0.0rc10 must be a real, strictly pinned PyO3 engine.

These are mandatory native tests, not importorskip or a mocked v1 adapter.
The results are simulated EOD research only; never broker execution evidence.
"""

from __future__ import annotations

import sys
import tomllib
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip(
    "nautilus_trader", reason="native engine is installed in its dedicated CI job"
)

from reflexive.research.nautilus import (
    _validate_installed_engine,
    bars_from_frame,
    make_equity,
    run_nautilus_backtest,
)


def test_native_v2_pinned_package_and_python313_compatible() -> None:
    assert sys.implementation.name == "cpython"
    assert sys.version_info[:2] == (3, 13) and sys.version_info[:3] != (3, 13, 11)
    config = tomllib.loads(
        (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text()
    )
    extras = config["project"]["optional-dependencies"]
    assert extras["nautilus"] == ["nautilus_trader==2.0.0rc10"]
    assert "nautilus_trader==2.0.0rc10" in extras["backtest_engines"]
    assert version("nautilus_trader") == "2.0.0rc10"
    _validate_installed_engine()
    # Imports below are the actual v2 Rust/PyO3 package-root API, not legacy v1.
    from nautilus_trader.backtest import BacktestEngine
    from nautilus_trader.config import BacktestEngineConfig
    from nautilus_trader.execution import MakerTakerFeeModel
    from nautilus_trader.model import Bar, Equity

    assert all(
        x is not None
        for x in (
            BacktestEngine,
            BacktestEngineConfig,
            MakerTakerFeeModel,
            Bar,
            Equity,
        )
    )


def test_filled_status_cannot_hide_incomplete_order_quantity() -> None:
    """Contract guard: a final FILLED label alone cannot certify full quantity."""
    from reflexive.research.nautilus import NautilusOrderExecutionError

    order_id = "O-TEST-PARTIAL"
    report = pd.DataFrame(
        [
            {
                "status": "FILLED",
                "quantity": "248",
                "filled_qty": "1",
                "instrument_id": "SPY.SIM",
                "liquidity_side": "TAKER",
            }
        ],
        index=pd.Index([order_id], name="client_order_id"),
    )
    exc = NautilusOrderExecutionError(
        report,
        volume_mode="explicit_constant_model",
        execution_report=pd.DataFrame(),
    )
    assert exc.order_report.equals(report)
    assert exc.execution_report is not None and exc.execution_report.empty
    assert "incompletely filled" in str(exc)
    assert f"{order_id}:SPY.SIM:FILLED:qty=248:filled=1" in str(exc)


def test_native_v2_typed_equity_and_daily_external_bar() -> None:
    from nautilus_trader.model import Bar, Equity

    idx = pd.bdate_range("2026-11-02", periods=3, tz="UTC")
    close = pd.Series([100.0, 102.0, 101.0], index=idx, name="SPY")
    native = make_equity("SPY", cost_bps=5.0)
    unknown = bars_from_frame("SPY", close)
    supplied_zero = bars_from_frame(
        "SPY", close, volume=pd.Series(0, index=idx, name="SPY")
    )
    modeled = bars_from_frame("SPY", close, assumed_volume_per_bar=10_000)
    assert isinstance(native, Equity)
    assert len(unknown) == len(supplied_zero) == len(modeled) == len(close)
    assert all(isinstance(bar, Bar) for bar in unknown + supplied_zero + modeled)
    assert all(
        str(bar.bar_type) == "SPY.SIM-1-DAY-LAST-EXTERNAL"
        for bar in unknown + supplied_zero + modeled
    )
    assert [int(bar.ts_event) for bar in unknown] == [int(t.value) for t in idx]
    assert [bar.volume.as_double() for bar in unknown] == [0.0, 0.0, 0.0]
    assert [bar.volume.as_double() for bar in supplied_zero] == [0.0, 0.0, 0.0]
    assert [bar.volume.as_double() for bar in modeled] == [10_000.0, 10_000.0, 10_000.0]


def test_native_v2_run_has_full_final_orders_and_next_session_clock() -> None:
    idx = pd.bdate_range("2026-11-02", periods=5, tz="UTC")
    prices = pd.DataFrame({"SPY": [100.0, 101.0, 102.0, 103.0, 105.0]}, index=idx)
    signal = pd.DataFrame({"SPY": [0.25]}, index=idx[:1])
    out = run_nautilus_backtest(
        prices,
        signal,
        starting_balance=100_000.0,
        cost_bps=5.0,
        assumed_volume_per_bar=1_000_000,
    )
    assert out["engine"] == "nautilus_trader_2.0.0rc10_offline"
    assert out["broker_execution_allowed"] is False
    assert out["promotion_authorized"] is False
    assert out["parity_certified"] is False
    assert out["volume_mode"] == "explicit_constant_model"
    assert out["liquidity_source_attested"] is False
    assert out["event_clock_mode"] == "daily_session_labels_not_exchange_timestamps"
    assert out["n_trades"] == 1
    fills = out["fills"]
    assert fills is not None and len(fills) == 1
    assert fills.index.is_unique
    assert fills["status"].tolist() == ["FILLED"]
    assert pd.api.types.is_integer_dtype(fills["ts_init"])
    assert pd.api.types.is_integer_dtype(fills["ts_last"])
    assert int(fills["ts_init"].iloc[0]) == int(idx[1].value)
    assert int(fills["ts_last"].iloc[0]) >= int(fills["ts_init"].iloc[0])
    native_execution = out["native_executions"].iloc[0]
    assert native_execution["ts_event"] == idx[1]
    assert native_execution["last_qty"] == "248"
    assert native_execution["last_px"] == "101.00"
    assert native_execution["commission"] == "12.52 USD"
    assert out["native_account_reconciled"] is True
    assert out["native_cash_snapshot"]["balance_total_usd"] == pytest.approx(74_939.48)
    assert out["native_positions_snapshot"]["SPY"] == pytest.approx(248.0)
    assert out["equity"].index.equals(idx)
    assert out["returns"].iloc[0] == pytest.approx(0.0)
    assert out["returns"].iloc[1] <= 0.0
