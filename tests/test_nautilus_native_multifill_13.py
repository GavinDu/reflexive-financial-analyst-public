from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip(
    "nautilus_trader", reason="native engine is installed in its dedicated CI job"
)

from reflexive.research.nautilus import bars_from_frame, make_equity
from reflexive.research.nautilus_execution_ledger import (
    native_order_state_supported,
    normalize_native_execution_receipts,
)
from reflexive.research.nautilus_report_coverage import require_execution_coverage
from reflexive.research.nautilus_settlement import build_observed_session_settlement


def test_native_nautilus_preserves_multiple_partial_fills_and_t_plus_one_receipts():
    from decimal import Decimal

    from nautilus_trader.backtest import BacktestEngine
    from nautilus_trader.common import LogLevel
    from nautilus_trader.config import (
        BacktestEngineConfig,
        LoggerConfig,
        StrategyConfig,
    )
    from nautilus_trader.execution import (
        LimitOrderPartialFillModel,
        MakerTakerFeeModel,
    )
    from nautilus_trader.model import (
        AccountType,
        BookType,
        Currency,
        OrderSide,
        Price,
        Quantity,
        TimeInForce,
        TraderId,
        Venue,
        OmsType,
        Money,
    )
    from nautilus_trader.trading import Strategy

    sessions = pd.bdate_range("2026-12-01", periods=3, tz="UTC")
    close = pd.Series([100.0, 100.0, 100.0], index=sessions, name="SPY")
    volume = pd.Series([1_000_000, 1_000_000, 1_000_000], index=sessions)
    instrument = make_equity("SPY")
    bars = bars_from_frame("SPY", close, volume=volume)
    bar_type = bars[0].bar_type
    venue = Venue("SIM")
    usd = Currency.from_str("USD")

    class _Config(StrategyConfig):
        def __init__(self):
            super().__init__()

    class _OnePartialLimitOrder(Strategy):
        def __init__(self):
            super().__init__(_Config())
            self.submitted = False

        def on_start(self):
            self.subscribe_bars(bar_type)

        def on_bar(self, bar):
            if self.submitted:
                return
            self.submitted = True
            order = self.order_factory.limit(
                instrument_id=instrument.id,
                order_side=OrderSide.BUY,
                quantity=Quantity.from_int(15),
                price=Price.from_str("100.00"),
                time_in_force=TimeInForce.GTC,
            )
            self.submit_order(order)

    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("RFA-MULTIFILL-TEST"),
            logging=LoggerConfig(stdout_level=LogLevel.ERROR),
        )
    )
    engine.add_venue(
        venue=venue,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        starting_balances=[Money(100_000.0, usd)],
        base_currency=usd,
        book_type=BookType.L1_MBP,
        bar_execution=True,
        fill_model=LimitOrderPartialFillModel(),
        fee_model=MakerTakerFeeModel(
            maker_rate=Decimal("0"),
            taker_rate=Decimal("0"),
        ),
    )
    engine.add_instrument(instrument)
    engine.add_data(bars)
    engine.add_strategy(_OnePartialLimitOrder())
    try:
        engine.run()
        orders = engine.generate_orders_report()
        executions = engine.generate_fills_report()
        account = engine.portfolio.account(venue)
        assert account is not None
        native_cash = float(account.balance_total().as_double())
        native_position = float(engine.portfolio.net_position(instrument.id))
    finally:
        engine.dispose()

    assert len(orders) == 1
    order = orders.iloc[0]
    assert order["status"] == "PARTIALLY_FILLED"
    assert float(order["quantity"]) == 15
    assert 0 < float(order["filled_qty"]) < float(order["quantity"])
    assert len(executions) >= 2
    assert executions.index.nunique() == 1
    assert executions["trade_id"].is_unique
    assert native_order_state_supported(order)
    require_execution_coverage(orders, executions, 1)

    normalized = normalize_native_execution_receipts(
        orders, executions, cost_bps=0.0
    )
    assert normalized["client_order_id"].nunique() == 1
    assert len(normalized) == len(executions)
    assert normalized["qty"].sum() == pytest.approx(float(order["filled_qty"]))
    assert native_position == pytest.approx(float(order["filled_qty"]))

    settlement, receipts = build_observed_session_settlement(
        normalized,
        sessions,
        starting_cash_usd=100_000.0,
        settlement_lag_sessions=1,
        prohibit_unsettled_sale_proceeds=True,
    )
    assert settlement.iloc[-1]["unsettled_cash_net_usd"] < 0
    assert settlement.iloc[-1]["available_cash_usd"] < settlement.iloc[-1]["settled_cash_usd"]
    assert settlement.iloc[-1]["total_cash_usd"] == pytest.approx(native_cash)
    assert receipts["trade_id"].is_unique
    assert receipts["settlement_status"].isin(["SETTLED", "PENDING"]).all()
