"""NautilusTrader event-driven backtest engine for the research sandbox.

The flexible setup: the promotion protocol (research.py) runs on either the
vectorized engine (fast screening) or NautilusTrader (event-driven realism +
research-to-live parity). Same gates, same reports -- the engine is a choice,
not a rewrite.

TargetWeightStrategy replays a daily target-weight frame through real order
states: on each bar it sizes ``target_qty = w * equity / price`` and submits
market orders for the delta vs the live net position. No look-ahead: the
weight row for date d is only consulted on d's bar.

Costs: Nautilus runs fee-free here; turnover costs are applied post-hoc from
weight changes at ``cost_bps`` -- the same convention as the vectorized
engine -- so the two engines stay directly comparable.
"""
from __future__ import annotations

from decimal import Decimal

import pandas as pd

VENUE_NAME = "SIM"


def _ns(ts) -> int:
    return int(pd.Timestamp(ts).value)


def make_equity(ticker: str, venue_name: str = VENUE_NAME):
    """Build a Nautilus Equity instrument for a ticker."""
    from nautilus_trader.model.currencies import USD
    from nautilus_trader.model.identifiers import InstrumentId, Symbol, Venue
    from nautilus_trader.model.instruments import Equity
    from nautilus_trader.model.objects import Price, Quantity

    iid = InstrumentId(Symbol(ticker), Venue(venue_name))
    return Equity(
        instrument_id=iid,
        raw_symbol=Symbol(ticker),
        currency=USD,
        price_precision=2,
        price_increment=Price.from_str("0.01"),
        lot_size=Quantity.from_str("1"),
        ts_event=0,
        ts_init=0,
    )


def bars_from_frame(ticker: str, close: pd.Series,
                    ohlc: dict | None = None,
                    volume: pd.Series | None = None,
                    venue_name: str = VENUE_NAME):
    """Daily LAST bars for one ticker."""
    from nautilus_trader.model.data import Bar, BarType, BarSpecification
    from nautilus_trader.model.enums import BarAggregation, PriceType
    from nautilus_trader.model.identifiers import InstrumentId, Symbol, Venue
    from nautilus_trader.model.objects import Price, Quantity

    iid = InstrumentId(Symbol(ticker), Venue(venue_name))
    bar_type = BarType(iid, BarSpecification(1, BarAggregation.DAY, PriceType.LAST))
    o = (ohlc or {}).get("Open", {}).get(ticker)
    h = (ohlc or {}).get("High", {}).get(ticker)
    l = (ohlc or {}).get("Low", {}).get(ticker)
    v = volume[ticker] if volume is not None and ticker in volume else None

    bars = []
    for dt, px in close.items():
        if pd.isna(px) or px <= 0:
            continue
        ts = _ns(dt)
        q = lambda x: Price.from_str(f"{float(x):.2f}")  # noqa: E731
        bars.append(Bar(
            bar_type,
            q(o.loc[dt] if o is not None and dt in o.index else px),
            q(h.loc[dt] if h is not None and dt in h.index else px),
            q(l.loc[dt] if l is not None and dt in l.index else px),
            q(px),
            Quantity.from_str(str(int(v.loc[dt]) if v is not None and dt in v.index else 0)),
            ts, ts,
        ))
    return bars


def _strategy_class():
    from nautilus_trader.config import StrategyConfig
    from nautilus_trader.model.enums import OrderSide
    from nautilus_trader.model.identifiers import Venue
    from nautilus_trader.model.objects import Quantity
    from nautilus_trader.trading.strategy import Strategy

    class TargetWeightConfig(StrategyConfig, frozen=True):
        venue: str = VENUE_NAME
        tolerance: float = 1e-4  # min |weight change| worth trading

    class TargetWeightStrategy(Strategy):
        """Replay a target-weight frame through real order states."""

        def __init__(self, config: TargetWeightConfig) -> None:
            super().__init__(config)
            self._bar_types: list = []
            self._weights: pd.DataFrame | None = None
            self._w_index: pd.DatetimeIndex | None = None

        def set_weights(self, weights: pd.DataFrame, bar_types: list) -> None:
            w = weights.copy()
            w.index = pd.DatetimeIndex(w.index).normalize()
            self._weights = w.fillna(0)
            self._w_index = self._weights.index
            self._bar_types = bar_types

        def on_start(self) -> None:
            for bt in self._bar_types:
                self.subscribe_bars(bt)

        def on_bar(self, bar) -> None:
            if self._weights is None:
                return
            venue = Venue(self.config.venue)
            ts = pd.Timestamp(bar.ts_event, unit="ns").normalize()
            past = self._w_index[self._w_index <= ts]
            if len(past) == 0:
                return
            row = self._weights.loc[past[-1]]
            ticker = bar.bar_type.instrument_id.symbol.value
            if ticker not in row.index:
                return
            w = float(row[ticker])
            instrument = self.cache.instrument(bar.bar_type.instrument_id)
            price = bar.close.as_double()
            if price <= 0:
                return
            try:
                equity = float(self.portfolio.account(venue).balance_total().as_double())
            except Exception:  # noqa: BLE001
                return
            target_qty = int(round(w * equity / price))
            try:
                current = float(self.portfolio.net_position(bar.bar_type.instrument_id))
            except Exception:  # noqa: BLE001
                current = 0.0
            delta = target_qty - int(round(current))
            if abs(delta) < 1:
                return
            order = self.order_factory.market(
                instrument_id=bar.bar_type.instrument_id,
                order_side=OrderSide.BUY if delta > 0 else OrderSide.SELL,
                quantity=Quantity(abs(delta), 0),
            )
            self.submit_order(order)

    return TargetWeightConfig, TargetWeightStrategy


def _equity_from_fills(fills: pd.DataFrame, close: pd.DataFrame,
                      starting_balance: float) -> tuple[pd.Series, pd.Series]:
    """Reconstruct daily equity + turnover from the fills report.

    signed_qty is + for BUY, - for SELL; cash pays signed_qty * avg_px.
    Equity(t) = cash(t) + sum over instruments of position(t) * close(t).
    """
    f = fills[fills["status"] == "FILLED"].copy()
    if not len(f):
        raise RuntimeError("no filled orders in nautilus run")
    f["ts"] = pd.to_datetime(pd.to_numeric(f["ts_last"]), unit="ns", utc=True).dt.tz_localize(None)
    f["px"] = pd.to_numeric(f["avg_px"].astype(str), errors="coerce")
    f["qty"] = pd.to_numeric(f["filled_qty"].astype(str), errors="coerce")
    f["signed_qty"] = f["qty"] * f["side"].map({"BUY": 1, "SELL": -1}).fillna(0)
    f["ticker"] = f["instrument_id"].astype(str).str.split(".").str[0]
    f = f.sort_values("ts").dropna(subset=["px", "signed_qty"])
    f["cash_flow"] = -f["signed_qty"] * f["px"]
    f["notional"] = f["qty"] * f["px"]

    days = pd.DatetimeIndex(close.index).normalize()
    eq_idx = pd.DatetimeIndex(sorted(set(days) | set(f["ts"].dt.normalize())))
    pos = pd.DataFrame(0.0, index=eq_idx, columns=[c for c in close.columns])
    cash = pd.Series(starting_balance, index=eq_idx)
    turnover = pd.Series(0.0, index=eq_idx)
    for _, r in f.iterrows():
        d = r["ts"].normalize()
        if r["ticker"] in pos.columns:
            pos.loc[d:, r["ticker"]] += r["signed_qty"]
        cash.loc[d:] += r["cash_flow"]
        turnover.loc[d] += r["notional"]
    px = close.reindex(eq_idx).ffill()
    equity = cash + (pos * px).sum(axis=1)
    turnover = turnover / equity.replace(0, pd.NA)
    return equity, turnover.fillna(0)


def run_nautilus_backtest(close: pd.DataFrame, weights: pd.DataFrame,
                          ohlc: dict | None = None,
                          volume: pd.DataFrame | None = None,
                          starting_balance: float = 1_000_000.0,
                          cost_bps: float = 5.0,
                          log_level: str = "ERROR") -> dict:
    """Event-driven backtest of a target-weight frame. Returns equity curve,
    daily returns (cost-adjusted), fills, and engine counters."""
    from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig
    from nautilus_trader.config import LoggingConfig
    from nautilus_trader.model.currencies import USD
    from nautilus_trader.model.enums import AccountType, OmsType
    from nautilus_trader.model.identifiers import TraderId, Venue
    from nautilus_trader.model.objects import Money

    tickers = [c for c in weights.columns if not c.startswith("_")]
    weights = weights.reindex(columns=tickers).fillna(0)
    venue = Venue(VENUE_NAME)

    TargetWeightConfig, TargetWeightStrategy = _strategy_class()
    engine = BacktestEngine(config=BacktestEngineConfig(
        trader_id=TraderId("RESEARCH-001"),
        logging=LoggingConfig(log_level=log_level),
    ))
    engine.add_venue(
        venue=venue,
        oms_type=OmsType.HEDGING,
        account_type=AccountType.MARGIN,
        starting_balances=[Money(starting_balance, USD)],
        base_currency=USD,
    )
    instruments, bar_types, all_bars = {}, [], []
    for t in tickers:
        if t not in close.columns:
            continue
        inst = make_equity(t)
        instruments[t] = inst
        engine.add_instrument(inst)
        bars = bars_from_frame(t, close[t], ohlc, volume)
        bar_types.append(bars[0].bar_type if bars else None)
        all_bars.extend(bars)
    bar_types = [bt for bt in bar_types if bt is not None]
    all_bars.sort(key=lambda b: b.ts_event)
    engine.add_data(all_bars)

    strategy = TargetWeightStrategy(config=TargetWeightConfig())
    strategy.set_weights(weights, bar_types)
    engine.add_strategy(strategy)
    engine.run()

    try:
        fills = engine.trader.generate_order_fills_report()
    except Exception:  # noqa: BLE001
        fills = None
    try:
        res = engine.get_result()
        stats = {"total_events": res.total_events, "total_orders": res.total_orders,
                 "total_positions": res.total_positions,
                 "elapsed_time": res.elapsed_time}
    except Exception:  # noqa: BLE001
        stats = {}
    finally:
        engine.dispose()

    if fills is None or not len(fills):
        # flat fold: the strategy held zero weight the whole window
        idx = pd.DatetimeIndex(close.index).normalize()
        rets = pd.Series(0.0, index=idx)
        equity_adj = pd.Series(starting_balance, index=idx)
    else:
        # exact equity from fills (positions marked to close daily)
        equity, turnover = _equity_from_fills(fills, close, starting_balance)
        rets = equity.pct_change().fillna(0)
        # turnover costs, same convention as the vectorized engine
        rets = rets - turnover * cost_bps / 1e4
        equity_adj = (1 + rets).cumprod() * starting_balance
    return {
        "equity": equity_adj,
        "returns": rets,
        "fills": fills,
        "stats": stats,
        "n_trades": stats.get("total_orders", 0),
    }


def walk_forward_nautilus(close: pd.DataFrame, build_state, weight_fn,
                          ohlc: dict | None = None,
                          volume: pd.DataFrame | None = None,
                          macro: pd.DataFrame | None = None,
                          train_days: int = 756, test_days: int = 63,
                          step_days: int | None = None, cost_bps: float = 5,
                          starting_balance: float = 1_000_000.0,
                          freq: int = 252) -> dict:
    """Anchored walk-forward on the Nautilus engine.

    Identical frozen-weight semantics to risk.walk_forward: each fold builds
    the market state on the train window only, takes the strategy's last
    weight row, and holds it through the test window -- this time replayed
    through real order states. Returns are concatenated across folds, so the
    two engines are directly comparable in the promotion protocol.
    """
    from .risk import risk_report

    step_days = step_days or test_days
    idx = close.index
    folds, all_rets = [], []
    start = train_days
    while start + test_days <= len(idx):
        tr = slice(start - train_days, start)
        te = slice(start, start + test_days)
        state = build_state(
            close.iloc[tr],
            volume.iloc[tr] if volume is not None else None,
            macro=macro.iloc[tr] if macro is not None else None,
        )
        w = weight_fn(state)
        w = w[[c for c in w.columns if not c.startswith("_")]]
        last = w.iloc[-1]
        w_test = pd.DataFrame([last.values] * test_days,
                              index=idx[te], columns=w.columns)
        out = run_nautilus_backtest(
            close.iloc[te], w_test,
            ohlc={k: df.iloc[te] for k, df in (ohlc or {}).items()} or None,
            volume=volume.iloc[te] if volume is not None else None,
            cost_bps=cost_bps, starting_balance=starting_balance,
        )
        folds.append({"train_start": str(idx[tr.start]),
                      "train_end": str(idx[tr.stop - 1]),
                      "test_start": str(idx[te.start]),
                      "test_end": str(idx[te.stop - 1]),
                      "n_trades": out["n_trades"]})
        all_rets.append(out["returns"])
        start += step_days
    if not folds:
        raise ValueError("no complete folds: need train_days + test_days <= len(close)")
    rets = pd.concat(all_rets)
    eq = (1 + rets).cumprod()
    return {
        "returns": rets,
        "risk": risk_report(rets, freq=freq),
        "stats": {"total_return": float(eq.iloc[-1] - 1),
                  "n_days": len(rets), "n_folds": len(folds)},
        "folds": folds,
        "n_folds": len(folds),
    }
