"""NautilusTrader event-driven backtest engine for the research sandbox.

The flexible setup: the promotion protocol (research.py) runs on either the
vectorized engine (fast screening) or NautilusTrader (event-driven realism +
research-to-live parity). Same gates, same reports -- the engine is a choice,
not a rewrite.

TargetWeightStrategy replays EOD target instructions through native order
states: a signal from date d is used only at the NEXT observed bar, and sparse
signals never silently become a daily-rebalanced strategy.

Market data, event clocks, source provenance, and settlement are not
independently attested. Pinned Nautilus v2 records native orders, executions,
USD commissions, cash, and positions; the reconstructed ledger must reconcile
to those receipts while refusing uncovered inventory and cash deficits. This
is not a fill-quality or vectorized NAV parity certificate.
The first actionable event must be STRICTLY later than the EOD signal.
"""

from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import pandas as pd

from reflexive.research.nautilus_financial_receipts import (
    require_final_balances,
    require_native_fee,
    require_position_reconciliation,
)
from reflexive.research.nautilus_report_coverage import require_execution_coverage

VENUE_NAME = "SIM"
MAX_NATIVE_VOLUME = 2**53 - 1


def _native_order_quantity_is_complete(order: object) -> bool:
    """Require a positive submitted quantity to equal the final filled quantity."""
    try:
        submitted = Decimal(str(order["quantity"]))
        filled = Decimal(str(order["filled_qty"]))
    except (InvalidOperation, KeyError, TypeError, ValueError):
        return False
    return (
        submitted.is_finite()
        and filled.is_finite()
        and submitted > 0
        and submitted == filled
    )


class NautilusOrderExecutionError(RuntimeError):
    """Keep every rejected native order attached to the fail-closed error."""

    def __init__(
        self,
        order_report: pd.DataFrame,
        *,
        volume_mode: str,
        execution_report: pd.DataFrame | None = None,
    ) -> None:
        self.order_report = order_report.copy(deep=True)
        self.execution_report = (
            execution_report.copy(deep=True)
            if isinstance(execution_report, pd.DataFrame)
            else None
        )
        self.volume_mode = volume_mode
        failures = []
        for order_id, row in self.order_report.iterrows():
            if row.get("status") != "FILLED" or not _native_order_quantity_is_complete(
                row
            ):
                failures.append(
                    f"{order_id}:{row.get('instrument_id')}:"
                    f"{row.get('status')}:"
                    f"qty={row.get('quantity')}:filled={row.get('filled_qty')}:"
                    f"liquidity={row.get('liquidity_side')}"
                )
        super().__init__(
            "Nautilus native orders were rejected or incompletely filled; fail closed "
            f"(volume_mode={volume_mode}; orders={'; '.join(failures)})"
        )


def _validate_assumed_volume(
    assumed_volume_per_bar: int | None,
    volume: pd.Series | pd.DataFrame | None = None,
) -> int | None:
    """Validate an explicit, model-only liquidity assumption."""
    if assumed_volume_per_bar is None:
        return None
    if (
        type(assumed_volume_per_bar) is not int
        or not 0 < assumed_volume_per_bar <= MAX_NATIVE_VOLUME
    ):
        raise ValueError(
            "assumed_volume_per_bar must be a positive representable integer"
        )
    if volume is not None:
        raise ValueError("assumed_volume_per_bar cannot override supplied volume")
    return assumed_volume_per_bar


def _volume_mode(
    weights: pd.DataFrame,
    volume: pd.DataFrame | None,
    assumed_volume_per_bar: int | None,
) -> str:
    if volume is None:
        return (
            "explicit_constant_model"
            if assumed_volume_per_bar is not None
            else "missing_unknown_no_liquidity"
        )
    supplied = volume.reindex(columns=weights.columns)
    if supplied.eq(0).all().all():
        return "provided_all_zero"
    return "provided_volume_unattested"


def _ns(ts) -> int:
    return int(pd.Timestamp(ts).value)


def _utc_session_days(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Coerce only the SESSION INDEX for accounting, not source data."""
    if index.tz is not None:
        return index.tz_convert("UTC").tz_localize(None).normalize()
    return index.normalize()


def _require_equity_symbol(ticker: str) -> None:
    """Fail closed for identifiable 24/7 crypto, futures and FX instruments.

    This adapter constructs an Equity, USD cash and whole-share lots for
    *every* symbol. Pretending BTC, gold futures or FX is a stock changes the
    venue, settlement, tick and funding model. Untyped unfamiliar symbols
    remain model-only and require a real instrument registry before approval.
    """
    from reflexive.core.config import OFFHOURS

    # Bare crypto names can ALSO be names of listed ETPs (e.g. BTC/ETH).
    # A ticker alone therefore cannot tell us which venue, precision,
    # settlement calendar and fractional lot constraints apply. Require an
    # explicit instrument registry before permitting these aliases.
    ambiguous_crypto_aliases = {
        "BTC",
        "ETH",
        "SOL",
        "PAXG",
        "DOGE",
        "USDT",
        "USDC",
    }
    if (
        not isinstance(ticker, str)
        or not ticker
        or ticker != ticker.strip()
        or ticker.upper() in ambiguous_crypto_aliases
        or "." in ticker
        or ticker in OFFHOURS
        or ticker.endswith(("-USD", "USDT", "=F", "=X"))
        or ticker.startswith("^")
    ):
        raise ValueError(
            "Nautilus v2 EOD adapter is equity-only; typed crypto/futures/FX "
            "and ambiguous dotted instrument IDs require a separate venue model"
        )


def _require_safe_native_price_conversion(source: pd.Series, field: str) -> None:
    """Reject integer precision loss and positive prices emitted as zero.

    The separate native cent guard also checks nonzero fractional prices.
    """
    integer_source = source.dtype.kind in "iu"
    for value in source.array:
        converted = float(value)
        if integer_source and int(value) != int(converted):
            raise ValueError(f"lossy native {field} price conversion")
        if converted < 0.01 and f"{converted:.2f}" == "0.00":
            raise ValueError(f"native {field} price rounds to zero")


def _require_native_cent_prices(source: pd.Series, field: str) -> None:
    """Require original numeric text to match the native USD cent string."""
    for value in source.array:
        if Decimal(str(value)) != Decimal(f"{float(value):.2f}"):
            raise ValueError(f"Nautilus native {field} cent precision unsupported")


def _validated_native_bar_inputs(
    ticker: str,
    close: pd.Series,
    ohlc: dict | None,
    volume: pd.Series | None,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series | None]:
    """Validate every provided OHLC/V source row before converting to bars.

    No silent fallback to Close when source OHLC or volume is partly absent.
    Close-only mode when ohlc=None is an expressly *synthetic flat bar*, and
    missing volume when volume=None is *unknown*, not verified zero trading.
    """
    _require_equity_symbol(ticker)
    if (
        not isinstance(close, pd.Series)
        or close.empty
        or not isinstance(close.index, pd.DatetimeIndex)
        or close.index.hasnans
        or not close.index.is_unique
        or not close.index.is_monotonic_increasing
        or getattr(close.dtype, "kind", "") not in "iuf"
    ):
        raise ValueError("Nautilus OHLC source requires sorted typed daily closes")
    prices = close.to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Nautilus OHLC close requires finite positive source prices")
    _require_safe_native_price_conversion(close, "Close")
    if volume is not None:
        if (
            not isinstance(volume, pd.Series)
            or not volume.index.equals(close.index)
            or getattr(volume.dtype, "kind", "") not in "iuf"
        ):
            raise ValueError(
                "Nautilus source volume must align to every observed session"
            )
        volumes = volume.to_numpy(dtype=float)
        if (
            not np.isfinite(volumes).all()
            or (volumes < 0).any()
            or (volumes > 2**53 - 1).any()
        ):
            raise ValueError(
                "Nautilus source volume must be nonnegative, finite and representable"
            )
    if ohlc is None:
        _require_native_cent_prices(close, "Close")
        return close, close, close, volume
    if not isinstance(ohlc, dict) or not {"Open", "High", "Low", "Close"}.issubset(
        ohlc
    ):
        raise ValueError(
            "Nautilus source OHLC requires complete Open/High/Low/Close panels"
        )
    values = {}
    for field in ("Open", "High", "Low", "Close"):
        panel = ohlc[field]
        if (
            not isinstance(panel, pd.DataFrame)
            or not panel.columns.is_unique
            or ticker not in panel
            or not panel.index.equals(close.index)
            or getattr(panel[ticker].dtype, "kind", "") not in "iuf"
        ):
            raise ValueError(
                "Nautilus source OHLC requires complete aligned ticker panels"
            )
        vector = panel[ticker].to_numpy(dtype=float)
        if not np.isfinite(vector).all() or (vector <= 0).any():
            raise ValueError(
                "Nautilus source OHLC contains nonfinite or nonpositive prices"
            )
        _require_safe_native_price_conversion(panel[ticker], field)
        values[field] = panel[ticker]
    o = values["Open"].to_numpy(dtype=float)
    h = values["High"].to_numpy(dtype=float)
    l = values["Low"].to_numpy(dtype=float)
    c = values["Close"].to_numpy(dtype=float)
    if not np.array_equal(c, prices):
        raise ValueError(
            "Nautilus OHLC close differs from marks (adjustment/source mismatch)"
        )
    if (h < np.maximum(o, c)).any() or (l > np.minimum(o, c)).any() or (h < l).any():
        raise ValueError("Nautilus source OHLC violates high/low price bounds")
    _require_native_cent_prices(close, "Close")
    for field, source in values.items():
        _require_native_cent_prices(source, field)
    return values["Open"], values["High"], values["Low"], volume


def _validate_inputs(
    close: pd.DataFrame,
    weights: pd.DataFrame,
    *,
    starting_balance: float,
    cost_bps: float,
) -> None:
    """Fail closed before importing optional native event-engine libraries."""
    if (
        not isinstance(close, pd.DataFrame)
        or not isinstance(weights, pd.DataFrame)
        or not isinstance(close.index, pd.DatetimeIndex)
        or not isinstance(weights.index, pd.DatetimeIndex)
        or len(close) < 3
        or close.columns.empty
        or weights.empty
        or "CASH" in close.columns
        or "CASH" in weights.columns
        or not close.index.is_unique
        or not weights.index.is_unique
        or not close.columns.is_unique
        or not weights.columns.is_unique
        or not close.index.is_monotonic_increasing
        or not weights.index.is_monotonic_increasing
        or not weights.index.isin(close.index).all()
        or set(weights.columns) - set(close.columns)
        or close.index.hasnans
        or weights.index.hasnans
    ):
        raise ValueError(
            "nautilus requires sorted unique, aligned event and EOD target inputs"
        )
    for symbol in close.columns:
        _require_equity_symbol(symbol)
    # One quote/close bar per UTC session. Two intraday bars in the same
    # session cannot be safely reduced to one mark-to-market point.
    close_days = _utc_session_days(close.index)
    weight_days = _utc_session_days(weights.index)
    if (
        not close_days.is_unique
        or not weight_days.is_unique
        or not weight_days.isin(close_days).all()
    ):
        raise ValueError("nautilus requires one actionable bar per UTC session")
    # This adapter models US-listed USD Equities, not a 24/7 venue.
    # A Saturday/Sunday bar in UTC is impossible as a regular US equity
    # close, and must not be simulated as an available native fill.
    # Weekday alone is not a claim that a holiday/half-day was tradable.
    if (close_days.day_of_week >= 5).any():
        raise ValueError(
            "nautilus equity EOD weekend bar requires typed venue calendar"
        )
    for frame in (close, weights):
        if any(getattr(dtype, "kind", "") not in "iuf" for dtype in frame.dtypes):
            raise ValueError("nautilus inputs must be typed numeric evidence")
        if not np.isfinite(frame.to_numpy(dtype=float)).all():
            raise ValueError("nautilus inputs must be finite")
    if (
        (close <= 0).any().any()
        or (weights < 0).any().any()
        or (weights.sum(axis=1) > 1 + 1e-12).any()
        or type(starting_balance) not in (int, float)
        or not math.isfinite(starting_balance)
        or starting_balance <= 0
        or type(cost_bps) not in (int, float)
        or not math.isfinite(cost_bps)
        or not 0 <= cost_bps <= 1000
    ):
        raise ValueError(
            "nautilus requires positive marks, long-only weights and bounded costs"
        )


def _validate_installed_engine() -> None:
    try:
        current = version("nautilus_trader")
    except PackageNotFoundError as exc:
        raise RuntimeError("install pinned NautilusTrader 2.x extra: .[nautilus]") from exc
    if current != "2.0.0rc10":
        raise RuntimeError(
            "NautilusTrader research adapter requires the pinned v2 PyO3 API; "
            "install nautilus_trader==2.0.0rc10"
        )


def make_equity(ticker: str, venue_name: str = VENUE_NAME, *, cost_bps: float = 0.0):
    """Build a whole-share v2 Equity; the venue owns its native fee model.

    The cost_bps argument remains in the public RFA helper signature; the
    actual native fee MUST be configured on BacktestEngine.add_venue().
    """
    _require_equity_symbol(ticker)
    from nautilus_trader.model import (
        Currency,
        Equity,
        InstrumentId,
        Price,
        Quantity,
        Symbol,
    )

    return Equity(
        instrument_id=InstrumentId.from_str(f"{ticker}.{venue_name}"),
        raw_symbol=Symbol(ticker),
        currency=Currency.from_str("USD"),
        price_precision=2,
        price_increment=Price.from_str("0.01"),
        lot_size=Quantity.from_int(1),
        ts_event=0,
        ts_init=0,
    )


def bars_from_frame(
    ticker: str,
    close: pd.Series,
    ohlc: dict | None = None,
    volume: pd.Series | None = None,
    venue_name: str = VENUE_NAME,
    *,
    assumed_volume_per_bar: int | None = None,
):
    """Build daily LAST bars without conflating unknown and zero liquidity.

    A missing volume series encodes zero native bar volume and therefore does
    not create an executable market. A caller may opt into a deterministic
    model-only constant capacity; that is an assumption, never sourced volume.
    """
    # Validate and emit from the same bounded private source snapshot.
    if (
        type(close) is not pd.Series
        or (volume is not None and type(volume) is not pd.Series)
        or (ohlc is not None and type(ohlc) is not dict)
    ):
        raise TypeError("native bars require plain source inputs")
    if (
        len(close) > 20_000
        or (volume is not None and len(volume) > 20_000)
        or (ohlc is not None and len(ohlc) > 16)
    ):
        raise ValueError("native bar source exceeds reviewed bounds")
    if ohlc is not None:
        if any(type(frame) is not pd.DataFrame for frame in ohlc.values()):
            raise TypeError("native bars require plain OHLC DataFrames")
        if any(
            len(frame) > 20_000 or len(frame.columns) > 256 or frame.size > 2_000_000
            for frame in ohlc.values()
        ):
            raise ValueError("native bar source exceeds reviewed bounds")
    close = close.copy(deep=True)
    volume = volume.copy(deep=True) if volume is not None else None
    ohlc = (
        {key: frame.copy(deep=True) for key, frame in ohlc.items()}
        if ohlc is not None
        else None
    )
    o, h, l, v = _validated_native_bar_inputs(ticker, close, ohlc, volume)
    assumed_volume_per_bar = _validate_assumed_volume(assumed_volume_per_bar, volume)
    from nautilus_trader.model import Bar, BarType, Price, Quantity

    bar_type = BarType.from_str(f"{ticker}.{venue_name}-1-DAY-LAST-EXTERNAL")
    bars = []
    for dt, px in close.items():
        ts = _ns(dt)
        q = lambda x: Price.from_str(f"{float(x):.2f}")
        # Unknown volume stays non-executable unless a caller explicitly
        # chooses the model-only capacity; supplied zero remains zero.
        bar_volume = (
            int(v.loc[dt])
            if v is not None
            else assumed_volume_per_bar
            if assumed_volume_per_bar is not None
            else 0
        )
        bars.append(
            Bar(
                bar_type=bar_type,
                open=q(o.loc[dt]),
                high=q(h.loc[dt]),
                low=q(l.loc[dt]),
                close=q(px),
                volume=Quantity.from_int(bar_volume),
                ts_event=ts,
                ts_init=ts,
            )
        )
    return bars


def _native_position(portfolio, instrument_id) -> float:
    """Read a genuine native net position; never convert API failure to FLAT.

    A missing/unreadable net position is not evidence of zero shares. This
    boundary accepts only native numeric/Decimal holdings and refuses
    nonfinite or untyped snapshots before any modeled order can be sized.
    """
    try:
        raw = portfolio.net_position(instrument_id)
    except Exception as exc:
        raise RuntimeError("Nautilus native portfolio position unavailable") from exc
    if isinstance(raw, (bool, np.bool_)) or not isinstance(
        raw, (int, float, Decimal, np.integer, np.floating)
    ):
        raise TypeError("Nautilus native portfolio position missing or untyped")
    position = float(raw)
    if not math.isfinite(position):
        raise ValueError("Nautilus native portfolio position nonfinite")
    return position


def _native_usd_commission(value: object) -> Decimal:
    """Parse the pinned native report's explicit USD Money representation."""
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?) USD", str(value).strip())
    if match is None:
        raise ValueError("Nautilus commission receipt must be a nonnegative USD amount")
    amount = Decimal(match.group(1))
    if not amount.is_finite() or amount < 0:
        raise ValueError("Nautilus commission receipt must be finite and nonnegative")
    return amount


def _strategy_class():
    from nautilus_trader.config import StrategyConfig
    from nautilus_trader.model import OrderSide, Quantity, Venue
    from nautilus_trader.trading import Strategy

    class TargetWeightConfig(StrategyConfig):
        """v2 PyO3 config; assign fields after base initialization."""

        def __init__(
            self,
            *,
            venue: str = VENUE_NAME,
            tolerance: float = 1e-4,
            modeled_cost_bps: float = 5.0,
            **_kwargs: object,
        ) -> None:
            super().__init__()
            self.venue = venue
            self.tolerance = tolerance
            self.modeled_cost_bps = modeled_cost_bps

    class TargetWeightStrategy(Strategy):
        """Replay a target-weight frame through real order states."""

        def __init__(self, config: TargetWeightConfig) -> None:
            super().__init__(config)
            self._bar_types: list = []
            self._last_marks: dict[str, float] = {}
            self._weights: pd.DataFrame | None = None
            self._w_index: pd.DatetimeIndex | None = None
            self._source_sessions: pd.DatetimeIndex | None = None

        def set_weights(
            self, weights: pd.DataFrame, bar_types: list, source_index: pd.DatetimeIndex
        ) -> None:
            w = weights.copy()
            w.index = pd.DatetimeIndex(w.index)
            if w.index.tz is not None:
                w.index = w.index.tz_convert("UTC").tz_localize(None)
            w.index = w.index.normalize()
            self._weights = w
            self._w_index = self._weights.index
            self._source_sessions = _utc_session_days(source_index)
            if not self._source_sessions.is_unique:
                raise ValueError("Nautilus source must have one bar per UTC session")
            self._bar_types = bar_types

        def on_start(self) -> None:
            for bt in self._bar_types:
                self.subscribe_bars(bt)

        def on_bar(self, bar) -> None:
            if self._weights is None or self._source_sessions is None:
                return
            venue = Venue(self.config.venue)
            ts = (
                pd.Timestamp(bar.ts_event, unit="ns", tz="UTC")
                .tz_localize(None)
                .normalize()
            )
            idx = self._source_sessions.get_indexer([ts])[0]
            if idx < 0:
                raise ValueError(
                    "Nautilus bar event missing from observed source sessions"
                )
            if idx == 0:
                return
            # A signal at close t executes exactly once, on the NEXT
            # observed venue bar t+1. Never turn a sparse target instruction
            # into a daily rebalance using the last target forever.
            signal_day = self._source_sessions[idx - 1]
            if signal_day not in self._w_index:
                return
            row = self._weights.loc[signal_day]
            ticker = bar.bar_type.instrument_id.symbol.value
            if ticker not in row.index:
                return
            w = float(row[ticker])
            price = bar.close.as_double()
            if price <= 0:
                return
            self._last_marks[ticker] = price
            # A CASH account reports cash, not total portfolio equity.
            # Never size long-only positions on a margin balance that can
            # finance purchases the offline paper policy never approved.
            account = self.portfolio.account(venue)
            if account is None:
                raise ValueError("Nautilus cash account unavailable")
            total_balance = account.balance_total()
            free_balance = account.balance_free()
            if total_balance is None or free_balance is None:
                raise ValueError("Nautilus cash account lacks USD balances")
            cash = float(total_balance.as_double())
            free_cash = float(free_balance.as_double())
            if (
                not math.isfinite(cash)
                or cash < 0
                or not math.isfinite(free_cash)
                or free_cash < 0
            ):
                raise ValueError("Nautilus cash account not reconciled")
            marked_inventory = 0.0
            for bt in self._bar_types:
                iid = bt.instrument_id
                sym = iid.symbol.value
                held = _native_position(self.portfolio, iid)
                if held < 0:
                    raise ValueError("Nautilus strategy would require short financing")
                if held and sym not in self._last_marks:
                    raise ValueError("Nautilus open inventory has no available mark")
                marked_inventory += held * self._last_marks.get(sym, 0.0)
            equity = cash + marked_inventory
            if not math.isfinite(equity) or equity <= 0:
                raise ValueError("Nautilus marked portfolio equity invalid")
            current = _native_position(self.portfolio, bar.bar_type.instrument_id)
            target_qty = round(w * equity / price)
            delta = target_qty - round(current)
            if delta > 0:
                # Fee-adjusted hard cap: free cash, not hypothetical
                # available margin. Orders beyond this are not submitted.
                cost_multiplier = 1 + self.config.modeled_cost_bps / 10000
                affordable = math.floor(free_cash / (price * cost_multiplier))
                delta = min(delta, affordable)
            if abs(delta) < 1:
                return
            order = self.order_factory.market(
                instrument_id=bar.bar_type.instrument_id,
                order_side=OrderSide.BUY if delta > 0 else OrderSide.SELL,
                quantity=Quantity.from_int(abs(delta)),
            )
            self.submit_order(order)

    return TargetWeightConfig, TargetWeightStrategy


def _equity_from_fills(
    fills: pd.DataFrame,
    close: pd.DataFrame,
    starting_balance: float,
    *,
    cost_bps: float = 0.0,
    native_executions: pd.DataFrame | None = None,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.DataFrame]:
    """Reconcile one native execution per final order into a cash ledger.

    Prices, quantities, timestamps and commissions come from Nautilus's
    execution report. Multi-execution/partial order sequences remain
    unsupported and fail closed rather than being collapsed to an average.
    """
    if (
        type(starting_balance) not in (float, int)
        or not math.isfinite(starting_balance)
        or starting_balance <= 0
        or type(cost_bps) not in (float, int)
        or not math.isfinite(cost_bps)
        or not 0 <= cost_bps <= 1000
    ):
        raise ValueError("invalid Nautilus starting cash or modeled fee policy")
    if (
        not isinstance(fills, pd.DataFrame)
        or fills.empty
        or not fills.columns.is_unique
        or not {
            "status",
            "ts_last",
            "avg_px",
            "quantity",
            "filled_qty",
            "side",
            "instrument_id",
        }.issubset(fills.columns)
    ):
        raise RuntimeError("missing independently inspectable Nautilus order report")
    # One row is one modeled final-order event, identified by a unique
    # client-order key. Duplicate/replayed order rows must never mint an
    # extra position or cash flow. DataFrame index is native client_order_id.
    if (
        not fills.index.is_unique
        or fills.index.hasnans
        or (
            "client_order_id" in fills.columns
            and (
                fills["client_order_id"].isna().any()
                or not fills["client_order_id"].is_unique
            )
        )
    ):
        raise ValueError("Nautilus duplicate or missing client order identifier")
    # A final FILLED status does not prove there were no intermediate partial
    # executions. In particular, the report cannot establish queue priority.
    if not fills["status"].eq("FILLED").all():
        raise RuntimeError("unmodeled partial, cancelled or rejected Nautilus fills")
    if (
        not isinstance(native_executions, pd.DataFrame)
        or not native_executions.columns.is_unique
        or not {
            "instrument_id",
            "order_side",
            "last_qty",
            "last_px",
            "currency",
            "ts_event",
            "commission",
        }.issubset(native_executions.columns)
        or not native_executions.index.is_unique
        or native_executions.index.hasnans
        or set(native_executions.index) != set(fills.index)
    ):
        raise RuntimeError(
            "native execution receipts do not map one-to-one to final orders"
        )
    rows = []
    for order_id, order in fills.iterrows():
        if not _native_order_quantity_is_complete(order):
            raise RuntimeError(
                f"native order {order_id} did not fill its full submitted quantity"
            )
        execution = native_executions.loc[order_id]
        if isinstance(execution, pd.DataFrame):
            raise TypeError(
                f"native order {order_id} has multiple execution events; "
                "partial sequence is not modeled"
            )
        try:
            qty = float(execution["last_qty"])
            px = float(execution["last_px"])
            order_qty = float(order["filled_qty"])
            order_px = float(order["avg_px"])
            ts_ns = _native_report_epoch_ns(execution["ts_event"])
            order_ts_ns = int(order["ts_last"])
        except TypeError as exc:
            raise TypeError(
                f"invalid native execution receipt type for order {order_id}"
            ) from exc
        except (ValueError, OverflowError) as exc:
            raise ValueError(
                f"invalid native execution receipt for order {order_id}"
            ) from exc
        if (
            str(execution["currency"]) != "USD"
            or str(execution["order_side"]) != str(order["side"])
            or str(execution["instrument_id"]) != str(order["instrument_id"])
            or qty != order_qty
            or not math.isclose(px, order_px, rel_tol=0.0, abs_tol=1e-9)
            or ts_ns != order_ts_ns
        ):
            raise ValueError(f"native execution/order report mismatch for {order_id}")
        fee = _native_usd_commission(execution["commission"])
        require_native_fee(execution["last_qty"], execution["last_px"], fee, cost_bps)
        order_commissions = order.get("commissions")
        if (
            not isinstance(order_commissions, (list, tuple))
            or len(order_commissions) != 1
            or _native_usd_commission(order_commissions[0]) != fee
        ):
            raise ValueError(
                f"native order/execution commission mismatch for {order_id}"
            )
        rows.append(
            {
                "client_order_id": order_id,
                "instrument_id": str(execution["instrument_id"]),
                "side": str(execution["order_side"]),
                "qty": qty,
                "px": px,
                "ts_ns": ts_ns,
                "native_fee": float(fee),
            }
        )
    f = pd.DataFrame(rows).set_index("client_order_id")
    f["ts"] = pd.to_datetime(f["ts_ns"], unit="ns", utc=True).dt.tz_localize(None)
    f["signed_qty"] = f["qty"] * f["side"].map({"BUY": 1, "SELL": -1})
    f["ticker"] = f["instrument_id"].astype(str).str.split(".").str[0]
    # The adapter explicitly simulates ONLY equities on its SIM venue.
    # Do not collapse "SPY.OTHER" or "SPY.SIM.FORGED" onto SPY.SIM.
    valid_ids = {f"{symbol}.{VENUE_NAME}" for symbol in close.columns}
    if not f["instrument_id"].isin(valid_ids).all() or any(
        not isinstance(symbol, str) or not symbol or "." in symbol
        for symbol in close.columns
    ):
        raise ValueError(
            "Nautilus order report contains invalid or unknown fill instrument/venue"
        )
    if (
        f["ts"].isna().any()
        or f[["px", "qty", "signed_qty"]].isna().any().any()
        or not np.isfinite(f[["px", "qty", "signed_qty"]].to_numpy()).all()
        or (f["px"] <= 0).any()
        or (f["qty"] <= 0).any()
        # Total Equity order filled quantity is integral. Crucially,
        # the reported avg_px is a weighted average over executions and
        # may be sub-tick even when EACH actual execution obeyed ticks.
        # Individual execution ticks cannot be checked from this report.
        or (f["qty"] != np.floor(f["qty"])).any()
        or not f["side"].isin(["BUY", "SELL"]).all()
        or (set(f["ticker"]) - set(close.columns))
    ):
        raise ValueError(
            "Nautilus order report contains invalid or unknown fill evidence"
        )
    # Stable order is used only for identical timestamps. Such ties are NOT
    # original exchange sequencing; do not certify intra-timestamp parity.
    f = f.sort_values("ts", kind="stable")
    f["notional"] = f["qty"] * f["px"]
    f["fee"] = f["native_fee"]
    f["cash_flow"] = -f["signed_qty"] * f["px"] - f["fee"]
    if not np.isfinite(f[["notional", "fee", "cash_flow"]].to_numpy()).all():
        raise ValueError("Nautilus native fill value or fee overflow")

    days = _utc_session_days(pd.DatetimeIndex(close.index))
    if not days.is_unique:
        raise ValueError("Nautilus marks include duplicate UTC sessions")
    if not f["ts"].dt.normalize().isin(days).all():
        raise ValueError("Nautilus fill occurred outside observed market sessions")
    pos = pd.DataFrame(0.0, index=days, columns=close.columns)
    cash = pd.Series(float(starting_balance), index=days)
    turnover = pd.Series(0.0, index=days)
    fees = pd.Series(0.0, index=days)
    # Checking daily NET flows is insufficient: a morning unfunded purchase
    # or naked sale can be hidden by a later opposite-side trade on that day.
    available_cash = float(starting_balance)
    positions = {ticker: 0.0 for ticker in close.columns}
    for _, r in f.iterrows():
        ticker = r["ticker"]
        signed_qty = float(r["signed_qty"])
        next_position = positions[ticker] + signed_qty
        if not math.isfinite(next_position) or next_position < -1e-10:
            raise ValueError(
                "Nautilus simulated fill requires uncovered short inventory"
            )
        next_cash = available_cash + float(r["cash_flow"])
        if not math.isfinite(next_cash) or next_cash < -1e-8:
            raise ValueError(
                "Nautilus simulated fills exceeded available cash: "
                f"timestamp={r['ts']}, ticker={ticker}, "
                f"prior_cash={available_cash:.8f}, "
                f"modeled_cash_delta={float(r['cash_flow']):.8f}, "
                f"cash_deficit={-next_cash:.8f}, "
                f"order_notional={float(r['notional']):.8f}, "
                f"native_fee={float(r['fee']):.8f}"
            )
        positions[ticker] = next_position
        available_cash = next_cash
        day = r["ts"].normalize()
        pos.loc[day:, ticker] += signed_qty
        cash.loc[day:] += float(r["cash_flow"])
        turnover.loc[day] += float(r["notional"])
        fees.loc[day] += float(r["fee"])

    # Mark against observed source sessions, never a fabricated market holiday.
    px = close.copy()
    px.index = days
    if not np.isfinite(px.to_numpy(dtype=float)).all() or (px <= 0).any().any():
        raise ValueError("Nautilus source close has missing or invalid marks")
    if (cash < -1e-8).any() or not np.isfinite(cash.to_numpy()).all():
        raise ValueError("Nautilus simulated fills exceeded available cash")
    equity = cash + (pos * px).sum(axis=1)
    if not np.isfinite(equity.to_numpy()).all() or (equity <= 0).any():
        raise ValueError("Nautilus fills exhausted portfolio NAV")
    turnover = turnover / equity
    # Preserve the exact source index for matched economic comparisons.
    equity.index = close.index
    turnover.index = close.index
    cash.index = close.index
    fees.index = close.index
    pos.index = close.index
    return equity, turnover, fees, cash, pos


def _validate_native_order_coverage(
    fills: pd.DataFrame | None, total_orders: object
) -> int:
    """Require the native final-order report to cover EVERY submitted order.

    A successful model cannot report only its favorable fills while hiding
    rejected, cancelled, omitted or missing orders. This does not certify
    venue individual executions or partial-fill timing.
    """
    if (
        isinstance(total_orders, (bool, np.bool_))
        or not isinstance(total_orders, (int, np.integer))
        or total_orders < 0
    ):
        raise RuntimeError("Nautilus native total order count missing or invalid")
    if fills is not None and not isinstance(fills, pd.DataFrame):
        raise TypeError("Nautilus final order evidence has an unsupported type")
    n_reported = 0 if fills is None else len(fills)
    if n_reported != int(total_orders):
        raise RuntimeError(
            "Nautilus native order report incomplete or count mismatched: "
            f"submitted={total_orders}, report_rows={n_reported}"
        )
    return int(total_orders)


def _native_report_epoch_ns(value: object) -> int:
    """Lossless UTC nanoseconds from pinned native Timestamp or integer epoch."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("Nautilus native fill timestamp must be exact UTC nanoseconds")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, pd.Timestamp):
        if pd.isna(value) or value.tzinfo is None:
            raise ValueError("Nautilus native fill timestamp requires aware UTC clock")
        return int(value.tz_convert("UTC").value)
    raise TypeError("Nautilus native fill timestamp must be exact UTC nanoseconds")


def _validate_native_fill_signal_coverage(
    fills: pd.DataFrame | None,
    close: pd.DataFrame,
    weights: pd.DataFrame,
) -> int:
    """Validate coarse native order/issued-signal causality (NOT broker proof).

    Every final order must belong to a risky instrument with an actually
    recorded EOD target at least one observed session earlier. There can be
    at most ONE order per instrument per prior target event. Check that this
    inequality holds cumulatively at each fill time, not just at the end:
    a future instruction cannot justify a fabricated earlier fill.

    Native final reports contain only the *last* aggregate fill timestamp.
    This test does not claim knowledge of order-submission, exchange ACK,
    queue priority, earlier partial fills or original venue custody.
    """
    if fills is None:
        return 0
    if (
        not isinstance(fills, pd.DataFrame)
        or not isinstance(close, pd.DataFrame)
        or not isinstance(weights, pd.DataFrame)
        or not isinstance(close.index, pd.DatetimeIndex)
        or not isinstance(weights.index, pd.DatetimeIndex)
        or close.index.hasnans
        or weights.index.hasnans
        or not close.index.is_unique
        or not close.index.is_monotonic_increasing
        or not weights.index.is_unique
        or not weights.index.is_monotonic_increasing
    ):
        raise ValueError("Nautilus native signal/fill source contract invalid")
    if fills.empty:
        return 0
    if not {"ts_last", "instrument_id"}.issubset(fills.columns):
        raise ValueError("Nautilus native signal/fill source contract invalid")

    days = _utc_session_days(close.index)
    source_signals = _utc_session_days(weights.index)
    if (
        not days.is_unique
        or not source_signals.is_unique
        or not source_signals.isin(days).all()
    ):
        raise ValueError("Nautilus native signal/fill sessions ambiguous")
    issued_indices = days.get_indexer(source_signals)
    # Native report clock and minimal integer-epoch fixtures share this
    # lossless adapter. Floating nanoseconds (precision loss), bools,
    # strings and timezone-naive datetimes are never accepted.
    epoch_ns = [_native_report_epoch_ns(ts) for ts in fills["ts_last"].to_list()]
    try:
        event_ts = pd.to_datetime(
            np.asarray(epoch_ns, dtype=np.int64), unit="ns", utc=True
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Nautilus native fill timestamp invalid") from exc
    event_days = event_ts.tz_localize(None).normalize()
    fill_idx = days.get_indexer(event_days)
    if (fill_idx < 0).any():
        raise ValueError("Nautilus native final order filled outside available session")

    # A final aggregate order may complete later than its submission, so
    # require a prior eligible instruction and sufficient cumulative
    # issued-order capacity, not unjustified exact fill-day equality.
    count = 0
    valid_instruments = {f"{symbol}.{VENUE_NAME}": symbol for symbol in weights.columns}
    seen_per_symbol: dict[str, int] = {}
    for j in np.argsort(fill_idx, kind="stable"):
        instrument = fills["instrument_id"].iloc[int(j)]
        if not isinstance(instrument, str) or instrument not in valid_instruments:
            raise ValueError("Nautilus native fill has no issued instrument target")
        symbol = valid_instruments[instrument]
        seen_per_symbol[symbol] = seen_per_symbol.get(symbol, 0) + 1
        eligible = int(np.count_nonzero(issued_indices + 1 <= fill_idx[int(j)]))
        if seen_per_symbol[symbol] > eligible:
            raise ValueError(
                "Nautilus native fill before actionable signal or excess per-symbol orders"
            )
        count += 1
    return count


def _validate_native_order_initiation_clock(
    fills: pd.DataFrame | None,
    close: pd.DataFrame,
    weights: pd.DataFrame,
) -> int:
    """Check each modeled order creation against exactly ONE next-bar target.

    Unlike a last-fill-time-only check, ts_init cannot be justified by
    trading instructions issued AFTER an order was created. Require
    one native modeled order per (instrument, source-session target).
    The timestamps are from the SAME SIMULATOR, NOT signed broker facts.
    """
    if fills is None:
        return 0
    if (
        not isinstance(fills, pd.DataFrame)
        or not isinstance(close, pd.DataFrame)
        or not isinstance(weights, pd.DataFrame)
        or not isinstance(close.index, pd.DatetimeIndex)
        or not isinstance(weights.index, pd.DatetimeIndex)
        or close.index.hasnans
        or weights.index.hasnans
        or not close.index.is_unique
        or not weights.index.is_unique
        or not close.index.is_monotonic_increasing
        or not weights.index.is_monotonic_increasing
    ):
        raise ValueError("Nautilus native order creation evidence missing or invalid")
    if fills.empty:
        return 0
    if not {"ts_init", "ts_last", "instrument_id"}.issubset(fills.columns):
        raise ValueError("Nautilus native order creation evidence missing or invalid")

    days = _utc_session_days(close.index)
    signal_days = _utc_session_days(weights.index)
    if (
        not days.is_unique
        or not signal_days.is_unique
        or not signal_days.isin(days).all()
    ):
        raise ValueError("Nautilus native initiation source sessions ambiguous")
    # A signal at the final available bar has NO eligible future action.
    positions = days.get_indexer(signal_days)
    allowed_action_indices = {int(v + 1) for v in positions if 0 <= v < len(days) - 1}
    expected_instruments = {f"{symbol}.{VENUE_NAME}" for symbol in weights.columns}
    seen: set[tuple[str, int]] = set()
    for row in fills.itertuples(index=False):
        symbol_id = row.instrument_id
        if not isinstance(symbol_id, str) or symbol_id not in expected_instruments:
            raise ValueError("Nautilus native order instrument has no issued target")
        init_ns = _native_report_epoch_ns(row.ts_init)
        last_ns = _native_report_epoch_ns(row.ts_last)
        if last_ns < init_ns:
            raise ValueError("Nautilus native fill preceded modeled order creation")
        try:
            init_day = (
                pd.Timestamp(init_ns, unit="ns", tz="UTC").tz_localize(None).normalize()
            )
        except (OverflowError, ValueError, TypeError) as exc:
            raise ValueError(
                "Nautilus native initiation timestamp out of range"
            ) from exc
        init_pos = int(days.get_indexer([init_day])[0])
        if init_pos not in allowed_action_indices:
            raise ValueError("Nautilus order created without prior eligible signal")
        # A session DATE is not a tradeable event clock. On this EOD-only
        # adapter the strategy may create an order only when the actual
        # next observed Bar(ts_event) is delivered, not at an invented
        # 09:30 or 00:01 time earlier on the same UTC session day.
        # Compare exact UTC nanoseconds before treating the native order
        # as causally linked to a source bar. No claim of original venue ACK.
        bar_event_ns = _ns(close.index[init_pos])
        if init_ns != bar_event_ns:
            raise ValueError(
                "Nautilus order creation not at exact observed source bar event"
            )
        key = (symbol_id, init_pos)
        if key in seen:
            raise ValueError(
                "Nautilus repeated native order for one instrument and signal"
            )
        seen.add(key)
    return len(seen)


def run_nautilus_backtest(
    close: pd.DataFrame,
    weights: pd.DataFrame,
    ohlc: dict | None = None,
    volume: pd.DataFrame | None = None,
    starting_balance: float = 1_000_000.0,
    cost_bps: float = 5.0,
    log_level: str = "ERROR",
    *,
    assumed_volume_per_bar: int | None = None,
) -> dict:
    """Event-driven backtest of a target-weight frame. Returns equity curve,
    daily returns, complete native order/execution reports and engine counters.

    Missing volume remains unknown and non-executable by default. A caller
    may explicitly provide a constant synthetic bar capacity for close-only
    research; that result is model-only and never source-liquidity evidence.
    """
    # Entirely missing rows before indicator warm-up are NO SIGNAL.
    # They are not zero-weight execution instructions. Partial/embedded
    # NaNs and any unsupported shorts remain invalid.
    if isinstance(weights, pd.DataFrame):
        weights = weights.dropna(how="all")
    _validate_inputs(
        close, weights, starting_balance=starting_balance, cost_bps=cost_bps
    )
    if volume is not None and (
        not isinstance(volume, pd.DataFrame)
        or not volume.index.equals(close.index)
        or not volume.columns.is_unique
        or set(weights.columns) - set(volume.columns)
    ):
        raise ValueError(
            "Nautilus supplied volume panel must cover every traded ticker/session"
        )
    assumed_volume_per_bar = _validate_assumed_volume(assumed_volume_per_bar, volume)
    for ticker in weights.columns:
        _validated_native_bar_inputs(
            ticker, close[ticker], ohlc, volume[ticker] if volume is not None else None
        )
    volume_mode = _volume_mode(weights, volume, assumed_volume_per_bar)
    _validate_installed_engine()
    from nautilus_trader.backtest import BacktestEngine
    from nautilus_trader.common import LogLevel
    from nautilus_trader.config import BacktestEngineConfig, LoggerConfig
    from nautilus_trader.execution import MakerTakerFeeModel
    from nautilus_trader.model import (
        AccountType,
        BookType,
        Currency,
        Money,
        OmsType,
        TraderId,
        Venue,
    )

    tickers = [c for c in weights.columns if not c.startswith("_")]
    weights = weights.reindex(columns=tickers)
    venue = Venue(VENUE_NAME)

    TargetWeightConfig, TargetWeightStrategy = _strategy_class()
    usd = Currency.from_str("USD")
    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("RESEARCH-001"),
            logging=LoggerConfig(stdout_level=getattr(LogLevel, log_level.upper())),
        )
    )
    engine.add_venue(
        venue=venue,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        starting_balances=[Money(starting_balance, usd)],
        base_currency=usd,
        book_type=BookType.L1_MBP,
        bar_execution=True,
        # An EXTERNAL EOD bar only updates the native L1 matching book when
        # bar_execution=True; otherwise subscribed callbacks could still fire
        # but no actual modeled order execution would be validated.
        # In v2 the fee model lives on the venue, never on Equity.
        fee_model=MakerTakerFeeModel(
            maker_rate=Decimal(str(cost_bps / 10_000.0)),
            taker_rate=Decimal(str(cost_bps / 10_000.0)),
        ),
    )
    instruments, bar_types, all_bars = {}, [], []
    for t in tickers:
        if t not in close.columns:
            continue
        inst = make_equity(t, cost_bps=cost_bps)
        instruments[t] = inst
        engine.add_instrument(inst)
        bars = bars_from_frame(
            t,
            close[t],
            ohlc,
            volume[t] if volume is not None else None,
            assumed_volume_per_bar=assumed_volume_per_bar,
        )
        bar_types.append(bars[0].bar_type if bars else None)
        all_bars.extend(bars)
    bar_types = [bt for bt in bar_types if bt is not None]
    all_bars.sort(key=lambda b: b.ts_event)
    engine.add_data(all_bars)

    strategy = TargetWeightStrategy(
        config=TargetWeightConfig(modeled_cost_bps=cost_bps)
    )
    strategy.set_weights(weights, bar_types, close.index)
    engine.add_strategy(strategy)
    # Missing native result/report is NOT a flat no-trade simulation. Never
    # silently replace unavailable order evidence with an empty ledger.
    # Disposal is mandatory even when run(), report(), or result() raises.
    try:
        engine.run()
        try:
            # v2's order-fills report hides unfilled orders and converts
            # native nanosecond timestamps. A complete ORDERS report retains
            # every status and original ts_init/ts_last integer clocks.
            fills = engine.generate_orders_report()
            native_executions = engine.generate_fills_report()
            native_positions_report = engine.generate_positions_report()
            native_account_report = engine.generate_account_report(venue=venue)
            account = engine.portfolio.account(venue)
            if account is None:
                raise RuntimeError("Nautilus native cash account unavailable")
            total_balance = account.balance_total()
            free_balance = account.balance_free()
            if total_balance is None or free_balance is None:
                raise RuntimeError("Nautilus native cash balances unavailable")
            native_cash_snapshot = {
                "balance_total_usd": float(total_balance.as_double()),
                "balance_free_usd": float(free_balance.as_double()),
            }
            native_positions_snapshot = {
                ticker: _native_position(engine.portfolio, instrument.id)
                for ticker, instrument in instruments.items()
            }
            res = engine.get_result()
            if res is None:
                raise RuntimeError("Nautilus v2 returned no native result")
            stats = {
                "total_events": res.total_events,
                "total_orders": res.total_orders,
                "total_positions": res.total_positions,
                "elapsed_time": res.elapsed_time_secs,
            }
        except Exception as exc:
            raise RuntimeError(
                "Nautilus native final-order evidence or result unavailable"
            ) from exc
    finally:
        engine.dispose()

    total_orders = _validate_native_order_coverage(fills, stats["total_orders"])
    if _validate_native_fill_signal_coverage(fills, close, weights) != total_orders:
        raise RuntimeError("Nautilus signal/order causal coverage incomplete")
    if _validate_native_order_initiation_clock(fills, close, weights) != total_orders:
        raise RuntimeError("Nautilus native order initiation chronology incomplete")
    if (
        fills is not None
        and len(fills)
        and (
            not fills["status"].eq("FILLED").all()
            or any(
                not _native_order_quantity_is_complete(row)
                for _, row in fills.iterrows()
            )
        )
    ):
        raise NautilusOrderExecutionError(
            fills, volume_mode=volume_mode, execution_report=native_executions
        )
    require_execution_coverage(fills, native_executions, total_orders)
    if not len(fills):
        # flat fold: the strategy held zero weight the whole window
        idx = close.index
        rets = pd.Series(0.0, index=idx)
        equity_adj = pd.Series(starting_balance, index=idx)
        native_fee_usd = pd.Series(0.0, index=idx)
        modeled_cash = pd.Series(float(starting_balance), index=idx)
        modeled_positions = pd.DataFrame(0.0, index=idx, columns=close.columns)
    else:
        equity, _turnover, native_fee_usd, modeled_cash, modeled_positions = (
            _equity_from_fills(
                fills,
                close,
                starting_balance,
                cost_bps=cost_bps,
                native_executions=native_executions,
            )
        )
        rets = equity.pct_change().fillna(0)
        if not np.isfinite(rets.to_numpy()).all() or (rets <= -1).any():
            raise RuntimeError("unmodeled cost or execution exhausted Nautilus NAV")
        equity_adj = equity
    account_report_ok = (
        isinstance(native_account_report, pd.DataFrame)
        and not native_account_report.empty
        and native_account_report.columns.is_unique
        and {"total", "free", "currency"}.issubset(native_account_report.columns)
        and native_account_report["currency"].eq("USD").all()
    )
    if not account_report_ok:
        raise RuntimeError("Nautilus native USD account report unavailable or invalid")
    require_final_balances(
        native_account_report["total"].iloc[-1],
        native_account_report["free"].iloc[-1],
        native_cash_snapshot["balance_total_usd"],
        native_cash_snapshot["balance_free_usd"],
        modeled_cash.iloc[-1],
    )
    unregistered_source_symbols = require_position_reconciliation(
        native_positions_snapshot,
        modeled_positions,
        weights.columns,
        close.columns,
    )
    return {
        "engine": "nautilus_trader_2.0.0rc10_offline",
        "execution_fidelity": (
            "native_bar_execution_single_execution_per_order_with_native_cash_and_fee_reconciliation"
        ),
        "original_partial_execution_sequence_attested": False,
        "market_ohlcv_source_attested": False,
        "ohlc_mode": "supplied_complete"
        if ohlc is not None
        else "synthetic_close_only_flat_bar",
        "volume_mode": volume_mode,
        "assumed_volume_per_bar": assumed_volume_per_bar,
        "liquidity_source_attested": False,
        "event_clock_mode": "daily_session_labels_not_exchange_timestamps",
        "security_settlement_mode": "not_simulated_no_T_plus_cycle",
        "security_settlement_attested": False,
        "source_truth_attested": False,
        "fill_quality_attested": False,
        "native_submitted_orders_matched_report_rows": True,
        "native_final_orders_have_prior_target_coverage": True,
        "native_order_submission_timestamps_attested": False,
        "native_simulator_initiation_vs_target_clock_checked": True,
        "original_broker_initiation_clock_attested": False,
        "native_per_execution_fill_sequence_attested": False,
        "parity_certified": False,
        "promotion_authorized": False,
        "broker_execution_allowed": False,
        "native_executions": native_executions,
        "native_positions_report": native_positions_report,
        "native_account_report": native_account_report,
        "native_cash_snapshot": native_cash_snapshot,
        "native_positions_snapshot": native_positions_snapshot,
        "native_position_scope": "registered_target_instruments",
        "native_position_unregistered_source_symbols": unregistered_source_symbols,
        "native_account_reconciled": True,
        "native_fee_usd": native_fee_usd,
        "equity": equity_adj,
        "returns": rets,
        "fills": fills,
        "stats": stats,
        "n_trades": total_orders,
    }


def walk_forward_nautilus(
    close: pd.DataFrame,
    build_state,
    weight_fn,
    ohlc: dict | None = None,
    volume: pd.DataFrame | None = None,
    macro: pd.DataFrame | None = None,
    train_days: int = 756,
    test_days: int = 63,
    step_days: int | None = None,
    cost_bps: float = 5,
    starting_balance: float = 1_000_000.0,
    freq: int = 252,
    *,
    assumed_volume_per_bar: int | None = None,
) -> dict:
    """One funded native engine for all chronological OOS folds (model-only).

    At every train-end close, calculate exactly one frozen target from
    observations no later than that close. A single Nautilus cash account
    then trades at the next eligible bar and carries cash/positions between
    folds. This removes fold-reset compounding and spurious daily rebalances.

    Neither native order simulation nor local fill reconstruction establishes
    vendor PIT truth, broker custody, external approval or OOS profitability.
    All outputs remain research-only and economic promotion is fail-closed.
    """
    if (
        type(train_days) is not int
        or train_days < 2
        or type(test_days) is not int
        or test_days < 2
    ):
        raise ValueError("Nautilus walk-forward requires train_days and test_days >= 2")
    step = test_days if step_days is None else step_days
    if type(step) is not int or step != test_days:
        raise ValueError(
            "Nautilus walk-forward requires nonoverlapping contiguous test folds"
        )
    if (
        not isinstance(close, pd.DataFrame)
        or not isinstance(close.index, pd.DatetimeIndex)
        or close.index.hasnans
        or not close.index.is_unique
        or not close.index.is_monotonic_increasing
    ):
        raise ValueError("Nautilus walk-forward requires unique sorted source sessions")
    for name, panel in (("volume", volume), ("macro", macro)):
        if panel is not None and (
            not isinstance(panel, pd.DataFrame) or not panel.index.equals(close.index)
        ):
            raise ValueError(
                f"Nautilus walk-forward {name} must align to source sessions"
            )
    if ohlc is not None and (
        not isinstance(ohlc, dict)
        or any(
            not isinstance(panel, pd.DataFrame) or not panel.index.equals(close.index)
            for panel in ohlc.values()
        )
    ):
        raise ValueError("Nautilus walk-forward OHLC must align to source sessions")
    if (
        type(starting_balance) not in (int, float)
        or not math.isfinite(starting_balance)
        or starting_balance <= 0
    ):
        raise ValueError("Nautilus walk-forward requires positive finite starting cash")

    from .risk import risk_report

    idx = close.index
    folds: list[dict] = []
    targets: list[pd.DataFrame] = []
    symbols: list[str] | None = None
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
        if not isinstance(w, pd.DataFrame) or w.empty or not w.columns.is_unique:
            raise ValueError(
                "Nautilus walk-forward strategy needs typed training weights"
            )
        w = w[[c for c in w.columns if isinstance(c, str) and not c.startswith("_")]]
        if not len(w.columns) or set(w.columns) - set(close.columns):
            raise ValueError("Nautilus walk-forward has invalid risky asset universe")
        if symbols is None:
            symbols = list(w.columns)
        elif set(w.columns) != set(symbols):
            # A changed asset universe must explicitly liquidate or add
            # instruments; never silently orphan previously held shares.
            raise ValueError(
                "Nautilus walk-forward instrument universe changed between folds"
            )
        # A partially undefined training decision is NOT an instruction
        # to liquidate whichever instrument lacks a weight. The raw native
        # API rejects partial NaN targets, so the walk-forward wrapper must
        # not silently turn them into zero-weight trades before validation.
        # Preserve the legacy all-undefined -> synthetic CASH convention,
        # but disclose it explicitly as modeled, not a witnessed signal.
        last_raw = w.iloc[-1].reindex(symbols)
        if any(getattr(dtype, "kind", "") not in "iuf" for dtype in w[symbols].dtypes):
            raise ValueError(
                "Nautilus OOS target weights must be strictly typed numeric"
            )
        all_undefined = bool(last_raw.isna().all())
        if last_raw.isna().any() and not all_undefined:
            raise ValueError(
                "Nautilus OOS partially unknown target weights cannot be zero-filled"
            )
        last = last_raw.fillna(0.0)
        numeric_last = last.to_numpy(dtype=float)
        if (
            not np.isfinite(numeric_last).all()
            or (numeric_last < 0).any()
            or numeric_last.sum() > 1 + 1e-12
        ):
            raise ValueError(
                "Nautilus OOS target weights must be finite long-only and funded"
            )
        signal_at = idx[start - 1]
        targets.append(
            pd.DataFrame(
                [last.to_numpy()],
                index=pd.DatetimeIndex([signal_at]),
                columns=symbols,
            )
        )
        folds.append(
            {
                "train_start": str(idx[tr.start]),
                "train_end": str(idx[tr.stop - 1]),
                "test_start": str(idx[te.start]),
                "test_end": str(idx[te.stop - 1]),
                "signal_at": str(signal_at),
                "all_undefined_signal_treated_as_synthetic_cash": all_undefined,
                "test_start_position": start,
                "test_end_exclusive_position": te.stop,
            }
        )
        start += step
    if not folds:
        raise ValueError("no complete folds: need train_days + test_days <= len(close)")

    # Exactly one known train-close context bar, then ALL contiguous OOS
    # periods. No engine restart at the second (or subsequent) fold.
    replay = slice(train_days - 1, start)
    replay_index = idx[replay]
    test_index = idx[train_days:start]
    scheduled = pd.concat(targets).reindex(columns=symbols)
    if (
        not scheduled.index.is_unique
        or not scheduled.index.is_monotonic_increasing
        or not scheduled.index.isin(replay_index[:-1]).all()
    ):
        raise ValueError(
            "Nautilus walk-forward signal timestamps are not prior source bars"
        )
    result = run_nautilus_backtest(
        close.iloc[replay],
        scheduled,
        ohlc={name: panel.iloc[replay] for name, panel in ohlc.items()}
        if ohlc is not None
        else None,
        volume=volume.iloc[replay] if volume is not None else None,
        cost_bps=cost_bps,
        starting_balance=starting_balance,
        assumed_volume_per_bar=assumed_volume_per_bar,
    )
    native_returns = result.get("returns")
    native_nav = result.get("equity")
    if (
        not isinstance(native_returns, pd.Series)
        or not isinstance(native_nav, pd.Series)
        or not native_returns.index.equals(replay_index)
        or not native_nav.index.equals(replay_index)
        or not np.isfinite(native_returns.to_numpy(dtype=float)).all()
        or not np.isfinite(native_nav.to_numpy(dtype=float)).all()
        or (native_nav <= 0).any()
        or abs(float(native_returns.iloc[0])) > 1e-12
        or abs(float(native_nav.iloc[0]) - starting_balance) > 1e-7
    ):
        raise ValueError(
            "Nautilus OOS native NAV/return evidence incomplete or pre-signal profit"
        )
    implied = (
        native_nav.iloc[1:].to_numpy(dtype=float)
        / (native_nav.iloc[:-1].to_numpy(dtype=float))
        - 1.0
    )
    if not np.allclose(
        native_returns.iloc[1:].to_numpy(dtype=float), implied, rtol=1e-8, atol=1e-8
    ):
        raise ValueError(
            "Nautilus OOS return sequence does not reconcile to one funded NAV"
        )
    if (
        result.get("broker_execution_allowed") is not False
        or result.get("native_submitted_orders_matched_report_rows") is not True
    ):
        raise ValueError("Nautilus OOS native modeled order coverage is unverified")
    fills = result.get("fills")
    if fills is not None and not isinstance(fills, pd.DataFrame):
        raise TypeError("Nautilus OOS native fill report has unsupported type")
    if (
        type(result.get("n_trades")) is not int
        or result["n_trades"] < 0
        or (0 if fills is None else len(fills)) != result["n_trades"]
    ):
        raise ValueError("Nautilus OOS order count does not reconcile to final report")
    # A no-order CASH portfolio cannot mint or lose money from marks:
    # no dividends, interest or financing are modeled in this adapter.
    # This independent conservation check rejects synthetic/native
    # evidence that reports phantom profits without any fill receipts.
    if result["n_trades"] == 0 and not np.allclose(
        native_nav.to_numpy(dtype=float), starting_balance, rtol=0.0, atol=1e-8
    ):
        raise ValueError("Nautilus OOS all-cash no-order NAV conservation failed")
    filled_days = (
        pd.to_datetime(fills["ts_last"], unit="ns", utc=True).dt.normalize()
        if fills is not None and len(fills)
        else pd.DatetimeIndex([], tz="UTC")
    )
    if len(filled_days) and filled_days.isna().any():
        raise ValueError("Nautilus OOS fill contains invalid timestamp")
    for fold in folds:
        te = slice(
            fold.pop("test_start_position"), fold.pop("test_end_exclusive_position")
        )
        days = _utc_session_days(idx[te]).tz_localize("UTC")
        fold["n_trades"] = int(filled_days.isin(days).sum())
    if sum(f["n_trades"] for f in folds) != result["n_trades"]:
        raise ValueError(
            "Nautilus OOS native orders fall outside held-out source sessions"
        )

    rets = native_returns.iloc[1:]
    nav = native_nav.iloc[1:] / starting_balance
    if not rets.index.equals(test_index) or not nav.index.equals(test_index):
        raise ValueError("Nautilus OOS heldout sessions do not match original source")
    # NAV is reconstructed from one native event-account, not stitched
    # per-fold compounded percentages with fresh starting balances.
    stats = {
        "total_return": float(nav.iloc[-1] - 1.0),
        "n_days": len(rets),
        "n_folds": len(folds),
        "n_native_orders": result["n_trades"],
    }
    return {
        "returns": rets,
        "equity": nav,
        "risk": risk_report(rets, freq=freq),
        "stats": stats,
        "folds": folds,
        "n_folds": len(folds),
        "execution_clock": "train_end_signal_to_first_test_observed_bar",
        "liquidity_assumption": (
            "explicit_constant_model"
            if assumed_volume_per_bar is not None and volume is None
            else "provided_volume_unattested"
            if volume is not None
            else "missing_unknown_no_liquidity"
        ),
        "native_account_reconciled": (result.get("native_account_reconciled") is True),
        "security_settlement_mode": result.get(
            "security_settlement_mode", "not_reported"
        ),
        "security_settlement_attested": (
            result.get("security_settlement_attested") is True
        ),
        "daily_rebalance_assumed": False,
        "n_undefined_signals_modeled_as_cash": sum(
            bool(f["all_undefined_signal_treated_as_synthetic_cash"]) for f in folds
        ),
        "all_undefined_cash_policy_source_intent_attested": False,
        "native_engine_runs": 1,
        "modeled_cross_fold_account_continuity": True,
        # The simulation's account is NOT an independently attested broker
        # holding; preserve the registry's fail-closed empirical gate.
        "cross_fold_account_continuity_verified": False,
        "economic_oos_promotion_eligible": False,
        "original_broker_execution_attested": False,
        "source_truth_attested": False,
        "paper_risk_on_allowed": False,
        "broker_execution_allowed": False,
    }
