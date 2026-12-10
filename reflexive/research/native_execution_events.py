"""Validate modeled NautilusTrader v1 individual fills against final orders.

The order-fill report is one row per order. The fills report is one row
per execution, indexed by client order ID. This only reconciles simulator
receipts. It does not attest market data, actual venue fills or PnL timing.
"""
from __future__ import annotations

import re
from datetime import datetime
from decimal import Decimal, InvalidOperation, localcontext
from functools import wraps

import numpy as np
import pandas as pd

_MAX_ROWS = 20_000
_MAX_QTY = Decimal(2**53 - 1)
_AVG_PRICE_TOLERANCE = Decimal("0.00000001")


def _fixed_model_decimal_precision(function):
    """Do not let caller process-wide Decimal precision change replay math.

    Inputs are bounded to 64 decimal characters and 20,000 receipts;
    128 significant digits cover quantity * price and portfolio sums.
    This is deterministic model arithmetic, not a native tick contract.
    """
    @wraps(function)
    def guarded(*args, **kwargs):
        with localcontext() as ctx:
            ctx.prec = 128
            return function(*args, **kwargs)
    return guarded


def _id(value: object, field: str) -> str:
    # Native IDs are opaque; do not normalize away whitespace or hidden
    # control characters and accidentally treat distinct ledger receipts as
    # canonical execution identities.
    if (type(value) is not str or not 0 < len(value.strip()) <= 128
            or value != value.strip() or not value.isprintable()):
        raise ValueError(f"invalid modeled {field} identity")
    return value


def _decimal(value: object, field: str) -> Decimal:
    # Only concrete Python/numpy reporter scalars are admissible. Subclasses
    # can override __str__/__len__ to turn a negative native quantity into
    # a positive modeled fill or evade the receipt-text size limit.
    accepted = (str, int, float, Decimal,
                np.int8, np.int16, np.int32, np.int64,
                np.uint8, np.uint16, np.uint32, np.uint64,
                np.float16, np.float32, np.float64, np.longdouble)
    if type(value) not in accepted:
        raise ValueError(f"invalid modeled {field} decimal")
    try:
        rendered = str(value)
        if len(rendered) > 64:
            raise ValueError(f"invalid modeled {field} decimal")
        number = Decimal(rendered)
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ValueError(f"invalid modeled {field} decimal") from exc
    # Bound magnitude and precision before any modeled cash arithmetic.
    # This is not a tick-size/lot-size or genuine native execution check.
    if (not number.is_finite() or number <= 0
            or not -32 <= number.adjusted() <= 32):
        raise ValueError(f"invalid modeled {field} decimal")
    return number


def _commission(value: object) -> Decimal:
    """Only explicit bounded modeled USD fee receipts; no inferred rebate."""
    if (type(value) is not str or len(value) > 48
            or re.fullmatch(r"(?:0|[1-9][0-9]{0,11})(?:\.[0-9]{1,8})? USD",
                            value) is None):
        raise ValueError("invalid modeled USD execution commission")
    return Decimal(value.removesuffix(" USD"))


def _clock(value: object, field: str) -> int:
    # NautilusTrader v1 reporter has already converted ns to datetime.
    # Accept only ordinary aware Python/Pandas clocks, never overloaded
    # datetime subclasses or string/integer timestamps at this boundary.
    message = f"invalid modeled {field} aware clock"
    if type(value) not in (pd.Timestamp, datetime) or pd.isna(value):
        raise ValueError(message)
    try:
        stamp = pd.Timestamp(value)
        if stamp.tzinfo is None:
            raise ValueError(message)
        return int(stamp.tz_convert("UTC").value)
    except (OverflowError, ValueError, TypeError) as exc:
        # Aware datetimes beyond the signed nanosecond epoch range are not
        # valid receipt clocks. Pandas otherwise leaks an OverflowError.
        raise ValueError(message) from exc


@_fixed_model_decimal_precision
def reconcile_native_execution_events(
    final_orders: pd.DataFrame,
    execution_events: pd.DataFrame,
) -> dict:
    """Independently reconcile aggregate final orders to individual fills.

    No EOD source-bar execution, fee, queue-priority, broker or vendor
    attestation is produced. Cash/PnL session attribution remains blocked
    until each native event is independently mapped to its source bar.
    """
    if type(final_orders) is not pd.DataFrame or type(execution_events) is not pd.DataFrame:
        raise TypeError("native reports must be DataFrames")
    # Reject oversized or hostile native reports before privately copying.
    # The same captured pair must supply order IDs, individual fees and
    # execution counts throughout this independent model reconciliation.
    if (len(final_orders) > _MAX_ROWS or len(execution_events) > _MAX_ROWS
            or len(final_orders.columns) > 128 or len(execution_events.columns) > 128
            or final_orders.size > 2_000_000 or execution_events.size > 2_000_000):
        raise ValueError("native execution report exceeds reviewed bounds")
    # Nonempty v1 reporter IDs must use an ordinary pandas Index; specialized
    # index subclasses can lie about uniqueness and collapse duplicate order
    # records into one dictionary key while reporting two reconciled orders.
    if ((len(final_orders) and type(final_orders.index) is not pd.Index)
            or (len(execution_events) and type(execution_events.index) is not pd.Index)):
        raise ValueError("native final/individual fill report incomplete")
    final_orders = pd.DataFrame.copy(final_orders, deep=True)
    execution_events = pd.DataFrame.copy(execution_events, deep=True)
    if (not final_orders.columns.is_unique
            or not execution_events.columns.is_unique):
        raise ValueError("native execution report exceeds reviewed bounds")
    # DataFrame.empty also returns True for NONZERO rows with zero columns.
    # Only truly zero-row paired native reports may claim zero executions.
    if len(final_orders) == 0 and len(execution_events) == 0:
        return {
            "schema": "rfa/native-individual-fill-reconciliation/1",
            "status": "MODEL_ONLY_ZERO_EVENTS", "n_orders": 0,
            "n_executions": 0, "n_multi_execution_orders": 0,
            "individual_execution_row_order_attested": False,
            "modeled_usd_commissions_in_individual_receipts": "0",
            "modeled_commission_cash_ledger_reconciled": False,
            "per_execution_source_bar_reconciled": False,
            "original_broker_receipts_attested": False,
            "broker_execution_allowed": False,
        }
    required_order = {"status", "filled_qty", "avg_px", "ts_last",
                      "instrument_id", "side"}
    required_exec = {"last_qty", "last_px", "ts_event", "ts_init",
                     "trade_id", "event_id", "instrument_id", "order_side",
                     "currency", "commission"}
    if (final_orders.empty or execution_events.empty
            or not required_order.issubset(final_orders.columns)
            or not required_exec.issubset(execution_events.columns)):
        raise ValueError("native final/individual fill report incomplete")
    # Pandas caches is_unique/hasnans on even an EXACT ordinary pd.Index.
    # Deep copying the frame preserves caller-supplied cache entries. Validate
    # source client identities from actual bounded label values, not metadata.
    try:
        final_ids = tuple(_id(client_id, "client order")
                          for client_id in pd.Index.__iter__(final_orders.index))
        tuple(_id(client_id, "execution client order")
              for client_id in pd.Index.__iter__(execution_events.index))
    except ValueError as exc:
        raise ValueError("native final/individual fill report incomplete") from exc
    if len(set(final_ids)) != len(final_ids):
        raise ValueError("native final/individual fill report incomplete")
    if (final_orders.index.name != "client_order_id"
            or execution_events.index.name != "client_order_id"):
        raise ValueError("native reports require client_order_id indexes")

    orders = {_id(client_id, "client order"): row
              for client_id, row in final_orders.iterrows()}
    per_order: dict[str, list] = {client_id: [] for client_id in orders}
    seen_events: set[str] = set()
    # Trade IDs must identify distinct venue model executions across the
    # whole batch, not merely within one client order.
    seen_trades: set[str] = set()
    commission_total = Decimal(0)
    for client_id, event in execution_events.iterrows():
        client_id = _id(client_id, "execution client order")
        if client_id not in per_order:
            raise ValueError("native execution references unknown final order")
        _id(event["instrument_id"], "execution instrument")
        order = orders[client_id]
        if (event["instrument_id"] != order["instrument_id"]
                or event["order_side"] != order["side"]
                or event["order_side"] not in ("BUY", "SELL")):
            raise ValueError("native execution instrument or side contradicts final order")
        event_id = _id(event["event_id"], "execution event")
        trade_id = _id(event["trade_id"], "execution trade")
        if event_id in seen_events or trade_id in seen_trades:
            raise ValueError("duplicate native execution event or trade")
        seen_events.add(event_id)
        seen_trades.add(trade_id)
        if type(event["currency"]) is not str or event["currency"] != "USD":
            raise ValueError("native equity execution requires modeled USD currency")
        commission_total += _commission(event["commission"])
        event_ns = _clock(event["ts_event"], "execution")
        init_ns = _clock(event["ts_init"], "execution first-known processing")
        if init_ns < event_ns:
            raise ValueError("native execution processed before event timestamp")
        quantity = _decimal(event["last_qty"], "execution quantity")
        price = _decimal(event["last_px"], "execution price")
        if quantity != quantity.to_integral_value() or quantity > _MAX_QTY:
            raise ValueError("native equity execution has nonintegral quantity")
        per_order[client_id].append((event_ns, quantity, price))

    n_multi = 0
    for client_id, final in orders.items():
        _id(final["instrument_id"], "final instrument")
        if type(final["side"]) is not str or final["side"] not in ("BUY", "SELL"):
            raise ValueError("native final order side invalid")
        if type(final["status"]) is not str or final["status"] != "FILLED":
            raise ValueError("native order not fully filled")
        events = per_order[client_id]
        if not events:
            raise ValueError("native final order missing individual executions")
        times = [event[0] for event in events]
        # Nautilus v1's reporter sorts by client_order_id, not by ts_event.
        # Equal-client rows are NOT source-authoritative sequence evidence.
        # Reconcile against the latest explicit event clock, not row order.
        last = _clock(final["ts_last"], "final order")
        if max(times) != last:
            raise ValueError("native final order clock differs from latest execution")
        qty = sum((event[1] for event in events), Decimal(0))
        expected_qty = _decimal(final["filled_qty"], "final quantity")
        if qty != expected_qty:
            raise ValueError("native final order quantity differs from executions")
        weighted = sum((event[1] * event[2] for event in events), Decimal(0)) / qty
        reported = _decimal(final["avg_px"], "final average price")
        if abs(weighted - reported) > _AVG_PRICE_TOLERANCE:
            raise ValueError("native final average price differs from executions")
        n_multi += len(events) > 1

    return {
        "schema": "rfa/native-individual-fill-reconciliation/1",
        "status": "MODEL_ONLY_EXECUTIONS_RECONCILED",
        "n_orders": len(final_orders),
        "n_executions": len(execution_events),
        "n_multi_execution_orders": int(n_multi),
        "individual_execution_row_order_attested": False,
        "modeled_usd_commissions_in_individual_receipts": str(commission_total),
        "modeled_commission_cash_ledger_reconciled": False,
        "per_execution_source_bar_reconciled": False,
        "original_broker_receipts_attested": False,
        "broker_execution_allowed": False,
    }


def read_native_v1_reports(trader: object) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read BOTH v1 report snapshots from the same modeled trader object.

    Never substitute the aggregate report for absent individual events.
    The caller must halt its engine before this read and ensure no concurrent
    producer mutates the cache; this helper is not a locking/custody proof.
    """
    final_reader = getattr(trader, "generate_order_fills_report", None)
    event_reader = getattr(trader, "generate_fills_report", None)
    if not callable(final_reader) or not callable(event_reader):
        raise RuntimeError(  # noqa: TRY004
            "Nautilus v1 individual execution reporter unavailable"
        )
    # Capture the bounded final-order report before asking for individual
    # executions: that second native reporter may expose/mutate shared caches.
    # Exact plain frames plus class-bound copying prevent instance-copy substitution.
    orders = final_reader()
    if type(orders) is not pd.DataFrame:
        raise TypeError("Nautilus v1 execution reports must be DataFrames")
    if (len(orders) > _MAX_ROWS or len(orders.columns) > 128
            or orders.size > 2_000_000):
        raise ValueError("native execution report exceeds reviewed bounds")
    orders = pd.DataFrame.copy(orders, deep=True)
    events = event_reader()
    if type(events) is not pd.DataFrame:
        raise TypeError("Nautilus v1 execution reports must be DataFrames")
    if (len(events) > _MAX_ROWS or len(events.columns) > 128
            or events.size > 2_000_000):
        raise ValueError("native execution report exceeds reviewed bounds")
    return orders, pd.DataFrame.copy(events, deep=True)


def audit_native_execution_eod_clocks(
    execution_events: pd.DataFrame,
    source_index: pd.DatetimeIndex,
    *,
    instrument_id: str,
) -> dict:
    """Check simulated events against exact observed EOD clocks, never UTC days.

    An unknown or intraday modeled event leaves EOD inventory/cash attribution
    INCONCLUSIVE; it is not mapped to the next, previous or same-day close.
    This checks local bar labels only. Bar first availability, independently
    witnessed market data, broker fills and settlement remain unverified.
    """
    # This function is also a directly callable audit boundary. Prevent
    # forged subclasses and later caller edits from altering its event count,
    # clock membership or reported status after this captured model snapshot.
    if type(execution_events) is not pd.DataFrame or type(source_index) is not pd.DatetimeIndex:
        raise TypeError('native EOD clock audit requires plain source inputs')
    if (len(source_index) > _MAX_ROWS or len(execution_events) > _MAX_ROWS
            or len(execution_events.columns) > 128
            or execution_events.size > 2_000_000):
        raise ValueError('native EOD clock audit source exceeds reviewed bounds')
    execution_events = pd.DataFrame.copy(execution_events, deep=True)
    source_index = pd.DatetimeIndex.copy(source_index, deep=True)
    if (type(instrument_id) is not str or not instrument_id.endswith('.SIM')
            or len(instrument_id) > 128):
        raise ValueError('unsupported native EOD instrument identity')
    if (not isinstance(source_index, pd.DatetimeIndex)
            or source_index.empty or source_index.tz is None
            or source_index.hasnans or not source_index.is_unique
            or not source_index.is_monotonic_increasing):
        raise ValueError('requires strictly ordered aware observed EOD bars')
    utc_index = source_index.tz_convert('UTC')
    if not utc_index.normalize().is_unique:
        raise ValueError('multiple source bars on one UTC EOD session')
    if (not isinstance(execution_events, pd.DataFrame)
            or len(execution_events) > _MAX_ROWS
            or not execution_events.columns.is_unique
            or not {'ts_event', 'ts_init', 'instrument_id', 'event_id'}.issubset(
                execution_events.columns)):
        raise ValueError('native execution event source clock report incomplete')
    available = {int(ts) for ts in utc_index.asi8}
    observed = 0
    missing = 0
    seen: set[str] = set()
    for event in execution_events.to_dict('records'):
        event_id = _id(event['event_id'], 'execution event')
        if event_id in seen:
            raise ValueError('duplicate native EOD execution identity')
        seen.add(event_id)
        if event['instrument_id'] != instrument_id:
            raise ValueError('native EOD execution instrument mismatch')
        event_ns = _clock(event['ts_event'], 'source execution')
        process_ns = _clock(event['ts_init'], 'source execution processing')
        if process_ns < event_ns:
            raise ValueError('native execution processing before event')
        if event_ns in available:
            observed += 1
        else:
            missing += 1
    return {
        'schema': 'rfa/native-eod-execution-clock-audit/1',
        'status': ('INCONCLUSIVE_UNMAPPED_EXECUTION_CLOCK' if missing
                   else 'MODEL_ONLY_SOURCE_CLOCK_MATCH'),
        'modeled_executions_checked': len(execution_events),
        'exact_local_eod_event_clocks': observed,
        'unmapped_or_intraday_clocks': missing,
        'event_level_cash_attribution_allowed': False,
        'first_available_bar_receipts_attested': False,
        'original_vendor_data_attested': False,
        'broker_execution_allowed': False,
    }


def audit_native_execution_panel_clocks(
    execution_events: pd.DataFrame,
    source_close: pd.DataFrame,
) -> dict[str, dict]:
    """Independently audit EOD clock alignment for *each* simulated asset.

    This shared pure boundary is used by the native adapter, not only tests;
    it rejects unknown symbols and leaves unmatched intraday events explicitly
    inconclusive without granting source authenticity or cash attribution.
    """
    # This direct public EOD audit is a separate native ingress boundary.
    # Capture bounded, plain Pandas inputs before parsing original quotes or
    # execution clocks. Copies are not atomic against writes DURING capture.
    if type(execution_events) is not pd.DataFrame or type(source_close) is not pd.DataFrame:
        raise TypeError('native panel audit requires plain DataFrame inputs')
    if any(len(frame) > _MAX_ROWS or len(frame.columns) > 128
           or frame.size > 2_000_000
           for frame in (execution_events, source_close)):
        raise ValueError('native panel audit source exceeds reviewed bounds')
    # A DatetimeIndex subclass can override tz_convert/normalize and make
    # two real source bars on one UTC day look like different sessions.
    # Reject it before taking a private copy or checking source clocks.
    if type(source_close.index) is not pd.DatetimeIndex:
        raise ValueError('native execution source panel invalid')
    execution_events = pd.DataFrame.copy(execution_events, deep=True)
    source_close = pd.DataFrame.copy(source_close, deep=True)
    if (not isinstance(source_close, pd.DataFrame) or source_close.empty
            or not source_close.columns.is_unique
            or not isinstance(source_close.index, pd.DatetimeIndex)):
        raise ValueError('native execution source panel invalid')
    # A matching timestamp is not an observed price when the corresponding
    # asset has NaN, zero, negative, boolean or string-backed closes. Do not
    # silently coerce untrusted source text into apparently valid prices.
    if any(getattr(dtype, 'kind', None) not in 'iuf'
           for dtype in source_close.dtypes):
        raise ValueError('native execution source prices must be numeric')
    # Every source mark subsequently participates in float64 modeled EOD
    # attribution. Never silently round an int64/uint64 price >2**53 or
    # extended-precision float into another seemingly observed quote.
    for symbol in source_close.columns:
        column = source_close[symbol]
        if column.dtype.kind in 'iu':
            for source_mark in column.array:
                try:
                    as_float = float(source_mark)
                    exact = (np.isfinite(as_float)
                             and int(as_float) == int(source_mark))
                except (ValueError, TypeError, OverflowError):
                    exact = False
                if not exact:
                    raise ValueError('native execution source prices require lossless float64')
        elif column.dtype.kind == 'f' and column.dtype.itemsize > 8:
            source_marks = column.to_numpy(copy=False)
            with np.errstate(over='ignore', invalid='ignore', under='ignore'):
                modeled = source_marks.astype(np.float64)
                restored = modeled.astype(source_marks.dtype)
            if (not np.isfinite(modeled).all()
                    or not np.array_equal(source_marks, restored)):
                raise ValueError('native execution source prices require lossless float64')
    try:
        price_values = source_close.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError('native execution source prices incomplete') from exc
    if (not np.isfinite(price_values).all()
            or (price_values <= 0).any()):
        raise ValueError('native execution source prices incomplete')
    # The clock audit is also the source-panel gate when there are ZERO
    # native fills. Do not permit unsorted, naive, NaT or two source marks
    # from the same UTC EOD session merely because no event was emitted.
    source_index = source_close.index
    if (source_index.tz is None or source_index.hasnans
            or not source_index.is_unique
            or not source_index.is_monotonic_increasing
            or not source_index.tz_convert('UTC').normalize().is_unique):
        raise ValueError('native execution source EOD requires ordered aware unique UTC sessions')
    if (not isinstance(execution_events, pd.DataFrame)
            or len(execution_events) > _MAX_ROWS):
        raise ValueError('native execution panel report invalid')
    # A nonzero number of rows is never a zero-fill report, even if a
    # columnless DataFrame misleadingly reports .empty == True.
    if len(execution_events) and 'instrument_id' not in execution_events.columns:
        raise ValueError('native execution instrument column missing')
    # Check the source asset universe even for genuine zero-row reports;
    # otherwise malformed asset identifiers can bypass this public audit.
    allowed = {}
    for symbol in source_close.columns:
        if type(symbol) is not str or not 0 < len(symbol) <= 100:
            raise ValueError('invalid native execution source symbol')
        allowed[f'{symbol}.SIM'] = symbol
    if len(execution_events) == 0:
        return {}
    values = execution_events['instrument_id']
    if (values.isna().any() or any(
            type(value) is not str or value not in allowed for value in values)):
        raise ValueError('Nautilus individual event references unknown source instrument')
    return {
        allowed[instrument]: audit_native_execution_eod_clocks(
            execution_events.loc[values.eq(instrument)],
            source_close.index,
            instrument_id=instrument,
        )
        for instrument in sorted(set(values))
    }


@_fixed_model_decimal_precision
def model_native_eod_cash_ledger(
    final_orders: pd.DataFrame,
    execution_events: pd.DataFrame,
    source_close: pd.DataFrame,
    *,
    starting_cash: float,
) -> dict:
    """Research-only self-financing EOD replay from individual modeled fills.

    No credit or shorting is assumed. A source-price match is not first-known
    executable data. Same-timestamp multi-order execution sequence is unknown
    from a reporter sorted by client ID, so attribution remains INCONCLUSIVE.
    No per-event fees are silently replaced by a final-order cost estimate.
    """
    cash = _decimal(starting_cash, 'starting cash')
    if cash > Decimal(1000000000000000):
        raise ValueError('unbounded modeled starting cash')
    # The reconciler, source-clock audit, and cash/NAV replay must read
    # exactly the same bounded modeled receipts and source-close panel.
    # Copies isolate edits made by a caller AFTER ingress; this is not an
    # atomic native-reporter or original market-data custody guarantee.
    if any(type(frame) is not pd.DataFrame
           for frame in (final_orders, execution_events, source_close)):
        raise TypeError('native EOD ledger requires plain DataFrame inputs')
    if any(len(frame) > _MAX_ROWS or len(frame.columns) > 128
           or frame.size > 2_000_000
           for frame in (final_orders, execution_events, source_close)):
        raise ValueError('native EOD ledger source exceeds reviewed bounds')
    # Direct ledger callers must also reject a forged session-index class;
    # otherwise an empty fill report can bypass the detailed EOD audit.
    if type(source_close.index) is not pd.DatetimeIndex:
        raise ValueError('model cash ledger requires ordered aware EOD source clock')
    # The cash ledger is callable without the reporter/reconciler entrypoints:
    # never copy or fund forged categorical/native client-order ID metadata.
    if ((len(final_orders) and type(final_orders.index) is not pd.Index)
            or (len(execution_events) and type(execution_events.index) is not pd.Index)):
        raise ValueError("native final/individual fill report incomplete")
    final_orders = pd.DataFrame.copy(final_orders, deep=True)
    execution_events = pd.DataFrame.copy(execution_events, deep=True)
    source_close = pd.DataFrame.copy(source_close, deep=True)
    if (not isinstance(source_close, pd.DataFrame)
            or not isinstance(source_close.index, pd.DatetimeIndex)
            or source_close.index.tz is None or source_close.index.hasnans
            or not source_close.index.is_unique
            or not source_close.index.is_monotonic_increasing):
        raise ValueError('model cash ledger requires ordered aware EOD source clock')
    reconciliation = reconcile_native_execution_events(final_orders, execution_events)
    audits = audit_native_execution_panel_clocks(execution_events, source_close)
    shared = {
        'schema': 'rfa/native-individual-eod-cash-ledger/1',
        'original_vendor_pit_attested': False,
        'broker_execution_allowed': False,
        'market_execution_prices_attested': False,
        'market_data_first_available_attested': False,
        'individual_report_fees_debited_in_research_ledger': True,
        'native_simulator_fee_ledger_reconciled': False,
        'execution_clock_audits': audits,
        'n_individual_executions': reconciliation['n_executions'],
    }

    def inconclusive(reason: str) -> dict:
        return {
            **shared, 'status': reason,
            'research_eod_nav': None,
            'research_eod_cash': None,
            'research_eod_holdings': None,
            'economic_performance_certified': False,
        }

    if any(report['status'] != 'MODEL_ONLY_SOURCE_CLOCK_MATCH'
           for report in audits.values()):
        return inconclusive('INCONCLUSIVE_UNMAPPED_EXECUTION_CLOCK')

    # Native reports are sorted by client ID, not execution sequence.
    # Group simultaneous EOD fills WITHOUT asserting an intrabar order.
    # A batch may be replayed only if its cash/long-only constraints hold
    # under *every* event permutation (all buys+fees can be pre-funded,
    # all sells can be covered by the PRE-batch holdings). Otherwise fail
    # closed rather than assuming that one profitable order happened first.
    grouped: dict[int, list] = {}
    for _, event in execution_events.iterrows():
        t_ns = _clock(event['ts_event'], 'modeled cash event')
        grouped.setdefault(t_ns, []).append(event)
    positions = {symbol: Decimal(0) for symbol in source_close.columns}
    nav_values: list[float] = []
    cash_values: list[float] = []
    holdings_rows: list[dict[str, float]] = []
    fees = Decimal(0)
    commutative_batches = 0
    for timestamp in source_close.index:
        t_ns = int(timestamp.tz_convert('UTC').value)
        events_at = grouped.get(t_ns, [])
        if events_at:
            delta: dict[str, Decimal] = {}
            total_buy_spend = Decimal(0)
            total_fees = Decimal(0)
            total_sell_qty: dict[str, Decimal] = {}
            cash_change = Decimal(0)
            for event in events_at:
                symbol = event['instrument_id'].removesuffix('.SIM')
                qty = _decimal(event['last_qty'], 'execution quantity')
                px = _decimal(event['last_px'], 'execution price')
                fee = _commission(event['commission'])
                sign = 1 if event['order_side'] == 'BUY' else -1
                delta[symbol] = delta.get(symbol, Decimal(0)) + sign * qty
                cash_change -= sign * qty * px + fee
                total_fees += fee
                if sign == 1:
                    total_buy_spend += qty * px
                else:
                    total_sell_qty[symbol] = (
                        total_sell_qty.get(symbol, Decimal(0)) + qty)
            if len(events_at) > 1:
                # Sufficient (deliberately conservative) proof that no
                # unknown execution permutation needs borrowing/shorting.
                if (cash < total_buy_spend + total_fees
                        or any(positions[symbol] < qty
                               for symbol, qty in total_sell_qty.items())):
                    return inconclusive('INCONCLUSIVE_SIMULTANEOUS_EXECUTION_ORDER')
                commutative_batches += 1
            next_cash = cash + cash_change
            if (next_cash < 0 or any(positions[symbol] + qty < 0
                                    for symbol, qty in delta.items())):
                return inconclusive('INCONCLUSIVE_LEVERAGE_OR_SHORT_POSITION')
            cash = next_cash
            for symbol, qty in delta.items():
                positions[symbol] += qty
            fees += total_fees
        holding_value = sum(
            (qty * Decimal(str(source_close.loc[timestamp, symbol]))
             for symbol, qty in positions.items()), Decimal(0),
        )
        nav = cash + holding_value
        if nav <= 0 or not nav.is_finite():
            return inconclusive('INCONCLUSIVE_NONPOSITIVE_MODELED_NAV')
        # Finite source prices can still produce a *nonrepresentable* float
        # NAV after summing multiple holdings. A result containing +/-inf
        # must never be labeled a successful self-financing model replay.
        nav_float = float(nav)
        if not np.isfinite(nav_float) or nav_float <= 0:
            return inconclusive('INCONCLUSIVE_NONREPRESENTABLE_MODELED_NAV')
        cash_values.append(float(cash))
        nav_values.append(nav_float)
        holdings_rows.append({symbol: float(qty)
                              for symbol, qty in positions.items()})
    return {
        **shared, 'status': 'MODEL_ONLY_EOD_CASH_LEDGER',
        'research_eod_nav': pd.Series(nav_values, index=source_close.index),
        'research_eod_cash': pd.Series(cash_values, index=source_close.index),
        'research_eod_holdings': pd.DataFrame(
            holdings_rows, index=source_close.index),
        'research_usd_commissions_debited': str(fees),
        'n_order_independent_simultaneous_eod_batches': commutative_batches,
        'simultaneous_eod_batch_execution_sequence_attested': False,
        'economic_performance_certified': False,
    }
