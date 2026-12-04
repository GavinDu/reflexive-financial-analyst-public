"""RFA VectorBT 1.2.1 research adapter: an independent next-close replay.

VectorBT never grants promotion or order authority. Its order model approximates
target-percent fills at the next observed close, with a separate cash pool and
commissions. It is explicitly NOT tick, queue, settlement or PIT-source evidence.

The canonical RFA backtester remains the numerical authority. Differences
between engines are returned as measurements, not arbitrarily waived.
"""
from __future__ import annotations

import math
from decimal import Decimal, localcontext
from importlib.metadata import PackageNotFoundError, version

from reflexive.research.vectorbt_order_records import validated_vectorbt_order_schedule

import numpy as np
import pandas as pd

from reflexive.research.backtest import backtest


def _exceeds_canonical_decimal_budget(values: np.ndarray) -> bool:
    """Exact budget of canonical decimal notations of validated f64 weights.

    str(float64) supplies the shortest round-trip decimal source notation.
    Use 400 digits to preserve the smallest 5e-324 positive observation when
    adding it to 1.0. This avoids rejecting ordinary 0.1/0.9 intended target
    shares due to binary representation while not hiding an added micro-order.
    It is NOT a typed fixed-point cash, tax or venue-lot funding approval.
    """
    with localcontext() as context:
        context.prec = 400
        one = Decimal(1)
        for row in values:
            funded = Decimal(0)
            for weight in row:
                if weight == 0:
                    continue
                funded += Decimal(repr(float(weight)))
                if funded > one:
                    return True
    return False


def _validate(close: pd.DataFrame, weights: pd.DataFrame,
              *, cost_bps: float, starting_cash: float) -> None:
    # Reject metadata-forging DatetimeIndex subclasses before requesting
    # potentially overridden uniqueness, alignment or timezone properties.
    if (type(close) is pd.DataFrame and type(weights) is pd.DataFrame
            and ((isinstance(close.index, pd.DatetimeIndex)
                  and type(close.index) is not pd.DatetimeIndex)
                 or (isinstance(weights.index, pd.DatetimeIndex)
                     and type(weights.index) is not pd.DatetimeIndex))):
        raise ValueError("vectorbt requires plain source and target DatetimeIndex")
    # An unzoned EOD label has no first-known absolute clock. Never assume
    # source or signal timestamps are UTC, New York, or exchange-local.
    if (isinstance(close, pd.DataFrame) and isinstance(weights, pd.DataFrame)
            and isinstance(close.index, pd.DatetimeIndex)
            and isinstance(weights.index, pd.DatetimeIndex)
            and (close.index.tz is None or weights.index.tz is None)):
        raise ValueError("vectorbt requires timezone-aware source and target clocks")
    if (not isinstance(close, pd.DataFrame)
            or not isinstance(weights, pd.DataFrame)
            or not isinstance(close.index, pd.DatetimeIndex)
            or not isinstance(weights.index, pd.DatetimeIndex)
            or len(close) < 3 or close.columns.empty or weights.empty
            or close.index.hasnans or weights.index.hasnans
            or not close.index.is_unique or not weights.index.is_unique
            or not close.index.is_monotonic_increasing
            or not weights.index.is_monotonic_increasing
            or not close.columns.is_unique or not weights.columns.is_unique
            or "CASH" in close.columns or "CASH" in weights.columns
            or (set(weights.columns) - set(close.columns))
            or not weights.index.isin(close.index).all()):
        raise ValueError("vectorbt requires sorted unique, aligned, risky-only price and EOD target frames")
    def session_days(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
        return index.tz_convert("UTC").normalize()

    # These are daily EOD snapshots, not free-form event bars. Distinct
    # intraday timestamps inside one UTC day cannot inflate the sample size.
    if (not session_days(close.index).is_unique
            or not session_days(weights.index).is_unique):
        raise ValueError("vectorbt EOD requires one observed bar per UTC session")
    # Reject out-of-policy Python integers before math.isfinite coerces a
    # huge int to float and raises an uncontrolled OverflowError.
    if type(cost_bps) is int and not 0 <= cost_bps <= 1000:
        raise ValueError("invalid vectorbt research cost or starting cash")
    if type(starting_cash) is int:
        # Native vectorbt stores initial cash in float64; prevent a different
        # modeled dollar balance from silently replacing the caller's input.
        try:
            modeled_cash = float(starting_cash)
            preserved = math.isfinite(modeled_cash) and int(modeled_cash) == starting_cash
        except OverflowError:
            preserved = False
        if not preserved:
            raise ValueError("vectorbt starting cash must be lossless in float64")
    if (type(cost_bps) not in (float, int)
            or not math.isfinite(cost_bps) or not 0 <= cost_bps <= 1000
            or type(starting_cash) not in (float, int)
            or not math.isfinite(starting_cash) or starting_cash <= 0):
        raise ValueError("invalid vectorbt research cost or starting cash")
    for frame, label in ((close, "prices"), (weights, "weights")):
        if any(getattr(t, "kind", "") not in "iuf" for t in frame.dtypes):
            raise ValueError(f"vectorbt {label} must be strictly typed numeric measurements")
        if label == "prices":
            # VectorBT native orders consume float64 closes. Reject integer
            # source observations whose original value changes on that cast.
            # Do not impose a US-equity cent tick on generic research assets.
            for name in frame.columns:
                column = frame[name]
                if column.dtype.kind in "iu":
                    for original in column.array:
                        try:
                            converted = float(original)
                            lossless = math.isfinite(converted) and int(converted) == int(original)
                        except (TypeError, ValueError, OverflowError):
                            lossless = False
                        if not lossless:
                            raise ValueError("vectorbt prices must be lossless in float64")
        # Native float64 can discard an original extended-precision source
        # close OR a nonzero target-percent instruction. Check both before
        # downstream float64 coercion and next-observed-close scheduling.
        for column in frame.columns:
            marks = frame[column]
            if marks.dtype.kind == "f" and marks.dtype.itemsize > 8:
                original = marks.to_numpy(copy=False)
                with np.errstate(over="ignore", invalid="ignore"):
                    modeled = original.astype(np.float64)
                    restored = modeled.astype(original.dtype)
                if (not np.isfinite(modeled).all()
                        or not np.array_equal(original, restored)):
                    raise ValueError(f"vectorbt {label} must be lossless in float64")
        values = frame.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"vectorbt {label} must be finite")
        if label == "prices" and (values <= 0).any():
            raise ValueError("vectorbt close prices must be positive")
        # A positive gross target budget cannot borrow even a machine-visible
        # fraction. At large starting cash a 1e-12 allowance is real dollars,
        # not an acceptable rounding subsidy for an unlevered model.
        if label == "weights" and ((values < 0).any()
                                   or (values > 1).any()
                                   or _exceeds_canonical_decimal_budget(values)):
            raise ValueError("vectorbt research targets must be unlevered long-only")


def _scheduled_orders(close: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    """Generate target-percent instructions exactly one bar after issuance."""
    aligned = weights.reindex(columns=close.columns, fill_value=0.0)
    scheduled = pd.DataFrame(np.nan, index=close.index,
                             columns=close.columns, dtype=float)
    for i in range(1, len(close)):
        previous_close = close.index[i - 1]
        if previous_close in aligned.index:
            scheduled.iloc[i] = aligned.loc[previous_close].to_numpy(dtype=float)
    return scheduled


def run_vectorbt_backtest(close: pd.DataFrame, weights: pd.DataFrame,
                          *, cost_bps: float = 5.0,
                          starting_cash: float = 1_000_000.0) -> dict:
    """Compare independent modeled order NAV against the canonical RFA NAV."""
    # A validated backtest must not reread caller-owned source or targets.
    # These bounded copies isolate edits AFTER ingress, not concurrent
    # mutation DURING the two source captures or first-known vendor receipts.
    if type(close) is not pd.DataFrame or type(weights) is not pd.DataFrame:
        raise TypeError("vectorbt run requires plain DataFrame inputs")
    if any(len(frame) > 20_000 or len(frame.columns) > 256
           or frame.size > 2_000_000 for frame in (close, weights)):
        raise ValueError("vectorbt run source exceeds reviewed bounds")
    close = pd.DataFrame.copy(close, deep=True)
    weights = pd.DataFrame.copy(weights, deep=True)
    _validate(close, weights, cost_bps=cost_bps, starting_cash=starting_cash)
    try:
        current = version("vectorbt")
    except PackageNotFoundError as exc:
        raise RuntimeError("install the pinned research extra: .[vectorbt]") from exc
    if current != "1.2.1":
        raise RuntimeError("only vectorbt==1.2.1 is validated for Python 3.13.5")
    import vectorbt as vbt
    from vectorbt.portfolio.enums import SizeType

    scheduled = _scheduled_orders(close, weights)
    portfolio = vbt.Portfolio.from_orders(
        close, size=scheduled, size_type=SizeType.TargetPercent,
        price=close, fees=cost_bps / 10_000.0,
        slippage=0.0, init_cash=starting_cash, cash_sharing=True,
        group_by=True, call_seq="auto", seed=0)
    value = portfolio.value()
    if isinstance(value, pd.DataFrame) and value.shape[1] == 1:
        value = value.iloc[:, 0]
    if not isinstance(value, pd.Series):
        raise TypeError("vectorbt returned an unsupported NAV shape")
    # Do not overwrite native labels with source dates before checking them:
    # an otherwise plausible same-length but shifted/permuted result would
    # falsely appear to be matched EOD evidence in the tri-engine audit.
    if type(value.index) is not pd.DatetimeIndex:
        raise ValueError("vectorbt native NAV requires plain DatetimeIndex")
    if not value.index.equals(close.index):
        raise ValueError("vectorbt native NAV session index differs from source")
    # Native v1.2.1 Portfolio NAV must be an actual float64 Series. Do not
    # reinterpret object strings, booleans, smaller dtypes or forged Series
    # subclasses as source evidence via astype(float).
    if type(value) is not pd.Series or value.dtype != np.dtype('float64'):
        raise ValueError("vectorbt native NAV must be plain float64")
    value = pd.Series.copy(value, deep=True)
    returns = portfolio.returns()
    if isinstance(returns, pd.DataFrame) and returns.shape[1] == 1:
        returns = returns.iloc[:, 0]
    if not isinstance(returns, pd.Series):
        raise TypeError("vectorbt returned an unsupported return shape")
    if type(returns.index) is not pd.DatetimeIndex:
        raise ValueError("vectorbt native returns require plain DatetimeIndex")
    if not returns.index.equals(close.index):
        raise ValueError("vectorbt native return session index differs from source")
    if type(returns) is not pd.Series or returns.dtype != np.dtype('float64'):
        raise ValueError("vectorbt native returns must be plain float64")
    returns = pd.Series.copy(returns, deep=True)
    if (not np.isfinite(value.to_numpy()).all()
            or not np.isfinite(returns.to_numpy()).all()
            or (value <= 0).any()
            or abs(float(value.iloc[0]) - starting_cash) > 1e-6):
        raise ValueError("vectorbt produced nonfinite or implausible NAV")
    # Portfolio's native returns and NAV must describe the SAME modeled cash
    # path; separately valid but contradictory curves cannot certify parity.
    nav_array = value.to_numpy(dtype=float)
    expected_returns = np.empty(len(nav_array), dtype=float)
    expected_returns[0] = nav_array[0] / float(starting_cash) - 1.0
    expected_returns[1:] = nav_array[1:] / nav_array[:-1] - 1.0
    if not np.allclose(returns.to_numpy(dtype=float), expected_returns,
                       rtol=1e-10, atol=1e-12):
        raise ValueError("vectorbt native returns do not reconcile to NAV")
    # Do not silently regard a different engine's fee/cash-sharing model
    # as semantically identical to the internal NAV-accounting model.
    canonical = backtest(close, weights, cost_bps=cost_bps)
    gap = (returns - canonical["returns"]).abs()
    comparison = {
        "reference_engine": "canonical_next_observed_close",
        "actual_engine": "vectorbt_1.2.1",
        "max_abs_daily_return_difference": float(gap.max()),
        "mean_abs_daily_return_difference": float(gap.mean()),
        "final_nav_difference_fraction": float(
            value.iloc[-1] / starting_cash - canonical["equity"].iloc[-1]),
        "n_compared_sessions": len(gap),
        "parity_certified": False,
        "reason": "different modeled cash, fee and order-fill semantics require external reconciliation",
    }
    # Native modeled positions and final-order fees/turnover are separate
    # auditable series. Do not infer them from the resulting NAV curve.
    assets = portfolio.assets()
    if isinstance(assets, pd.Series):
        assets = assets.to_frame()
    if isinstance(assets, pd.DataFrame) and type(assets.index) is not pd.DatetimeIndex:
        raise ValueError("vectorbt native assets require plain DatetimeIndex")
    if (not isinstance(assets, pd.DataFrame)
            or not assets.index.equals(close.index)
            or not assets.columns.equals(close.columns)):
        raise ValueError("vectorbt modeled position sessions/universe mismatch")
    # Every native position column is float64 in the pinned research model.
    # String/bool/object coercion or an overridden subclass .astype() must
    # not fabricate plausible holdings after the native report boundary.
    if (type(assets) is not pd.DataFrame
            or not (assets.dtypes == np.dtype('float64')).all()):
        raise ValueError("vectorbt native assets must be plain float64")
    positions = pd.DataFrame.copy(assets, deep=True)
    if (not np.isfinite(positions.to_numpy()).all()
            or (positions < -1e-10).any().any()):
        raise ValueError("vectorbt invalid modeled share holdings")
    held_weights = positions.mul(close).div(value, axis=0)
    orders = portfolio.orders.records
    # Pin the original simulator report once before the strict schema audit;
    # later share/cash reconstruction must use the SAME validated rows, not
    # reread an external producer after validation.
    if type(orders) is not pd.DataFrame or len(orders) > 1_000_000:
        raise ValueError('vectorbt native v1.2.1 order records schema invalid')
    orders = pd.DataFrame.copy(orders, deep=True)
    # Bind the already strict v1.2.1 order/fee/source-close receipt to the
    # ACTUAL next-observed-bar target mask. A native-shaped report with a
    # plausible price, cash, and NAV is not an issued RFA target order.
    # Preserve original model-only status and run this before fee attribution.
    idx, size, px, fee = validated_vectorbt_order_schedule(
        orders, scheduled, source_index=close.index,
        source_assets=close.columns, expected_cost_bps=cost_bps,
        observed_close_prices=close)
    n_orders = len(idx)
    fee_usd = np.zeros(len(close), dtype=float)
    notional_usd = np.zeros(len(close), dtype=float)
    if n_orders:
        fee_usd = np.bincount(idx, weights=fee, minlength=len(close))
        notional_usd = np.bincount(idx, weights=size * px,
                                  minlength=len(close))
    # A valid-looking typed order table alone is not evidence of funded
    # execution. Recover the actual EOD share path from BUY/SELL receipts.
    asset_deltas = np.zeros((len(close), len(close.columns)), dtype=float)
    cash_debits = np.zeros(len(close), dtype=float)
    if n_orders:
        cols = orders['col'].to_numpy(dtype=np.int64, copy=True)
        sides = orders['side'].to_numpy(dtype=np.int64, copy=True)
        signed_sizes = np.where(sides == 0, size, -size)
        np.add.at(asset_deltas, (idx, cols), signed_sizes)
        with np.errstate(over='ignore', invalid='ignore'):
            cash_debits = np.bincount(
                idx, weights=signed_sizes * px + fee, minlength=len(close))
    with np.errstate(over='ignore', invalid='ignore'):
        source_shares = np.cumsum(asset_deltas, axis=0)
        cash_balance = starting_cash - np.cumsum(cash_debits)
        native_assets = positions.to_numpy(dtype=float, copy=True)
        marked_assets = np.sum(native_assets * close.to_numpy(dtype=float), axis=1)
        implied_nav = cash_balance + marked_assets
    # A relative 1e-10 tolerance permits *whole unowned shares* when the
    # source position is large. Bound only float64 summation roundoff in ULPs,
    # never scale the economic error budget linearly with portfolio size.
    share_scale = np.maximum(np.abs(native_assets), np.abs(source_shares))
    share_roundoff = np.maximum(1e-12, 8 * np.spacing(share_scale))
    if (not np.isfinite(source_shares).all()
            or (np.abs(native_assets - source_shares) > share_roundoff).any()):
        raise ValueError('vectorbt modeled share holdings do not reconcile to native orders')
    # A long-only, unlevered, shared-cash target replay may not fabricate
    # negative end-of-session cash merely because its NAV identity balances.
    if not np.isfinite(cash_balance).all() or (cash_balance < -1e-8).any():
        raise ValueError('vectorbt modeled unfunded cash violates long-only budget')
    # A 1e-10 NAV-relative tolerance can hide unexplained dollars at scale.
    # Permit only a small absolute floor and bounded float64 ULP arithmetic
    # noise in the observed/reconstructed native NAV pair.
    native_nav = value.to_numpy(dtype=float)
    nav_scale = np.maximum(np.abs(native_nav), np.abs(implied_nav))
    nav_roundoff = np.maximum(1e-8, 8 * np.spacing(nav_scale))
    if (not np.isfinite(implied_nav).all()
            or (np.abs(native_nav - implied_nav) > nav_roundoff).any()):
        raise ValueError('vectorbt modeled cash and NAV do not reconcile to native orders')
    # End-of-session solvency can hide a BUY financed by a later SELL or a
    # temporary short. Native order IDs determine modeled fill sequence,
    # independent of incidental DataFrame row order.
    if n_orders:
        sequence = np.argsort(orders['id'].to_numpy(dtype=np.int64), kind='stable')
        available_cash = float(starting_cash)
        available_shares = np.zeros(len(close.columns), dtype=float)
        previous_session = -1
        for k in sequence:
            session = int(idx[k])
            if session < previous_session:
                raise ValueError('vectorbt native chronological source session regressed')
            previous_session = session
            col = int(cols[k])
            trade_notional = float(size[k] * px[k])
            trade_fee = float(fee[k])
            if sides[k] == 0:
                if trade_notional + trade_fee > available_cash + 1e-8:
                    raise ValueError('vectorbt native chronological unfunded order cash')
                available_cash -= trade_notional + trade_fee
                available_shares[col] += size[k]
            else:
                if size[k] > available_shares[col] + 1e-10:
                    raise ValueError('vectorbt native chronological short order inventory')
                available_shares[col] -= size[k]
                available_cash += trade_notional - trade_fee
            if not np.isfinite(available_cash) or not np.isfinite(available_shares).all():
                raise ValueError('vectorbt native chronological order cash or inventory invalid')
    prior_nav = np.r_[starting_cash, value.iloc[:-1].to_numpy(dtype=float)]
    modeled_fee_fraction = pd.Series(
        fee_usd / prior_nav, index=close.index)
    modeled_turnover = pd.Series(
        notional_usd / prior_nav, index=close.index)
    if (not np.isfinite(held_weights.to_numpy(dtype=float)).all()
            or (held_weights < -1e-10).any().any()
            or not np.isfinite(modeled_fee_fraction).all()
            or not np.isfinite(modeled_turnover).all()):
        raise ValueError("vectorbt modeled position/turnover reconciliation failed")
    net_return = returns
    gross_nav = value / starting_cash
    vol = float(net_return.std(ddof=1) * np.sqrt(252))
    return {
        "engine": "vectorbt_1.2.1_offline",
        "equity": gross_nav,
        "returns": net_return,
        "stats": {
            "total_return": float(gross_nav.iloc[-1] - 1),
            "annualized": float(net_return.mean() * 252),
            "volatility": vol,
            "sharpe": (float(net_return.mean() * 252 / vol) if vol > 0 else None),
            "n_days": len(net_return),
            "n_orders": n_orders,
        },
        "vectorbt_comparison": comparison,
        "modeled_held_weights": held_weights,
        "modeled_fee_fraction": modeled_fee_fraction,
        "modeled_turnover_fraction": modeled_turnover,
        "modeled_session_ledger_attested": False,
        "fill_clock": "EOD signal t -> modeled next observed close t+1",
        "model_only": True,
        "economic_edge_proven": False,
        "source_truth_attested": False,
        "broker_execution_allowed": False,
        "promotion_authorized": False,
    }
