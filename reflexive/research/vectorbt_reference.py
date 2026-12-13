"""Opt-in native replay of the whole-share research reference, not default sizing."""
from __future__ import annotations

from datetime import datetime
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import pandas as pd

from .execution_schedule import CloseMark, build_reference_schedule
from .vectorbt_order_records import validated_vectorbt_order_records

_MAX_CELLS = 1_000_000
# Limit the float bridge to amounts with ample sub-cent precision. Never
# round a native receipt to cents to conceal a difference.
_MAX_CENTS = 10**12
_ACCOUNT_ATOL_USD = 1e-5


def _cash_or_nav(value, index: pd.DatetimeIndex, name: str) -> pd.Series:
    if isinstance(value, pd.DataFrame) and value.shape[1] == 1:
        value = value.iloc[:, 0]
    if (not isinstance(value, pd.Series) or not value.index.equals(index)
            or getattr(value.dtype, "kind", "") not in "iuf"
            or not np.isfinite(value.to_numpy(dtype=float)).all()):
        raise ValueError(f"reference replay invalid native {name}")
    return value


def run_vectorbt_reference(
    *, sessions: tuple[datetime, ...], symbols: tuple[str, ...],
    marks: tuple[CloseMark, ...], targets_ppm: dict[datetime, dict[str, int]],
    starting_cash_cents: int, cost_bps: int, reserved_cash_cents: int = 0,
) -> dict:
    """Execute exact modeled quantities and reconcile independent native output.

    Opt-in, offline only. The reference assumes complete EOD marks, immediate
    modeled reuse of sales, and upward-cent fee rounding. This is not a claim
    that the original target-percent adapter or Nautilus shares those terms.
    """
    if (type(sessions) is not tuple or type(symbols) is not tuple
            or len(sessions) * len(symbols) > _MAX_CELLS):
        raise ValueError("reference replay input exceeds bounded panel")
    reference = build_reference_schedule(
        sessions=sessions, symbols=symbols, marks=marks, targets_ppm=targets_ppm,
        starting_cash_cents=starting_cash_cents, cost_bps=cost_bps,
        reserved_cash_cents=reserved_cash_cents,
    )
    if any(max(row.nav_cents, row.cash_cents, *(p for _, p in row.marks_cents)) > _MAX_CENTS
           or (row.plan is not None and row.plan.opening_nav_cents > _MAX_CENTS)
           for row in reference.sessions):
        raise ValueError("reference replay exceeds safe native monetary precision")
    columns = pd.Index(sorted(symbols))
    index = pd.DatetimeIndex(sessions)
    close = pd.DataFrame([[p / 100 for _, p in row.marks_cents] for row in reference.sessions],
                         index=index, columns=columns, dtype=float)
    size = pd.DataFrame(np.nan, index=index, columns=columns, dtype=float)
    fees = pd.DataFrame(0., index=index, columns=columns, dtype=float)
    call_seq = np.empty(close.shape, dtype=np.int64)
    expected = {}
    for i, row in enumerate(reference.sessions):
        traded = []
        for order in row.plan.orders if row.plan else ():
            j = int(columns.get_loc(order.symbol))
            size.iat[i, j] = order.signed_quantity
            fees.iat[i, j] = order.fee_cents / 100
            expected[i, j] = (order.signed_quantity, order.price_cents / 100, order.fee_cents / 100)
            traded.append(j)
        call_seq[i] = traded + [j for j in range(len(columns)) if j not in traded]
    try:
        installed = version("vectorbt")
    except PackageNotFoundError as exc:
        raise RuntimeError("install the pinned vectorbt research extra") from exc
    if installed != "1.2.1":
        raise RuntimeError("reference replay requires vectorbt==1.2.1")
    import vectorbt as vbt
    from vectorbt.portfolio.enums import Direction, SizeType

    portfolio = vbt.Portfolio.from_orders(
        close.copy(deep=True), size=size, size_type=SizeType.Amount,
        direction=Direction.LongOnly, price=close.copy(deep=True), fees=0.,
        fixed_fees=fees, slippage=0., init_cash=starting_cash_cents / 100,
        cash_sharing=True, group_by=True, call_seq=call_seq, size_granularity=1.,
        allow_partial=False, raise_reject=True, reject_prob=0., seed=0,
    )
    records = portfolio.orders.records
    idx, qty, px, fee = validated_vectorbt_order_records(
        records, n_sessions=len(index), n_assets=len(columns),
    )
    actual = {}
    for i, j, q, p, f, side in zip(idx, records["col"], qty, px, fee, records["side"], strict=True):
        key = (int(i), int(j))
        if key in actual:
            raise ValueError("reference replay duplicate native order for session/symbol")
        actual[key] = (float(q) if side == 0 else -float(q), float(p), float(f))
    if actual != expected:
        raise ValueError("reference replay native order quantity, price, fee or session mismatch")
    positions = portfolio.assets()
    if isinstance(positions, pd.Series):
        positions = positions.to_frame()
    if (not isinstance(positions, pd.DataFrame) or not positions.index.equals(index)
            or not positions.columns.equals(columns)
            or any(getattr(d, "kind", "") not in "iuf" for d in positions.dtypes)):
        raise ValueError("reference replay invalid native positions")
    shares = np.array([[q for _, q in row.shares] for row in reference.sessions], dtype=float)
    if not np.array_equal(positions.to_numpy(dtype=float), shares):
        raise ValueError("reference replay native positions mismatch")
    cash = _cash_or_nav(portfolio.cash(), index, "cash")
    nav = _cash_or_nav(portfolio.value(), index, "NAV")
    for name, actual_values, cents in (
        ("cash", cash, [row.cash_cents for row in reference.sessions]),
        ("NAV", nav, [row.nav_cents for row in reference.sessions]),
    ):
        if not np.allclose(actual_values.to_numpy(dtype=float), np.asarray(cents) / 100,
                           rtol=0., atol=_ACCOUNT_ATOL_USD):
            raise ValueError(f"reference replay native {name} mismatch")
    return {
        "engine": "vectorbt_1.2.1_whole_share_reference_replay",
        "reference": reference, "native_orders": records.copy(deep=True),
        "native_positions": positions.copy(deep=True), "native_cash_usd": cash.copy(deep=True),
        "native_nav_usd": nav.copy(deep=True), "modeled_reference_reconciled": True,
        "n_reconciled_sessions": len(index), "n_reconciled_orders": len(records),
        "intrabar_order_sequence_attested": False, "settlement_attested": False,
        "source_truth_attested": False, "parity_certified": False,
        "broker_execution_allowed": False, "promotion_authorized": False,
    }
