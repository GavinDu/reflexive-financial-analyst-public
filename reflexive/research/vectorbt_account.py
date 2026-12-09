"""Reconcile modeled VectorBT EOD account snapshots against actual order rows.

This is session-level arithmetic, not an attestation of intrabar order
sequence, source truth, settlement, or external broker execution.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .vectorbt_order_records import validated_vectorbt_order_records


def reconcile_vectorbt_account(
    close: pd.DataFrame,
    orders: pd.DataFrame,
    positions: pd.DataFrame,
    cash: pd.Series,
    nav: pd.Series,
    *,
    starting_cash: float,
    cost_bps: float | None = None,
) -> dict:
    """Check every observed session's cash, shares and marked account value."""
    if (type(starting_cash) not in (int, float)
            or not math.isfinite(starting_cash) or starting_cash <= 0):
        raise ValueError("vectorbt invalid account starting cash")
    if (not isinstance(close, pd.DataFrame) or close.empty
            or not isinstance(close.index, pd.DatetimeIndex)
            or close.index.hasnans or not close.index.is_unique
            or not close.index.is_monotonic_increasing
            or not close.columns.is_unique
            or not isinstance(positions, pd.DataFrame)
            or not positions.index.equals(close.index)
            or not positions.columns.equals(close.columns)
            or not isinstance(cash, pd.Series) or not cash.index.equals(close.index)
            or not isinstance(nav, pd.Series) or not nav.index.equals(close.index)):
        raise ValueError("vectorbt account session or universe mismatch")
    for frame in (close, positions, cash.to_frame(), nav.to_frame()):
        if any(getattr(dtype, "kind", "") not in "iuf" for dtype in frame.dtypes):
            raise ValueError("vectorbt account requires typed numeric evidence")
    prices, held = close.to_numpy(dtype=float), positions.to_numpy(dtype=float)
    reported_cash, reported_nav = cash.to_numpy(dtype=float), nav.to_numpy(dtype=float)
    if (not all(np.isfinite(a).all() for a in (prices, held, reported_cash, reported_nav))
            or (prices <= 0).any() or (held < -1e-8).any()
            or (reported_cash < -1e-6).any() or (reported_nav <= 0).any()):
        raise ValueError("vectorbt invalid account measurements")
    idx, qty, px, fee = validated_vectorbt_order_records(
        orders, n_sessions=len(close), n_assets=len(close.columns),
    )
    cols = orders["col"].to_numpy(copy=True)
    side = orders["side"].to_numpy(copy=True)
    if (idx == 0).any():
        raise ValueError("vectorbt account has orders before first executable session")
    # The adapter declares next-observed-close fills, zero slippage and
    # proportional fees. Balance-sheet arithmetic alone cannot prove these
    # terms: a coordinated change to price/fee and cash would still balance.
    if cost_bps is not None:
        if (type(cost_bps) not in (int, float)
                or not math.isfinite(cost_bps) or not 0 <= cost_bps <= 1000):
            raise ValueError("vectorbt invalid execution terms cost")
        if not np.array_equal(px, prices[idx, cols]):
            raise ValueError("vectorbt execution terms require observed close price")
        expected_fee = qty * px * (cost_bps / 10_000.0)
        if not np.allclose(fee, expected_fee, rtol=1e-12, atol=1e-10):
            raise ValueError("vectorbt execution terms require configured proportional fee")
    signed_qty = np.where(side == 0, qty, -qty)
    share_delta = np.zeros_like(prices)
    with np.errstate(over="ignore", invalid="ignore"):
        np.add.at(share_delta, (idx, cols), signed_qty)
        reconstructed_shares = np.cumsum(share_delta, axis=0)
        cash_delta = np.bincount(idx, weights=-signed_qty * px - fee, minlength=len(close))
        reconstructed_cash = starting_cash + np.cumsum(cash_delta)
        reconstructed_nav = reconstructed_cash + (reconstructed_shares * prices).sum(axis=1)
    if (not all(np.isfinite(a).all() for a in (reconstructed_shares, reconstructed_cash, reconstructed_nav))
            or (reconstructed_shares < -1e-8).any()
            or (reconstructed_cash < -1e-6).any() or (reconstructed_nav <= 0).any()):
        raise ValueError("vectorbt reconstructed account is nonfinite or unfunded")
    # Fixed absolute floors for floating arithmetic, plus a small relative
    # error allowance. These are arithmetic tolerances, not parity bands.
    for label, actual, rebuilt, atol in (
        ("positions", held, reconstructed_shares, 1e-8),
        ("cash", reported_cash, reconstructed_cash, 1e-6),
        ("NAV", reported_nav, reconstructed_nav, 1e-6),
    ):
        if not np.allclose(actual, rebuilt, rtol=1e-12, atol=atol):
            raise ValueError(f"vectorbt native {label} does not reconcile to order records")
    return {
        "modeled_native_account_reconciled": True,
        "modeled_execution_terms_reconciled": cost_bps is not None,
        "configured_cost_bps": cost_bps,
        "n_reconciled_sessions": len(close),
        "n_reconciled_order_records": len(orders),
        "final_cash_usd": float(reconstructed_cash[-1]),
        "final_position_quantities": dict(zip(close.columns, map(float, reconstructed_shares[-1]), strict=True)),
        "final_nav_usd": float(reconstructed_nav[-1]),
        "intrabar_order_sequence_attested": False,
        "security_settlement_attested": False,
        "broker_execution_allowed": False,
        "parity_certified": False,
    }
