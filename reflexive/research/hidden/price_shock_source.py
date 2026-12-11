"""Fail-closed source observations for retrospective price-shock detection.

This is a local numerical/data-shape check, NOT original vendor first-known
attestation, venue-calendar validation, a forecast, or a trading signal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def validated_price_shock_returns(
    close: pd.DataFrame, *, z_thresh: float, min_assets: int, merge_days: int
) -> pd.DataFrame:
    """Return unfilled returns only for complete, source-dated positive marks.

    At most one mark per supplied UTC day; naive timestamps are nominal
    research-only labels, NOT proof of original as-of availability.
    """
    if (not isinstance(close, pd.DataFrame)
            or not 2 <= len(close) <= 100_000
            or not 1 <= len(close.columns) <= 256
            or len(close) * len(close.columns) > 1_000_000
            or not isinstance(close.index, pd.DatetimeIndex)
            or close.index.hasnans or not close.index.is_unique
            or not close.index.is_monotonic_increasing
            or not close.columns.is_unique
            or any(type(asset) is not str or not asset.strip()
                   for asset in close.columns)
            or any(getattr(dtype, "kind", "") not in "iuf"
                   for dtype in close.dtypes)):
        raise ValueError("price-shock detector requires bounded ordered numeric source marks")
    days = (close.index.tz_convert("UTC").normalize()
            if close.index.tz is not None else close.index.normalize())
    if not days.is_unique:
        raise ValueError("price-shock detector requires one observed source bar per UTC day")
    if (type(min_assets) is not int or not 1 <= min_assets <= len(close.columns)
            or type(merge_days) is not int or not 0 <= merge_days <= 30
            or type(z_thresh) not in (int, float)
            or not np.isfinite(z_thresh) or z_thresh <= 0):
        raise ValueError("invalid price-shock detector threshold or grouping policy")
    try:
        values = close.to_numpy(dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("price-shock source values are not finite positive marks") from exc
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("price-shock source values are not finite positive marks")
    # Direct detector callers may bypass MVP preflight. Distinct int64/uint64
    # source prices can collapse into the same binary64 mark and fabricate a
    # zero one-step return, so require exact selected integer conversion.
    for column_pos, dtype in enumerate(close.dtypes):
        if getattr(dtype, "kind", "") in "iu":
            originals = close.iloc[:, column_pos].to_numpy()
            if any(int(converted) != int(original)
                   for original, converted in zip(
                       originals, values[:, column_pos], strict=True)):
                raise ValueError("price-shock source integer price loses precision as float")
    # Never let pandas' historical pct_change default forward-fill an absent
    # price, manufacturing a zero return which then pollutes the z-score.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        returns = close.pct_change(fill_method=None)
    try:
        changes = returns.iloc[1:].to_numpy(dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("price-shock derived returns are not finite") from exc
    if not np.isfinite(changes).all():
        raise ValueError("price-shock derived returns are not finite")
    return returns
