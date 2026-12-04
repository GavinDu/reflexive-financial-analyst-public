"""Fail-closed *provided* close-price panel preflight for hidden-factor MVP.

Reject missing raw prices before any PCA/OLS uses filled returns. A complete
local panel does not establish original provider first-known availability,
corporate-action adjustment, real exchange calendar or economic alpha.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def validate_mvp_source(
    close: object, *, assets: list[str] | None,
    focus: tuple[str, ...], n_factors: int,
) -> list[str]:
    """Return complete selected symbols, never silently drop requests.

    Naive research dates are permitted for existing synthetic price-only
    studies but are NOT independently witnessed as source-publication times.
    """
    if (not isinstance(close, pd.DataFrame) or close.empty
            or not isinstance(close.index, pd.DatetimeIndex)
            or close.index.hasnans or not close.index.is_unique
            or not close.index.is_monotonic_increasing
            or not close.columns.is_unique):
        raise ValueError("hidden MVP requires sorted unique dated price panel")
    # pct_change() has one structural undefined first row. Even if the
    # research MVP later models that row as zero, it is NOT an observed
    # daily return and may not satisfy PCA's >=3-observation entry gate.
    if len(close.index) < 4:
        raise ValueError("hidden MVP requires three observed one-session returns")
    # The downstream historical price-shock detector cannot process more
    # than 100k source days. Reject here, before PCA does expensive work.
    if len(close.index) > 100_000:
        raise ValueError("hidden MVP selected source exceeds detector source budget")
    if (any(type(symbol) is not str or not symbol.strip()
            for symbol in close.columns)):
        raise ValueError("hidden MVP requires uniquely named asset symbols")
    index = close.index
    utc_days = (index.tz_convert("UTC").normalize()
                if index.tz is not None else index.normalize())
    if not utc_days.is_unique:
        raise ValueError("hidden MVP requires one observed mark per source date")
    if assets is None:
        selected = list(close.columns)
    elif isinstance(assets, list):
        selected = list(assets)
    else:
        raise ValueError("hidden MVP requires typed selected asset list")
    if (len(selected) < 2 or len(selected) > 1000
            or any(type(a) is not str or not a.strip() for a in selected)
            or len(set(selected)) != len(selected)
            or set(selected) - set(close.columns)):
        raise ValueError("hidden MVP requested unknown or duplicated asset")
    # Match detector input capacity for the actual selected universe. Ignore
    # unselected columns: run_mvp passes close[assets], not the entire panel.
    if len(selected) > 256 or len(close.index) * len(selected) > 1_000_000:
        raise ValueError("hidden MVP selected source exceeds detector source budget")
    if (not isinstance(focus, tuple) or not focus
            or any(type(a) is not str or not a.strip() for a in focus)
            or len(set(focus)) != len(focus)
            or set(focus) - set(selected)):
        raise ValueError("hidden MVP focus assets not present in selected panel")
    if type(n_factors) is not int or not 1 <= n_factors <= len(selected):
        raise ValueError("hidden MVP invalid latent factor count")
    subset = close.loc[:, selected]
    if any(getattr(dtype, "kind", "") not in "iuf"
           for dtype in subset.dtypes):
        raise ValueError("hidden MVP raw prices must be typed numeric")
    try:
        raw = subset.to_numpy(dtype=float)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("hidden MVP raw prices cannot be converted safely") from exc
    if not np.isfinite(raw).all() or (raw <= 0).any():
        raise ValueError("hidden MVP raw prices must be finite positive and complete")
    # PCA consumes binary64 values. Very large integer observations can
    # silently round (e.g. 2**53 + 1 becomes 2**53), fabricating flat
    # returns or concealing a price change. Compare every selected integer
    # value to its actual converted float, rather than imposing a blanket
    # 2**53 limit that would reject exactly representable even integers.
    for column_pos, dtype in enumerate(subset.dtypes):
        if getattr(dtype, "kind", "") in "iu":
            original = subset.iloc[:, column_pos].to_numpy()
            if any(int(converted) != int(value)
                   for value, converted in zip(
                       original, raw[:, column_pos], strict=True)):
                raise ValueError("hidden MVP integer price loses precision as float")
    return selected
