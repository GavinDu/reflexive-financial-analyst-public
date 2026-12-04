"""Pinned vectorbt 1.2.1 native-order receipt validation, independently testable."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd

_MAX_VECTORBT_ORDER_ROWS = 1_000_000
_MAX_SOURCE_CLOSE_CELLS = 10_000_000  # bound private numeric price snapshot
_VECTORBT_ORDER_COLUMNS = ('id', 'col', 'idx', 'size', 'price', 'fees', 'side')
_UNBOUND_FEE_BPS = object()  # Existing direct pure-schema callers have no rate.


def validated_vectorbt_order_records(
    records: pd.DataFrame, *, n_sessions: int, n_assets: int,
    expected_cost_bps: float | int | object = _UNBOUND_FEE_BPS,
    observed_close_prices: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reject forged native record schemas before EOD cost attribution.

    vectorbt v1.2.1 order_dt has int64 id/col/idx/side and float64
    size/price/fees. Never reinterpret an object, float index or boolean
    as a native execution record. This remains modeled research evidence.
    """
    # The RFA vectorbt adapter selects a single proportional fee rate with
    # fixed_fees=0. Match EVERY native reported commission to that contract
    # when the adapter binds this value. An omitted rate preserves the
    # standalone pinned native shape validator for legacy pure callers.
    if expected_cost_bps is not _UNBOUND_FEE_BPS and (
            type(expected_cost_bps) not in (int, float)
            or not 0 <= expected_cost_bps <= 1000
            or not math.isfinite(expected_cost_bps)):
        raise ValueError('invalid native vectorbt cost bps policy')
    if (type(n_sessions) is not int or type(n_assets) is not int
            or not 0 < n_sessions <= 10_000_000
            or not 0 < n_assets <= 10_000):
        raise ValueError('invalid vectorbt modeled session/asset dimensions')
    if (type(records) is not pd.DataFrame
            or len(records) > _MAX_VECTORBT_ORDER_ROWS):
        raise ValueError('vectorbt native v1.2.1 order records schema invalid')
    # Pin a bounded private modeled receipt before validating any native
    # economic fields. Caller edits during separate dtype/column reads may
    # otherwise retroactively repair bad source costs, IDs or session clocks.
    # This is not an atomic snapshot against a hostile writer *during* copy.
    records = records.copy(deep=True)
    # In this RFA adapter, native v1.2.1 from_orders has price=close and
    # slippage=0. A receipt is not source-observed next-close evidence if
    # its filled price is unrelated to that exact source session/asset mark.
    # Preserve standalone native schema-only callers that have no source.
    source_values = None
    if observed_close_prices is not None:
        if (type(observed_close_prices) is not pd.DataFrame
                or n_sessions * n_assets > _MAX_SOURCE_CLOSE_CELLS
                or observed_close_prices.shape != (n_sessions, n_assets)):
            raise ValueError('vectorbt observed source close panel invalid')
        source = observed_close_prices.copy(deep=True)
        # A forged index may override uniqueness/order properties; inspect
        # only an exact ordinary clock before accessing source metadata.
        if type(source.index) is not pd.DatetimeIndex:
            raise ValueError('vectorbt observed source close panel requires plain DatetimeIndex')
        if (source.index.tz is None
                or source.index.hasnans or not source.index.is_unique
                or not source.index.is_monotonic_increasing
                or not source.columns.is_unique
                or any(getattr(t, 'kind', '') not in 'iuf' for t in source.dtypes)):
            raise ValueError('vectorbt observed source close panel invalid')
        # Two observed timestamps in the same UTC calendar session cannot
        # independently represent distinct EOD bars. Retain generic seven-
        # day research assets; venue-open days require a typed calendar.
        utc_sessions = source.index.tz_convert('UTC').normalize()
        if not utc_sessions.is_unique:
            raise ValueError('vectorbt observed close requires one EOD bar per UTC session')
        # NumPy's float64 coercion can silently misstate an integer close.
        # Verify exact original integer identity before the source/receipt
        # equality comparison, including uint64 observations above 2**53.
        for column in source.columns:
            marks = source[column]
            if marks.dtype.kind in "iu":
                for original in marks.array:
                    try:
                        modeled = float(original)
                        lossless = (math.isfinite(modeled)
                                    and int(modeled) == int(original))
                    except (TypeError, ValueError, OverflowError):
                        lossless = False
                    if not lossless:
                        raise ValueError('vectorbt observed source close panel invalid: lossless float64 required')
        # Extended-precision floats also lose source identity on float64
        # coercion, even if native price equals the rounded source number.
        for column in source.columns:
            marks = source[column]
            if marks.dtype.kind == "f" and marks.dtype.itemsize > 8:
                original = marks.to_numpy(copy=False)
                with np.errstate(over="ignore", invalid="ignore"):
                    modeled = original.astype(np.float64)
                    restored = modeled.astype(original.dtype)
                if (not np.isfinite(modeled).all()
                        or not np.array_equal(original, restored)):
                    raise ValueError('vectorbt observed source close panel invalid: lossless float64 required')
        source_values = source.to_numpy(dtype=float, copy=True)
        if (not np.isfinite(source_values).all()
                or (source_values <= 0).any()):
            raise ValueError('vectorbt observed source close panel invalid')
    if (not records.columns.is_unique
            or tuple(records.columns) != _VECTORBT_ORDER_COLUMNS):
        raise ValueError('vectorbt native v1.2.1 order records schema invalid')
    for field in ('id', 'col', 'idx', 'side'):
        if records[field].dtype != np.dtype('int64'):
            raise ValueError(f'vectorbt native order {field} must be int64')
    for field in ('size', 'price', 'fees'):
        if records[field].dtype != np.dtype('float64'):
            raise ValueError(f'vectorbt native order {field} must be float64')
    ids = records['id'].to_numpy(copy=True)
    cols = records['col'].to_numpy(copy=True)
    idx = records['idx'].to_numpy(copy=True)
    side = records['side'].to_numpy(copy=True)
    size = records['size'].to_numpy(copy=True)
    price = records['price'].to_numpy(copy=True)
    fee = records['fees'].to_numpy(copy=True)
    # Pinned vectorbt 1.2.1 stores successful from_orders fills with
    # record id == zero-based order-record index (no gaps). Distinct but
    # shifted or gapped IDs can disguise a missing native fill/commission.
    # Preserve arbitrary DataFrame row order: the adapter replays by ID.
    if (np.any(ids < 0) or len(np.unique(ids)) != len(ids)
            or (len(ids) > 0 and (ids.min() != 0 or ids.max() != len(ids) - 1))
            or np.any(cols < 0) or np.any(cols >= n_assets)
            or np.any(idx < 0) or np.any(idx >= n_sessions)
            or not np.isin(side, (0, 1)).all()):
        raise ValueError('vectorbt native order identity, asset, session or side invalid')
    with np.errstate(over='ignore', invalid='ignore'):
        notional = size * price
    if (not np.isfinite(size).all() or not np.isfinite(price).all()
            or not np.isfinite(fee).all() or not np.isfinite(notional).all()
            or (notional <= 0).any()
            or (size <= 0).any() or (price <= 0).any() or (fee < 0).any()):
        raise ValueError('vectorbt native order economic receipt invalid')
    if expected_cost_bps is not _UNBOUND_FEE_BPS:
        # vectorbt 1.2.1 from_orders: percentage fees apply to the filled
        # order notional. No fixed commission is configured in RFA's adapter.
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            expected_fee = notional * (expected_cost_bps / 10_000.0)
        # A solely relative tolerance can conceal economically meaningful
        # fee discrepancies at large notional (e.g. several whole dollars).
        # Bound modeled rounding to eight float64 ULPs while retaining the
        # existing 2e-12 relative ceiling for small/subnormal amounts.
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            fee_difference = np.abs(fee - expected_fee)
            fee_scale = np.maximum(np.abs(fee), np.abs(expected_fee))
            fee_roundoff = np.minimum(
                2e-12 * np.abs(expected_fee), 8 * np.spacing(fee_scale))
        if (not np.isfinite(expected_fee).all()
                or (expected_cost_bps > 0 and (expected_fee <= 0).any())
                or not (fee_difference <= fee_roundoff).all()):
            raise ValueError('vectorbt native commission fee rate mismatch')
    if source_values is not None and not np.array_equal(
            price, source_values[idx, cols]):
        raise ValueError('vectorbt native order price differs from observed source close')
    # RFA uses v1.2.1 Portfolio.from_orders: at most ONE filled order can
    # originate from each (EOD source session, asset) instruction cell.
    # Distinct valid record IDs do not authorize duplicate executions at
    # the same source cell, even if BUY/SELL sides and fees look plausible.
    # Reviewed bounds keep this int64 key arithmetic safely below 2**63.
    if len(idx) and len(np.unique(idx * n_assets + cols)) != len(idx):
        raise ValueError('vectorbt native duplicate source session asset cell')
    return idx, size, price, fee
