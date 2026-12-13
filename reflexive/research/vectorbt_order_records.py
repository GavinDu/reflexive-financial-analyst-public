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
    expected_cost_bps: float | object = _UNBOUND_FEE_BPS,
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
            or not math.isfinite(expected_cost_bps)
            or not 0 <= expected_cost_bps <= 1000):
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
        if (not isinstance(source.index, pd.DatetimeIndex)
                or source.index.hasnans or not source.index.is_unique
                or not source.index.is_monotonic_increasing
                or not source.columns.is_unique
                or any(getattr(t, 'kind', '') not in 'iuf' for t in source.dtypes)):
            raise ValueError('vectorbt observed source close panel invalid')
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
    if (np.any(ids < 0) or len(np.unique(ids)) != len(ids)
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
        if (not np.isfinite(expected_fee).all()
                or (expected_cost_bps > 0 and (expected_fee <= 0).any())
                or not np.isclose(fee, expected_fee,
                                  rtol=2e-12, atol=0.0).all()):
            raise ValueError('vectorbt native commission fee rate mismatch')
    if source_values is not None and not np.array_equal(
            price, source_values[idx, cols]):
        raise ValueError('vectorbt native order price differs from observed source close')
    return idx, size, price, fee


def validated_vectorbt_order_schedule(
    records: pd.DataFrame, scheduled_targets: pd.DataFrame, *,
    source_index: pd.DatetimeIndex, source_assets: pd.Index,
    expected_cost_bps: float | object = _UNBOUND_FEE_BPS,
    observed_close_prices: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bind strict v1.2.1 modeled records to an issued RFA source-bar intent.

    A valid native ``idx`` is not evidence of a legitimate order: it must
    reference a nonmissing scheduled target for the same instrument and exact
    observed EOD source row. This is research-model consistency only; never a
    broker acknowledgement, fill provenance or first-known venue clock.
    """
    if (not isinstance(source_index, pd.DatetimeIndex)
            or source_index.empty or source_index.hasnans
            or not source_index.is_unique
            or not source_index.is_monotonic_increasing):
        raise ValueError('vectorbt source intent requires exact ordered observed sessions')
    utc_dates = (source_index.tz_convert('UTC').normalize()
                 if source_index.tz is not None else source_index.normalize())
    if not utc_dates.is_unique:
        raise ValueError('vectorbt source intent requires one source EOD bar per UTC date')
    if (not isinstance(source_assets, pd.Index)
            or not source_assets.is_unique
            or any(type(asset) is not str or not asset.strip()
                   for asset in source_assets)):
        raise ValueError('vectorbt source universe requires unique literal asset IDs')
    if (not isinstance(scheduled_targets, pd.DataFrame)
            or not scheduled_targets.columns.equals(source_assets)):
        raise ValueError('vectorbt native order column differs from source universe')
    if (scheduled_targets.empty
            or not scheduled_targets.index.equals(source_index)
            or not scheduled_targets.columns.is_unique
            or any(type(c) is not str or not c.strip()
                   for c in scheduled_targets.columns)
            or any(t != np.dtype('float64') for t in scheduled_targets.dtypes)):
        raise ValueError('vectorbt source intent requires an aligned float64 target mask')
    values = scheduled_targets.to_numpy(dtype=np.float64, copy=True)
    if (np.isinf(values).any()
            or (values[np.isfinite(values)] < 0).any()
            or (values[np.isfinite(values)] > 1).any()
            or (np.nansum(values, axis=1) > 1 + 1e-12).any()):
        raise ValueError('vectorbt source intent includes an invalid long-only target')
    # Validate and read col/side from ONE private receipt snapshot, so a
    # caller edit between validation and intent binding cannot change rows.
    if (type(records) is pd.DataFrame
            and len(records) <= _MAX_VECTORBT_ORDER_ROWS):
        records = records.copy(deep=True)
    idx, size, price, fee = validated_vectorbt_order_records(
        records, n_sessions=len(source_index), n_assets=len(values[0]),
        expected_cost_bps=expected_cost_bps,
        observed_close_prices=observed_close_prices)
    if len(idx):
        col = records['col'].to_numpy(copy=True)
        side = records['side'].to_numpy(copy=True)
        issued = values[idx, col]
        if not np.isfinite(issued).all():
            raise ValueError('vectorbt native receipt on unscheduled source intent/session')
        if ((side == 0) & (issued <= 0)).any():
            raise ValueError('vectorbt native BUY contradicts zero target source intent')
    return idx, size, price, fee
