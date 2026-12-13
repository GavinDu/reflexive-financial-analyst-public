"""Research-only decision-exclusive H5 raw-price label; never event CAR or PnL.

An H5 forward-price label needs six *observed* source marks: the decision
session mark and its five successor session marks. No exchange executable
price, original first-known provider receipt, or broker fill is implied.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

_RAW_H5_SCHEMA = "rfa/event-response/raw-price-geometric-h5-decision-exclusive/v1"
_HORIZON = 5


@dataclass(frozen=True, slots=True, init=False)
class RawPriceGeometricH5:
    """Immutable mark-to-mark statistical outcome, not an executable order."""

    response_schema: str
    decision_session: pd.Timestamp
    last_observed_session: pd.Timestamp | None
    horizon_source_sessions: int
    _assets: tuple[str, ...]
    _values: tuple[float, ...]

    def __init__(self, response_schema: str, decision_session: pd.Timestamp,
                 last_observed_session: pd.Timestamp | None,
                 raw_price_return: pd.Series,
                 *, horizon_source_sessions: int = _HORIZON) -> None:
        if response_schema != _RAW_H5_SCHEMA:
            raise ValueError("invalid raw-price H5 decision-exclusive schema")
        if type(horizon_source_sessions) is not int or horizon_source_sessions != _HORIZON:
            raise ValueError("raw-price H5 requires exactly 5 successor sessions")
        if (type(decision_session) is not pd.Timestamp
                or pd.isna(decision_session) or decision_session.tz is None):
            raise ValueError("raw-price H5 decision clock must be source-observed aware")
        if last_observed_session is not None and (
                type(last_observed_session) is not pd.Timestamp
                or pd.isna(last_observed_session)
                or last_observed_session.tz is None
                or last_observed_session <= decision_session):
            raise ValueError("raw-price H5 last source session is invalid")
        if (not isinstance(raw_price_return, pd.Series)
                or not 1 <= len(raw_price_return) <= 256
                or not raw_price_return.index.is_unique
                or any(type(asset) is not str or not asset.strip()
                       for asset in raw_price_return.index)):
            raise ValueError("raw-price H5 requires unique typed asset identity")
        measured: list[float] = []
        for cell in raw_price_return.to_numpy(dtype=object, na_value=np.nan, copy=True):
            if (isinstance(cell, (bool, np.bool_))
                    or not isinstance(cell, (int, float, np.integer, np.floating))):
                raise ValueError("raw-price H5 requires measured numeric returns")  # noqa: TRY004 - callers and tests expect ValueError
            try:
                value = float(cell)
            except (OverflowError, ValueError, TypeError) as exc:
                raise ValueError("raw-price H5 return is not representable") from exc
            if np.isinf(value):
                raise ValueError("raw-price H5 return is not finite or unknown")
            if np.isfinite(value) and value <= -1:
                raise ValueError("raw-price H5 valid positive marks cannot yield <= -100%")
            measured.append(value)
        if last_observed_session is None and not np.isnan(measured).all():
            raise ValueError("immature raw-price H5 cannot contain an invented outcome")
        object.__setattr__(self, "response_schema", response_schema)
        object.__setattr__(self, "decision_session", decision_session)
        object.__setattr__(self, "last_observed_session", last_observed_session)
        object.__setattr__(self, "horizon_source_sessions", _HORIZON)
        object.__setattr__(self, "_assets", tuple(raw_price_return.index))
        object.__setattr__(self, "_values", tuple(measured))

    @property
    def raw_price_return(self) -> pd.Series:
        """Fresh Series; mutating it cannot rewrite a measured history."""
        return pd.Series(self._values, index=pd.Index(self._assets), dtype=float)

    @property
    def mature_all_assets(self) -> bool:
        return bool(self.last_observed_session is not None
                    and np.isfinite(self._values).all())

    @property
    def source_first_known_attested(self) -> bool:
        return False

    @property
    def broker_execution_allowed(self) -> bool:
        return False


def geometric_raw_price_h5(
        close: pd.DataFrame, decision_session: pd.Timestamp,
) -> RawPriceGeometricH5:
    """Source-row H5 mark return close[t+5] / close[t] - 1, not tradable PnL.

    Do not validate later rows or full-column dtype: revised future rows can
    change a pandas column to object after an earlier label has matured.
    """
    if (not isinstance(close, pd.DataFrame)
            or not isinstance(close.index, pd.DatetimeIndex)
            or close.index.tz is None or close.index.hasnans
            or close.index.has_duplicates
            or not close.index.is_monotonic_increasing
            or not close.columns.is_unique
            or not 1 <= len(close.columns) <= 256
            or len(close) * len(close.columns) > 2_000_000
            or any(type(asset) is not str or not asset.strip()
                   for asset in close.columns)):
        raise ValueError("raw-price H5 requires ordered aware observed source prices")
    if (type(decision_session) is not pd.Timestamp
            or pd.isna(decision_session) or decision_session.tz is None):
        raise ValueError("raw-price H5 decision clock must be source-observed aware")
    pos = close.index.get_indexer([decision_session])[0]
    if pos < 0:
        raise ValueError("raw-price H5 decision row absent from observed source")
    until = min(pos + _HORIZON + 1, len(close))
    window = close.iloc[pos:until]
    # Validate only actually present marks of this prospective label horizon.
    # NaN is unknown evidence; coercive values and non-positive marks are not.
    for cell in window.to_numpy(dtype=object, na_value=np.nan, copy=True).flat:
        if (isinstance(cell, (bool, np.bool_))
                or not isinstance(cell, (int, float, np.integer, np.floating))):
            raise ValueError("raw-price H5 source price must be measured numeric")  # noqa: TRY004 - callers and tests expect ValueError
    try:
        observations = window.to_numpy(dtype=float, na_value=np.nan, copy=True)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("raw-price H5 source price must be measured numeric") from exc
    if (np.isinf(observations).any()
            or ((observations <= 0) & np.isfinite(observations)).any()):
        raise ValueError("raw-price H5 needs strictly positive finite source marks")
    unknown = pd.Series(np.nan, index=close.columns.copy(), dtype=float)
    if len(window) != _HORIZON + 1:
        return RawPriceGeometricH5(_RAW_H5_SCHEMA, decision_session, None, unknown)
    complete_assets = np.isfinite(observations).all(axis=0)
    out = np.full(len(close.columns), np.nan, dtype=float)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        out[complete_assets] = (
            observations[-1, complete_assets] / observations[0, complete_assets] - 1
        )
    if (not np.isfinite(out[complete_assets]).all()
            or (out[complete_assets] <= -1).any()):
        # Positive source marks imply gross return > 0; detecting a 100%
        # drop here signals floating underflow/rounding, not observed ruin.
        raise ValueError("raw-price H5 geometric quotient overflowed or underflowed")
    return RawPriceGeometricH5(
        _RAW_H5_SCHEMA, decision_session, close.index[pos + _HORIZON],
        pd.Series(out, index=close.columns.copy(), dtype=float),
    )
