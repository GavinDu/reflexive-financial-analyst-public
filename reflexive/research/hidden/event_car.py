"""Research-only arithmetic cumulative abnormal return (CAR), not tradable PnL.

Daily residuals can be less than -100%; they are not gross price returns and
must never be compounded as ``prod(1 + residual) - 1``. Event response includes
the observed event session and H-1 subsequent supplied source sessions.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

_CAR_SCHEMA = "rfa/event-response/arithmetic-residual-car/v1"


def _require_one_source_session_per_utc_day(source_sessions: pd.DatetimeIndex) -> None:
    """Refuse repeated intraday bars masquerading as distinct EOD sessions.

    This checks the supplied source *shape*, not original vendor first-known
    arrival or a venue holiday/half-day calendar. It must be applied before
    any ordinal H=1/H=5 response maturity or event-attribution lookup.
    """
    if (not isinstance(source_sessions, pd.DatetimeIndex)
            or source_sessions.tz is None or source_sessions.hasnans
            or not source_sessions.is_unique
            or not source_sessions.is_monotonic_increasing):
        raise ValueError("event CAR requires ordered aware source sessions")
    # UTC day, not local date, matches the RFA daily EOD-source contract.
    # A New York 16:00 bar crosses DST but remains one observed UTC day.
    try:
        days = source_sessions.tz_convert("UTC").normalize()
    except (ValueError, OverflowError) as exc:
        raise ValueError("event CAR cannot normalize UTC source days") from exc
    if not days.is_unique:
        raise ValueError("event CAR requires one observed source session per UTC day")


@dataclass(frozen=True, slots=True, init=False)
class ArithmeticResidualCAR:
    """Snapshot of a research-only event response, not executable PnL.

    The private tuple pair fixes value/asset identity at construction time.
    The familiar pandas Series property is a fresh defensive copy, so a
    consumer cannot falsify an earlier observation by editing that Series.
    This is a local value-integrity property, NOT source authentication.
    """

    response_schema: str
    event_session: pd.Timestamp
    last_observed_session: pd.Timestamp | None
    horizon_source_sessions: int
    _assets: tuple[str, ...]
    _values: tuple[float, ...]

    def __init__(self, response_schema: str, event_session: pd.Timestamp,
                 last_observed_session: pd.Timestamp | None,
                 horizon_source_sessions: int, abnormal_return_sum: pd.Series) -> None:
        if response_schema != _CAR_SCHEMA:
            raise ValueError("invalid arithmetic residual CAR response schema")
        if type(horizon_source_sessions) is not int or horizon_source_sessions not in (1, 5):
            raise ValueError("event CAR requires 1 or 5 source sessions")
        if (type(event_session) is not pd.Timestamp or pd.isna(event_session)
                or event_session.tz is None):
            raise ValueError("event CAR requires aware observed event session")
        if last_observed_session is not None and (
                type(last_observed_session) is not pd.Timestamp
                or pd.isna(last_observed_session)
                or last_observed_session.tz is None
                or last_observed_session < event_session):
            raise ValueError("event CAR last observed source clock is invalid")
        # Source-row windows are inclusive. H1 contains only the event row;
        # a mature H5 has four strictly later, distinct observed sessions.
        # End clocks alone cannot prove all five rows were actually observed,
        # but they must never contradict this necessary ordering invariant.
        if last_observed_session is not None and (
                (horizon_source_sessions == 1
                 and last_observed_session != event_session)
                or (horizon_source_sessions == 5
                    and last_observed_session == event_session)):
            raise ValueError("event CAR last observed horizon clock is impossible")
        if (type(abnormal_return_sum) is not pd.Series
                or not 1 <= len(abnormal_return_sum) <= 256
                or not abnormal_return_sum.index.is_unique
                or any(type(asset) is not str or not asset.strip()
                       for asset in abnormal_return_sum.index)):
            raise ValueError("event CAR requires unique typed asset identity")
        measured: list[float] = []
        for cell in abnormal_return_sum.to_numpy(dtype=object, na_value=np.nan, copy=True):
            if (isinstance(cell, (bool, np.bool_))
                    or not isinstance(cell, (int, float, np.integer, np.floating))):
                raise TypeError("event CAR requires numeric measured residuals")
            try:
                value = float(cell)
            except (ValueError, TypeError, OverflowError) as exc:
                raise ValueError("event CAR requires finite or unknown measurement") from exc
            if np.isinf(value):
                raise ValueError("event CAR requires finite or unknown measurement")
            measured.append(value)
        if last_observed_session is None and not np.isnan(measured).all():
            raise ValueError("partial event CAR must remain unknown, not a truncated result")
        object.__setattr__(self, "response_schema", response_schema)
        object.__setattr__(self, "event_session", event_session)
        object.__setattr__(self, "last_observed_session", last_observed_session)
        object.__setattr__(self, "horizon_source_sessions", horizon_source_sessions)
        object.__setattr__(self, "_assets", tuple(abnormal_return_sum.index))
        object.__setattr__(self, "_values", tuple(measured))

    @property
    def abnormal_return_sum(self) -> pd.Series:
        """Return a fresh, independently editable view of fixed observations."""
        return pd.Series(self._values, index=pd.Index(self._assets), dtype=float)

    @property
    def source_first_known_attested(self) -> bool:
        """This source observation never authenticates an external receipt."""
        return False

    @property
    def broker_execution_allowed(self) -> bool:
        """A research CAR is never an executable order authorization."""
        return False

    @property
    def promotion_authorized(self) -> bool:
        """A descriptive CAR cannot promote a research signal."""
        return False

    @property
    def mature_all_assets(self) -> bool:
        return bool(self.last_observed_session is not None
                    and np.isfinite(self._values).all())


def cumulative_arithmetic_event_residual(
        daily_residuals: pd.DataFrame, event_session: pd.Timestamp, *,
        horizon_source_sessions: int = 5) -> ArithmeticResidualCAR:
    """Sum H *observed* abnormal-return residuals, inclusive of event row.

    A single missing daily source observation makes that asset's CAR unknown.
    A partial event window is structurally immature, never a zero outcome.
    Source clock validity and external original first-known receipts are
    independent gates; timestamps alone do not attest publication timing.
    """
    if type(horizon_source_sessions) is not int or horizon_source_sessions not in (1, 5):
        raise ValueError("event CAR requires explicitly modeled 1 or 5 source sessions")
    if (type(daily_residuals) is not pd.DataFrame
            or not 1 <= len(daily_residuals.columns) <= 256
            or len(daily_residuals) * len(daily_residuals.columns) > 2_000_000
            or not isinstance(daily_residuals.index, pd.DatetimeIndex)
            or daily_residuals.index.tz is None
            or daily_residuals.index.hasnans
            or daily_residuals.index.has_duplicates
            or not daily_residuals.index.is_monotonic_increasing
            or not daily_residuals.columns.is_unique
            or any(type(asset) is not str or not asset.strip()
                   for asset in daily_residuals.columns)):
        raise ValueError("event CAR requires ordered aware typed numeric source residuals")
    if (type(event_session) is not pd.Timestamp
            or event_session.tz is None or pd.isna(event_session)):
        raise ValueError("event CAR requires a source-observed aware event instant")
    source_row = daily_residuals.index.get_indexer([event_session])[0]
    if source_row < 0:
        raise ValueError("event CAR event time is not a source-observed session")
    empty = pd.Series(np.nan, index=daily_residuals.columns.copy(), dtype=float)
    until = source_row + horizon_source_sessions
    # An H1/H5 CAR knows only observed source rows through its response
    # window. Later intraday duplicates cannot rewrite a mature result.
    # Earlier and within-window repeated EOD days still fail closed.
    observed_end = min(until, len(daily_residuals))
    _require_one_source_session_per_utc_day(daily_residuals.index[:observed_end])
    if until > len(daily_residuals):
        return ArithmeticResidualCAR(
            _CAR_SCHEMA, event_session, None, horizon_source_sessions, empty)

    # Verify only the immutable observed response window, not observations
    # strictly after it. A future bad revision must not invalidate an earlier
    # mature event, even when pandas upcasts an entire column to object.
    window = daily_residuals.iloc[source_row:until]
    # pandas Copy-on-Write may expose a read-only view. Missing-value
    # conversion needs an owned array, even though the source stays immutable.
    for cell in window.to_numpy(dtype=object, na_value=np.nan, copy=True).flat:
        if (isinstance(cell, (bool, np.bool_))
                or not isinstance(cell, (int, float, np.integer, np.floating))):
            raise TypeError("event CAR requires measured numeric daily residuals")
    try:
        segment = window.to_numpy(dtype=float, na_value=np.nan, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("event CAR requires measured numeric daily residuals") from exc
    # Within-window infinity is corruption, not admissible missingness.
    if np.isinf(segment).any():
        raise ValueError("event CAR source residuals cannot be infinite")
    complete_assets = np.isfinite(segment).all(axis=0)
    sums = np.full(len(daily_residuals.columns), np.nan, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        sums[complete_assets] = segment[:, complete_assets].sum(axis=0)
    if not np.isfinite(sums[complete_assets]).all():
        raise ValueError("event CAR cumulative abnormal return overflowed")
    return ArithmeticResidualCAR(
        _CAR_SCHEMA, event_session, daily_residuals.index[until - 1],
        horizon_source_sessions,
        pd.Series(sums, index=daily_residuals.columns.copy(), dtype=float),
    )
