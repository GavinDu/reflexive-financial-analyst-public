"""A source-mature *research* CAR matrix; no PnL, calibration, or execution.

Pure boundary for future analog selection. Every row is an additive arithmetic
residual from the same event-inclusive H5 family, validated against one exact
caller-supplied observed session index and a decision cutoff. Those sessions
are NOT independently attested original first-known market-data receipts.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .event_car import ArithmeticResidualCAR, _require_one_source_session_per_utc_day
from .events import EventRecord

_CAR_SCHEMA = "rfa/event-response/arithmetic-residual-car/v1"
_H = 5


@dataclass(frozen=True, slots=True, init=False)
class SourceMatureCARH5:
    """Local value snapshot of already-matured event CAR, never a trade label."""

    response_schema: str
    response_origin: str
    horizon_source_sessions: int
    decision_asof: pd.Timestamp
    _event_ids: tuple[str, ...]
    _assets: tuple[str, ...]
    _event_sessions: tuple[pd.Timestamp, ...]
    _response_ends: tuple[pd.Timestamp, ...]
    _values: tuple[tuple[float, ...], ...]

    @property
    def data(self) -> pd.DataFrame:
        """Defensive copy: editing the DataFrame does not rewrite evidence."""
        return pd.DataFrame(
            self._values, index=pd.Index(self._event_ids, name="event_id"),
            columns=pd.Index(self._assets), dtype=float,
        )

    @property
    def event_sessions(self) -> tuple[pd.Timestamp, ...]:
        return self._event_sessions

    @property
    def last_response_sessions(self) -> tuple[pd.Timestamp, ...]:
        return self._response_ends

    @property
    def source_first_known_attested(self) -> bool:
        return False

    @property
    def broker_execution_allowed(self) -> bool:
        return False


def build_source_mature_car_h5(
        events: list[EventRecord], assets: list[str],
        source_sessions: pd.DatetimeIndex, *, decision_asof: pd.Timestamp,
) -> SourceMatureCARH5:
    """Refuse any history not measured, H5-matured and CAR-typed by decision.

    Event horizon is [event, event+5) *source session rows*, unlike decision
    H5 raw-price returns (decision, decision+5]. The caller's session index is
    an as-of research assumption, not a signed source-vintage receipt.
    """
    if (type(assets) is not list or not 1 <= len(assets) <= 256
            or any(type(a) is not str or not a.strip() for a in assets)
            or len(set(assets)) != len(assets)):
        raise ValueError("typed CAR matrix requires unique ordered asset identities")
    if (type(events) is not list or not 1 <= len(events) <= 10000
            or len(events) * len(assets) > 250000):
        raise ValueError("typed CAR matrix requires bounded nonempty event history")
    if (not isinstance(source_sessions, pd.DatetimeIndex)
            or not 1 <= len(source_sessions) <= 500000
            or source_sessions.tz is None or source_sessions.hasnans
            or not source_sessions.is_unique
            or not source_sessions.is_monotonic_increasing):
        raise ValueError("typed CAR matrix requires ordered aware observed source sessions")
    if (type(decision_asof) is not pd.Timestamp or pd.isna(decision_asof)
            or decision_asof.tz is None
            or source_sessions.get_indexer([decision_asof])[0] < 0):
        raise ValueError("typed CAR matrix decision clock must be an observed source session")
    # Validate only the source rows known by this historical decision.
    # Future intraday bars cannot retroactively invalidate mature CAR H5.
    decision_pos = int(source_sessions.get_indexer([decision_asof])[0])
    _require_one_source_session_per_utc_day(source_sessions[:decision_pos + 1])

    seen: set[str] = set()
    ids: list[str] = []
    starts: list[pd.Timestamp] = []
    ends: list[pd.Timestamp] = []
    values: list[tuple[float, ...]] = []
    asset_index = pd.Index(assets)

    for event in events:
        if (not isinstance(event, EventRecord)
                or type(event.event_id) is not str or not event.event_id.strip()
                or event.event_id in seen):
            raise ValueError("invalid or duplicate typed CAR event identity")
        seen.add(event.event_id)
        if (type(event.date) is not pd.Timestamp or pd.isna(event.date)
                or event.date.tz is None):
            raise ValueError("typed CAR event requires observed aware source clock")
        event_pos = source_sessions.get_indexer([event.date])[0]
        if event_pos < 0:
            raise ValueError("typed CAR event source clock absent from observed sessions")

        # Check both producer fields; no arbitrary Series or raw price marks
        # may impersonate the typed residual CAR family.
        if event.event_car_family != _CAR_SCHEMA:
            raise ValueError("typed CAR event family unavailable or incompatible")
        one = event.typed_car_1d
        five = event.typed_car_5d
        if not isinstance(one, ArithmeticResidualCAR) or not isinstance(five, ArithmeticResidualCAR):
            raise ValueError("typed CAR event family requires both H1 and H5 records")
        if (not one.abnormal_return_sum.index.equals(asset_index)
                or not five.abnormal_return_sum.index.equals(asset_index)):
            raise ValueError("typed CAR event asset order differs from requested assets")
        if one.last_observed_session != event.date:
            raise ValueError("typed CAR H1 source end does not match event source clock")
        if not one.mature_all_assets:
            raise ValueError("typed CAR H1 source response is incomplete")

        # A typed row is not allowed to arrive with *simultaneously valid*
        # unlabeled legacy responses: that would silently mix units later.
        for legacy in (event.response_1d, event.response_5d):
            if (not isinstance(legacy, pd.Series)
                    or not legacy.index.equals(asset_index)
                    or getattr(legacy.dtype, "kind", "") not in "iuf"
                    or not legacy.isna().all()):
                raise ValueError("mixed legacy return and typed CAR response")

        until = event_pos + _H
        if until > len(source_sessions) or five.last_observed_session is None:
            raise ValueError("typed CAR H5 event response is not fully source-mature")
        exact_last = source_sessions[until - 1]
        if five.last_observed_session != exact_last:
            raise ValueError("typed CAR H5 source end is not the fifth observed session")
        if exact_last > decision_asof:
            raise ValueError("typed CAR event response not mature by decision cutoff")
        measured = five.abnormal_return_sum.to_numpy(dtype=float)
        if not np.isfinite(measured).all() or not five.mature_all_assets:
            raise ValueError("typed CAR matrix requires complete finite H5 event responses")
        ids.append(event.event_id)
        starts.append(event.date)
        ends.append(exact_last)
        values.append(tuple(float(v) for v in measured))

    result = object.__new__(SourceMatureCARH5)
    for field, value in (
            ("response_schema", _CAR_SCHEMA),
            ("response_origin", "event_inclusive"),
            ("horizon_source_sessions", _H),
            ("decision_asof", decision_asof),
            ("_event_ids", tuple(ids)),
            ("_assets", tuple(assets)),
            ("_event_sessions", tuple(starts)),
            ("_response_ends", tuple(ends)),
            ("_values", tuple(values))):
        object.__setattr__(result, field, value)
    return result
