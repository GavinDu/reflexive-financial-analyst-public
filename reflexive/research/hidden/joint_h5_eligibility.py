"""Nontradable joint source maturity of event CAR and raw-price H5 labels.

Factor-neutral event CAR is event-INCLUSIVE [j,j+4] on observed one-step
residuals. The OOS KDE raw-price H5 label is decision-EXCLUSIVE (j,j+5]
on price closes. One extra CLOSE row is needed for the raw-price label.
No vendor first-known, venue execution, broker PnL, or calibrated alpha.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from numbers import Real

import numpy as np
import pandas as pd

from .events import EventRecord
from .typed_walkforward_events import select_asof_typed_car_events

_CAR = "rfa/event-response/arithmetic-residual-car/v1"
_PRICE = "rfa/event-response/raw-price-geometric-h5-decision-exclusive/v1"
_H = 5


@dataclass(frozen=True, slots=True, init=False)
class JointMatureH5Events:
    """Research-only source-row eligibility; no numeric CAR-price translation."""

    event_response_schema: str
    density_label_schema: str
    decision_asof: pd.Timestamp
    event_ids: tuple[str, ...]
    car_source_ends: tuple[pd.Timestamp, ...]
    price_label_exits: tuple[pd.Timestamp, ...]
    _events: tuple[EventRecord, ...]

    @property
    def event_records(self) -> list[EventRecord]:
        """Return defensive clones; callers cannot modify the recorded cohort."""
        return deepcopy(list(self._events))

    @property
    def original_source_first_known_attested(self) -> bool:
        return False

    @property
    def broker_execution_allowed(self) -> bool:
        return False

    @property
    def promotion_authorized(self) -> bool:
        return False


def _observed_price_prefix(panel: pd.DataFrame, through: int) -> np.ndarray:
    """Typed validation of *past observed cells* without future dtype coercion.

    Object-typed columns can arise from changes *after* the decision; do not
    let that future edit affect the observed prefix, but NEVER coerce a
    present-day string/boolean into a numeric price or missing zero.
    """
    cells = panel.iloc[:through + 1].to_numpy(dtype=object)
    if any(not isinstance(v, Real) or isinstance(v, (bool, np.bool_))
           for v in cells.flat):
        raise ValueError("raw-price source has coercive or nonnumeric observed marks")
    try:
        measured = np.asarray(cells, dtype=np.float64)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("raw-price source has unrepresentable observed marks") from exc
    if (not np.isfinite(measured).all() or (measured <= 0).any()):
        raise ValueError("raw-price source has missing/nonpositive/nonfinite observed marks")
    # Source integer marks can lose precision when converted to binary64,
    # including object-backed integer values in an observed historical prefix.
    # Check original observed cells only; future rows and their dtypes never
    # rewrite a prior decision's source eligibility.
    if any(isinstance(original, (int, np.integer))
           and int(converted) != int(original)
           for original, converted in zip(cells.flat, measured.flat, strict=True)):
        raise ValueError("raw-price source integer mark loses precision as float")
    return measured


def select_joint_mature_car_and_raw_h5(
    raw_events: list[dict], neutral: pd.DataFrame, factors: pd.DataFrame,
    price_close: pd.DataFrame, assets: list[str], *,
    target: str, decision_asof: pd.Timestamp,
) -> JointMatureH5Events:
    """Retain an event only once BOTH noninterchangeable H5 clocks mature.

    Does not use numeric event CAR to create raw-price labels. This gate is
    an opt-in research helper, NOT yet wired to canonical walk_forward KDE.
    """
    if (type(assets) is not list or not 1 <= len(assets) <= 256
            or any(type(a) is not str or not a.strip() for a in assets)
            or len(set(assets)) != len(assets)
            or type(target) is not str or target not in assets):
        raise ValueError("joint H5 source requires ordered target and asset identities")
    if (not isinstance(price_close, pd.DataFrame)
            or not isinstance(price_close.index, pd.DatetimeIndex)
            or price_close.index.tz is None or price_close.index.hasnans
            or not price_close.index.is_unique
            or not price_close.index.is_monotonic_increasing
            or not price_close.columns.equals(pd.Index(assets))
            or not isinstance(neutral, pd.DataFrame)
            or not isinstance(neutral.index, pd.DatetimeIndex)
            or not 2 <= len(price_close) <= 50001
            or len(price_close) * len(assets) > 1000000
            or not price_close.index[1:].equals(neutral.index)):
        raise ValueError("joint H5 price source must align exactly to one-step residual clock")
    if (type(decision_asof) is not pd.Timestamp or pd.isna(decision_asof)
            or decision_asof.tz is None):
        raise ValueError("joint H5 requires timezone-aware source decision instant")
    decision_price_pos = int(price_close.index.get_indexer([decision_asof])[0])
    if decision_price_pos < 1 or decision_price_pos >= len(price_close):
        raise ValueError("joint H5 decision must match an observed residual/price source row")
    # A retrospective decision is based on source dates known by that cutoff.
    # Validate duplicate supplied EOD days in the *as-of prefix* only:
    # a future intraday duplicate must not rewrite earlier eligibility.
    observed_days = price_close.index[:decision_price_pos + 1].tz_convert("UTC").normalize()
    if not observed_days.is_unique:
        raise ValueError("joint H5 source has repeated observed UTC day at decision")
    # Before building any eligible event or raw price H5, validate historical
    # price-target labels on only the source as-of prefix. Future values are
    # never read, and cannot change the source family or measured membership.
    prefix = _observed_price_prefix(price_close, decision_price_pos)
    target_values = prefix[:, assets.index(target)]
    if len(target_values) > _H:
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            gross = target_values[_H:] / target_values[:-_H]
            returns = gross - 1.0
        if (not np.isfinite(gross).all() or (gross <= 0).any()
                or not np.isfinite(returns).all() or (returns <= -1).any()):
            raise ValueError("raw-price H5 labels cannot be represented without overflow/underflow")

    # Validate all provided raw event clocks through the existing strict
    # producer boundary FIRST; filtering prices first could hide a future
    # or NaT event, and is forbidden even if its CAR would be excluded.
    candidates = select_asof_typed_car_events(
        raw_events, neutral, factors, assets, decision_asof=decision_asof)
    selected: list[EventRecord] = []
    price_exits: list[pd.Timestamp] = []
    for event in candidates:
        entry = int(price_close.index.get_indexer([event.date])[0])
        if entry < 1:
            raise ValueError("typed CAR event source not on actual observed price session")
        exit_pos = entry + _H
        if exit_pos > decision_price_pos:
            # A complete CAR H5 alone is not a completed raw-price H5!
            continue
        if event.event_car_family != _CAR:
            raise ValueError("joint H5 event is not typed arithmetic residual CAR")
        selected.append(event)
        price_exits.append(price_close.index[exit_pos])

    result = object.__new__(JointMatureH5Events)
    for field, val in (
            ("event_response_schema", _CAR),
            ("density_label_schema", _PRICE),
            ("decision_asof", decision_asof),
            ("event_ids", tuple(e.event_id for e in selected)),
            ("car_source_ends", tuple(e.typed_car_5d.last_observed_session
                                      for e in selected)),
            ("price_label_exits", tuple(price_exits)),
            ("_events", tuple(deepcopy(selected)))):
        object.__setattr__(result, field, val)
    return result
