"""Fail-closed, fully observed latent-state distances for historical analogs.

A distance is *not* causal evidence, a calibrated predictive probability, or
proof of first-known historical market information. Non-comparable event
states receive +infinity and must not participate in kernel weighting.
"""
from __future__ import annotations

from collections.abc import Sequence
from math import isfinite

import numpy as np
import pandas as pd


class UnidentifiableAnalogStateError(ValueError):
    """No usable historical scale exists for descriptive analog research."""


def _numeric_state(value: object, names: list[str]) -> np.ndarray | None:
    """Read a typed, completely observed factor vector without coercion."""
    if (not isinstance(value, pd.Series) or not value.index.is_unique
            or len(value) != len(names)
            or any(type(k) is not str or not k.strip() for k in value.index)
            or set(value.index) != set(names)
            or getattr(value.dtype, "kind", "") not in "iuf"):
        return None
    try:
        data = value.reindex(names).to_numpy(dtype=float)
    except (OverflowError, TypeError, ValueError):
        return None
    if not np.isfinite(data).all():
        return None
    return data


def state_distances(current_state: pd.Series, events: Sequence[object]) -> pd.Series:
    """Standardized distance on identical, fully known factor dimensions.

    Rejects missing/zero-variance comparability rather than replacing NaN
    with a false zero deviation. At least two complete distinct event states
    are needed to estimate the historical scale. The provided source inputs
    are not mutated, and failed event states are excluded as +infinity.
    """
    if (not isinstance(current_state, pd.Series)
            or not current_state.index.is_unique or current_state.empty
            or any(type(k) is not str or not k.strip()
                   for k in current_state.index)):
        raise ValueError("synthetic analog requires named current factors")
    names = list(current_state.index)
    now = _numeric_state(current_state, names)
    if now is None:
        raise ValueError("synthetic analog current state is not fully observed")
    if (not isinstance(events, (list, tuple)) or not events
            or len(events) > 10000):
        raise ValueError("synthetic analog requires bounded historical events")
    ids: list[str] = []
    valid: list[np.ndarray] = []
    valid_ids: list[str] = []
    for event in events:
        eid = getattr(event, "event_id", None)
        if type(eid) is not str or not eid.strip() or eid in ids:
            raise ValueError("synthetic analog requires unique event identifiers")
        ids.append(eid)
        confidence = getattr(event, "confidence", None)
        if (type(confidence) not in (int, float)
                or not 0 <= confidence <= 1 or not isfinite(confidence)):
            raise ValueError("invalid synthetic event confidence")
        if confidence == 0:
            continue
        state = _numeric_state(getattr(event, "factor_state", None), names)
        if state is not None:
            valid_ids.append(eid)
            valid.append(state)
    if len(valid) < 2:
        raise UnidentifiableAnalogStateError("synthetic analog lacks two comparable event states")
    panel = np.stack(valid, axis=0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        center = panel.mean(axis=0)
        scale = panel.std(axis=0, ddof=1)
        scaled = (panel - center) / scale
        current_scaled = (now - center) / scale
        distance = np.sqrt(((scaled - current_scaled) ** 2).sum(axis=1))
    if (not np.isfinite(center).all() or not np.isfinite(scale).all()
            or (scale <= 0).any() or not np.isfinite(distance).all()):
        raise UnidentifiableAnalogStateError("synthetic analog factor scale is unidentifiable")
    result = pd.Series(np.inf, index=pd.Index(ids, dtype="object"), dtype=float)
    result.loc[valid_ids] = distance
    return result
