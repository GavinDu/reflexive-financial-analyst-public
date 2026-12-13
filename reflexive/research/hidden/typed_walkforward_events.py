"""As-of event source-session cohort for opt-in research CAR scoring.

The price-bar index has one extra leading row versus one-session returns.
A CAR event includes the *residual* event row and four successors; the
raw-price H5 OOS decision label instead spans five succeeding close marks.
These two clocks and numeric families must not be interchanged.

No original vendor first-known guarantee, calibrated predictive power,
broker PnL, or paper/live authority is created by this source-local gate.
"""
from __future__ import annotations

from math import isfinite

import pandas as pd

from .event_car import _require_one_source_session_per_utc_day
from .events import EventRecord, make_events
from .typed_car_matrix import build_source_mature_car_h5


def select_asof_typed_car_events(
    raw_events: list[dict], neutral: pd.DataFrame,
    factors: pd.DataFrame, assets: list[str], *,
    decision_asof: pd.Timestamp,
) -> list[EventRecord]:
    """Create only H5-matured CAR events as known on an exact source row.

    First truncate BOTH residuals and factor states at the decision instant,
    preventing a future observation from influencing even the construction
    of an event later discarded for immaturity. Incomplete *mature* values
    fail the whole candidate set; immature event candidates are absent.
    The original source-session index is caller-supplied and not attested.
    """
    if (type(raw_events) is not list or len(raw_events) > 10000
            or any(type(e) is not dict for e in raw_events)):
        raise ValueError("typed CAR selection requires bounded source event list")
    if (type(assets) is not list or not 1 <= len(assets) <= 256
            or len(set(map(str, assets))) != len(assets)
            or any(type(a) is not str or not a.strip() for a in assets)):
        raise ValueError("typed CAR selection requires unique ordered asset IDs")
    if (not isinstance(neutral, pd.DataFrame)
            or not isinstance(factors, pd.DataFrame)
            or not isinstance(neutral.index, pd.DatetimeIndex)
            or not 1 <= len(neutral.index) <= 500000
            or neutral.index.tz is None or neutral.index.hasnans
            or not neutral.index.is_unique
            or not neutral.index.is_monotonic_increasing
            or not factors.index.equals(neutral.index)
            or not neutral.columns.is_unique
            or not neutral.columns.equals(pd.Index(assets))
            or not factors.columns.is_unique
            or factors.empty):
        raise ValueError("typed CAR requires aligned ordered aware residual asset/source columns and factors")
    if (type(decision_asof) is not pd.Timestamp
            or pd.isna(decision_asof) or decision_asof.tz is None):
        raise ValueError("typed CAR selection requires aware exact source decision clock")
    decision_pos = int(neutral.index.get_indexer([decision_asof])[0])
    if decision_pos < 0:
        raise ValueError("typed CAR selection decision not on observed source sessions")
    # A no-mature-event outcome is still a source-integrity decision. Verify
    # only the observed as-of prefix: future duplicate intraday rows must
    # neither certify five sessions today nor rewrite a past decision.
    _require_one_source_session_per_utc_day(neutral.index[:decision_pos + 1])
    for raw in raw_events:
        try:
            dt = pd.Timestamp(raw["date"])
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            raise ValueError("typed CAR source event requires an observed event clock") from exc
        if pd.isna(dt) or dt.tz is None:
            raise ValueError("typed CAR source event needs aware observed clock")
        # Validate the entire declared source cohort before five-session
        # eligibility removes immature rows. The producer validates these
        # fields for mature events; an immature event must not conceal a
        # forged confidence or receive invented external source weight.
        if "confidence" in raw:
            confidence = raw["confidence"]
            if (type(confidence) not in (int, float)
                    or not isfinite(confidence)
                    or not 0 <= confidence <= 1):
                raise ValueError("invalid raw event confidence")
        elif raw.get("source", "price_detector") != "price_detector":
            raise ValueError("missing raw event confidence")
        pos = int(neutral.index.get_indexer([dt])[0])
        if pos < 0:
            raise ValueError("typed CAR event missing from observed residual source index")
        if pos > decision_pos:
            raise ValueError("typed CAR future source event after decision cutoff")

    # Never use a future value, including a future factor STATE. Avoid
    # constructing CAR on the entire source and then filtering the result.
    source = neutral.iloc[:decision_pos + 1]
    states = factors.iloc[:decision_pos + 1]
    eligible_raw: list[dict] = []
    for raw in raw_events:
        pos = int(source.index.get_indexer([pd.Timestamp(raw["date"])])[0])
        if pos + 5 <= len(source.index):
            eligible_raw.append(raw)
    if not eligible_raw:
        return []
    selected = make_events(eligible_raw, source, states,
                           attach_arithmetic_car=True)
    # One strict downstream family and H5 maturity proof; unlike
    # the legacy complete_response(), this never checks compounded residuals.
    build_source_mature_car_h5(selected, assets, source.index,
                               decision_asof=decision_asof)
    return selected
