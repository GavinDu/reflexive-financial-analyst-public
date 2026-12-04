"""#257 typed numeric observed event returns, unknown != measured zero."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.events import EventRecord, build_event_matrix


def _e(value, *, horizon="5d"):
    response = pd.Series({"GLD": value, "VOO": .02})
    record = EventRecord(event_id="EV-A", date=pd.Timestamp("2026-10-01"),
                         label="modeled", event_type="labeled")
    if horizon == "5d":
        record.response_5d = response
    else:
        record.response_1d = response
    return record


@pytest.mark.parametrize("invalid", [True, False, "0.125", "1", np.inf, -np.inf,
                                     {}, [], complex(0.1,0.2)])
def test_malformed_or_infinite_return_denied_without_coercion(invalid):
    with pytest.raises(ValueError, match="^invalid hidden event response measurement$"):
        build_event_matrix([_e(invalid)], ["GLD", "VOO"])


@pytest.mark.parametrize("horizon", ["1d", "5d"])
def test_malformed_horizon_specific_measurement_denied(horizon):
    with pytest.raises(ValueError, match="response measurement"):
        build_event_matrix([_e("0.01", horizon=horizon)], ["GLD"], horizon=horizon)


def test_only_explicit_nan_is_unknown_and_never_flat_zero():
    event = _e(np.nan)
    result = build_event_matrix([event], ["VOO", "GLD"])
    assert np.isnan(result.loc["EV-A", "GLD"])
    assert result.loc["EV-A", "VOO"] == pytest.approx(.02)
    assert all(dtype.kind == "f" for dtype in result.dtypes)


@pytest.mark.parametrize("measured", [0.0, -1.0, -1.25, -0.01, 0.25, 2.0])
def test_valid_factor_neutral_or_price_returns_preserved(measured):
    # A factor-neutral residual is not necessarily bounded by the price -100% floor.
    event = _e(measured)
    before = deepcopy(event.response_5d)
    m = build_event_matrix([event], ["GLD", "VOO"])
    assert m.loc["EV-A", "GLD"] == pytest.approx(measured)
    pd.testing.assert_series_equal(event.response_5d, before)


def test_nullable_float_explicit_missing_stays_unknown():
    e = _e(0.0)
    e.response_5d = pd.Series([pd.NA, 0.0], index=["GLD", "VOO"], dtype="Float64")
    m = build_event_matrix([e], ["GLD", "VOO"])
    assert np.isnan(m.loc["EV-A", "GLD"])
    assert m.loc["EV-A", "VOO"] == 0.0


@pytest.mark.parametrize("invalid_label", [True, None, 4, "", "  "])
def test_invalid_response_column_identity_denied(invalid_label):
    e = _e(0.1)
    e.response_5d = pd.Series([0.1, 0.2], index=["GLD", invalid_label])
    with pytest.raises(ValueError, match="response identity"):
        build_event_matrix([e], ["GLD"])


def test_mixed_numeric_string_input_never_becomes_numeric_forecast():
    e = _e(0.0)
    e.response_5d = pd.Series({"GLD": .01, "VOO": "0.02"})
    with pytest.raises(ValueError, match="response measurement"):
        build_event_matrix([e], ["GLD", "VOO"])


def test_legitimate_empty_library_remains_empty_and_typed():
    m = build_event_matrix([], ["GLD", "VOO"])
    assert m.empty and all(dtype.kind == "f" for dtype in m.dtypes)
