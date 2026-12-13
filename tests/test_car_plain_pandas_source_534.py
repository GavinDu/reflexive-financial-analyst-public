"""#534: Pandas subclasses cannot forge source residuals or typed CAR values."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.event_car import (
    ArithmeticResidualCAR,
    cumulative_arithmetic_event_residual,
)

SCHEMA = "rfa/event-response/arithmetic-residual-car/v1"
TIMES = pd.bdate_range("2026-01-05", periods=8, tz="UTC")


class ForgedFrame(pd.DataFrame):
    @property
    def iloc(self):
        # Underlying SPY is -1.15. Source-session window is deceptively
        # fabricated as +0.10 without changing the original stored values.
        return pd.DataFrame({"SPY": [0.10] * len(self),
                             "QQQ": [0.10] * len(self)}, index=self.index).iloc


class ThrowingFrame(pd.DataFrame):
    @property
    def iloc(self):
        raise AssertionError("untrusted source .iloc may not be invoked")


class ForgedSeries(pd.Series):
    def to_numpy(self, *args, **kwargs):
        return np.array([0.0, 0.0], dtype=object)


class ThrowingSeries(pd.Series):
    def to_numpy(self, *args, **kwargs):
        raise AssertionError("untrusted CAR source .to_numpy must not execute")


def source(frame_type=pd.DataFrame):
    return frame_type({"SPY": [-1.15] + [0.0] * 7,
                       "QQQ": [0.10] * 8}, index=TIMES)


@pytest.mark.parametrize("source_type", [ForgedFrame, ThrowingFrame])
def test_source_frame_subclass_cannot_forge_daily_residuals(source_type):
    frame = source(source_type)
    assert frame.loc[TIMES[0], "SPY"] == -1.15
    with pytest.raises(ValueError, match="plain|source|DataFrame"):
        cumulative_arithmetic_event_residual(frame, TIMES[0])


@pytest.mark.parametrize("source_type", [ForgedSeries, ThrowingSeries])
def test_constructor_series_subclass_cannot_forge_car_values(source_type):
    values = source_type({"SPY": -1.15, "QQQ": 0.10})
    assert values.loc["SPY"] == -1.15
    with pytest.raises(ValueError, match="plain|numeric|asset|Series"):
        ArithmeticResidualCAR(SCHEMA, TIMES[0], TIMES[4], 5, values)


def test_plain_frame_preserves_negative_residual_and_additive_math():
    frame = source()
    original = frame.copy(deep=True)
    out = cumulative_arithmetic_event_residual(frame, TIMES[0])
    assert out.abnormal_return_sum["SPY"] == pytest.approx(-1.15)
    assert out.abnormal_return_sum["QQQ"] == pytest.approx(0.5)
    assert not out.broker_execution_allowed
    pd.testing.assert_frame_equal(frame, original)


def test_plain_series_direct_constructor_preserves_measured_value():
    values = pd.Series({"SPY": -1.15, "QQQ": 0.1}, dtype=float)
    original = values.copy(deep=True)
    out = ArithmeticResidualCAR(SCHEMA, TIMES[0], TIMES[4], 5, values)
    pd.testing.assert_series_equal(original, values)
    assert out.abnormal_return_sum["SPY"] == -1.15
    assert out.mature_all_assets
    assert not out.source_first_known_attested
    assert not out.broker_execution_allowed


def test_partial_original_source_stays_unknown():
    short = source().iloc[:4].copy()
    assert type(short) is pd.DataFrame
    out = cumulative_arithmetic_event_residual(short, TIMES[0])
    assert out.last_observed_session is None
    assert out.abnormal_return_sum.isna().all()
    assert not out.mature_all_assets


def test_missing_asset_does_not_fabricate_zero():
    frame = source()
    frame.loc[TIMES[2], "SPY"] = np.nan
    out = cumulative_arithmetic_event_residual(frame, TIMES[0])
    assert np.isnan(out.abnormal_return_sum["SPY"])
    assert out.abnormal_return_sum["QQQ"] == pytest.approx(0.5)


def test_plain_source_nan_text_boolean_still_not_tradable():
    frame = source()
    frame["SPY"] = frame["SPY"].astype(object)
    frame.loc[TIMES[0], "SPY"] = True
    # Main raises TypeError for a non-numeric cell (newer than this test).
    with pytest.raises(TypeError, match="measured numeric"):
        cumulative_arithmetic_event_residual(frame, TIMES[0])


def test_plain_direct_bad_bool_refused():
    with pytest.raises(TypeError, match="numeric"):
        ArithmeticResidualCAR(SCHEMA, TIMES[0], TIMES[4], 5,
                              pd.Series({"SPY": True}, dtype=object))


def test_existing_clock_guards_preserved():
    with pytest.raises(ValueError, match="horizon"):
        ArithmeticResidualCAR(SCHEMA, TIMES[0], TIMES[0], 5,
                              pd.Series({"SPY": 0.0}))
