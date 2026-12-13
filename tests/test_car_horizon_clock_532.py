"""#532: a self-declared CAR maturity clock cannot contradict its H1/H5 source span."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.event_car import (
    ArithmeticResidualCAR,
    cumulative_arithmetic_event_residual,
)

SCHEMA = "rfa/event-response/arithmetic-residual-car/v1"
EVENT = pd.Timestamp("2026-01-05T16:00:00+00:00")
LATER = pd.Timestamp("2026-01-06T16:00:00+00:00")
SERIES = pd.Series({"SPY": -1.15, "QQQ": 0.1}, dtype=float)


@pytest.mark.parametrize("last", [LATER, EVENT + pd.Timedelta(microseconds=1),
                                  EVENT + pd.Timedelta(days=9)])
def test_h1_mature_last_cannot_be_later_than_event(last):
    with pytest.raises(ValueError, match="horizon|H1|last observed"):
        ArithmeticResidualCAR(SCHEMA, EVENT, last, 1, SERIES)


def test_h5_mature_last_cannot_equal_event():
    with pytest.raises(ValueError, match="horizon|H5|last observed"):
        ArithmeticResidualCAR(SCHEMA, EVENT, EVENT, 5, SERIES)


def test_h5_mature_last_cannot_be_before_event():
    with pytest.raises(ValueError, match="clock|last observed"):
        ArithmeticResidualCAR(SCHEMA, EVENT, EVENT - pd.Timedelta(seconds=1), 5, SERIES)


def test_h1_real_source_window_matures_at_exact_event():
    src = pd.DataFrame({"SPY": [-1.15, 0.2, 0.0, 0.0, 0.0, 0.0],
                        "QQQ": [0.1] * 6},
                       index=pd.date_range(EVENT, periods=6, freq="B"))
    out = cumulative_arithmetic_event_residual(src, EVENT, horizon_source_sessions=1)
    assert out.event_session == out.last_observed_session == EVENT
    assert out.mature_all_assets
    assert out.abnormal_return_sum["SPY"] == -1.15
    assert not out.broker_execution_allowed


def test_h5_real_source_window_matures_only_after_later_observed_source():
    src = pd.DataFrame({"SPY": [0.1, -0.1, -1.15, 0.0, 0.0, 0.0]},
                       index=pd.date_range(EVENT, periods=6, freq="B"))
    out = cumulative_arithmetic_event_residual(src, EVENT, horizon_source_sessions=5)
    assert out.last_observed_session == src.index[4]
    assert out.last_observed_session > out.event_session
    assert out.abnormal_return_sum["SPY"] == pytest.approx(-1.15)
    assert not out.source_first_known_attested


def test_h5_partial_source_stays_unknown_with_no_last():
    src = pd.DataFrame({"SPY": [0.1, 0.2, 0.3, 0.4]},
                       index=pd.date_range(EVENT, periods=4, freq="B"))
    out = cumulative_arithmetic_event_residual(src, EVENT, horizon_source_sessions=5)
    assert out.last_observed_session is None
    assert np.isnan(out.abnormal_return_sum["SPY"])
    assert not out.mature_all_assets


def test_constructor_keeps_partial_unobserved_without_fabricated_maturity():
    partial = ArithmeticResidualCAR(SCHEMA, EVENT, None, 5,
                                    pd.Series({"SPY": np.nan}, dtype=float))
    assert not partial.mature_all_assets


def test_true_unobserved_source_cannot_be_unconditionally_certified():
    out = ArithmeticResidualCAR(SCHEMA, EVENT, LATER, 5, SERIES)
    # A source clock alone, even when chronologically plausible, is not proof
    # of all five distinct observed rows. This must never claim source truth.
    assert not out.source_first_known_attested
    assert not out.broker_execution_allowed
