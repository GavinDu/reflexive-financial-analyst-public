"""Regression: Nautilus UTC equity-session validation uses nondeprecated pandas APIs."""

from __future__ import annotations

import warnings

import pandas as pd
import pytest

from reflexive.research.nautilus import _validate_inputs


def _source(index: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    close = pd.DataFrame({"SPY": [100.0, 101.0, 102.0]}, index=index)
    targets = pd.DataFrame({"SPY": [0.5]}, index=index[:1])
    return close, targets


def test_weekday_sessions_validate_without_deprecation_warnings():
    index = pd.bdate_range("2026-09-01", periods=3, tz="UTC")
    close, targets = _source(index)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _validate_inputs(close, targets, starting_balance=100_000.0, cost_bps=5.0)


def test_weekend_session_remains_rejected_without_deprecation_warnings():
    index = pd.DatetimeIndex(
        ["2026-09-04", "2026-09-05", "2026-09-07"], tz="UTC"
    )
    close, targets = _source(index)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="weekend bar"):
            _validate_inputs(close, targets, starting_balance=100_000.0, cost_bps=5.0)
