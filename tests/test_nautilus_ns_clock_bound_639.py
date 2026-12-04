"""Adversarial clock parser contract for Nautilus v1 modeled receipts.

Isolated original-source function, not a real native engine or broker test.
"""
from datetime import datetime, timezone, timedelta

import pandas as pd
import pytest

from reflexive.research.native_execution_events import _clock


@pytest.mark.parametrize("value", [
    datetime(9999, 12, 31, tzinfo=timezone.utc),
    datetime(1, 1, 1, tzinfo=timezone.utc),
    datetime(2263, 1, 1, tzinfo=timezone.utc),
    datetime(1677, 9, 20, tzinfo=timezone.utc),
    pd.Timestamp("2400-05-05", tz="UTC"),
])
def test_out_of_range_aware_clocks_fail_closed_as_value_error(value):
    with pytest.raises(ValueError, match="invalid modeled trade aware clock"):
        _clock(value, "trade")


@pytest.mark.parametrize("value", [
    datetime(2026, 11, 21, tzinfo=timezone.utc),
    pd.Timestamp("2026-11-21T12:34:56.123456789Z"),
    datetime(2026, 11, 21, 7, 34, 56, tzinfo=timezone(timedelta(hours=-5))),
    pd.Timestamp.max.tz_localize("UTC"),
    pd.Timestamp.min.tz_localize("UTC"),
])
def test_valid_aware_clock_is_exact_epoch_ns(value):
    expected = int(pd.Timestamp(value).tz_convert("UTC").value)
    assert _clock(value, "trade") == expected


def test_equivalent_timezones_yield_identical_epoch_ns():
    utc = datetime(2026, 11, 21, 12, 34, tzinfo=timezone.utc)
    est = datetime(2026, 11, 21, 7, 34, tzinfo=timezone(timedelta(hours=-5)))
    assert _clock(utc, "trade") == _clock(est, "trade")


@pytest.mark.parametrize("value", [
    "2026-11-21T12:34:56Z", 1780000000000000000, 1.0, True,
    datetime(2026, 11, 21), pd.Timestamp("2026-11-21"), pd.NaT,
])
def test_untyped_or_naive_clock_rejected(value):
    with pytest.raises(ValueError, match="invalid modeled trade aware clock"):
        _clock(value, "trade")


def test_nanosecond_precision_preserved():
    t = pd.Timestamp("2026-11-21T12:34:56.000000001Z")
    assert _clock(t, "fill") == _clock(pd.Timestamp("2026-11-21T12:34:56Z"), "fill") + 1


class FakeDatetime(datetime):
    """The direct Python boundary should reject subclass-based datetime wrappers."""


def test_datetime_subclass_rejected_before_clock_methods():
    suspect = FakeDatetime(2026, 11, 21, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="invalid modeled trade aware clock"):
        _clock(suspect, "trade")
