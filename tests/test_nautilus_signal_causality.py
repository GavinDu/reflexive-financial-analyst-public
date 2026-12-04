"""P67: strict Nautilus portfolio reads and final-order EOD signal causality.

All tests run without importing the optional native engine.
"""
from __future__ import annotations

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from reflexive.research.nautilus import (
    _native_position, _validate_native_fill_signal_coverage,
)


class Book:
    def __init__(self, value=None, *, fail=False):
        self.value = value
        self.fail = fail

    def net_position(self, instrument_id):
        if self.fail:
            raise RuntimeError("native account offline")
        return self.value


@pytest.mark.parametrize("value", [0, 1, 12.5, Decimal("0"),
                                     Decimal("3.25"), np.float64(2)])
def test_valid_native_position_is_read_exactly(value):
    assert _native_position(Book(value), "SPY.SIM") == float(value)


@pytest.mark.parametrize("value", [None, True, False, "0", [],
                                     float("nan"), float("inf"),
                                     Decimal("-Infinity")])
def test_missing_untyped_or_nonfinite_positions_must_not_be_zeroed(value):
    with pytest.raises((ValueError, TypeError), match="position"):
        _native_position(Book(value), "SPY.SIM")


def test_native_position_api_error_must_not_authorize_new_buy():
    with pytest.raises(RuntimeError, match="position unavailable"):
        _native_position(Book(fail=True), "SPY.SIM")


def fixture():
    idx = pd.bdate_range("2026-09-01", periods=7, tz="UTC")
    close = pd.DataFrame({"SPY": [100.] * len(idx),
                          "GLD": [200.] * len(idx)}, index=idx)
    weights = pd.DataFrame({"SPY": [.5, .6],
                            "GLD": [.4, .3]},
                           index=idx[[0, 3]])
    return idx, close, weights


def order(ts, ticker):
    return {"ts_last": int(ts.value), "instrument_id": ticker + ".SIM"}


def test_native_causal_coverage_accepts_delayed_valid_fills_and_two_folds():
    idx, close, targets = fixture()
    fills = pd.DataFrame([order(idx[1], "SPY"), order(idx[2], "GLD"),
                          order(idx[4], "SPY"), order(idx[6], "GLD")])
    assert _validate_native_fill_signal_coverage(fills, close, targets) == 4
    assert _validate_native_fill_signal_coverage(None, close, targets) == 0


@pytest.mark.parametrize("events,pattern", [
    ([("SPY", 0)], "before actionable"),
    ([("SPY", 1), ("SPY", 2)], "excess per-symbol"),
    ([("SPY", 1), ("GLD", 2), ("SPY", 3)], "excess per-symbol"),
    ([("BTC", 2)], "no issued instrument"),
    ([("SPY", 0), ("SPY", 4)], "before actionable"),
])
def test_native_causal_coverage_rejects_early_duplicate_and_orphan_fills(
        events, pattern):
    idx, close, targets = fixture()
    report = pd.DataFrame([order(idx[i], ticker) for ticker, i in events])
    with pytest.raises(ValueError, match=pattern):
        _validate_native_fill_signal_coverage(report, close, targets)


def test_causality_is_checked_chronologically_not_in_report_row_order():
    idx, close, targets = fixture()
    # The second target is issued at index[3]; the extra index[2] fill
    # cannot borrow order capacity from a future fold.
    # Rows are deliberately reversed: both fills occur before the second
    # instruction becomes actionable at idx[4].
    report = pd.DataFrame([order(idx[2], "SPY"),
                           order(idx[1], "SPY")])
    with pytest.raises(ValueError, match="excess per-symbol"):
        _validate_native_fill_signal_coverage(report, close, targets)


@pytest.mark.parametrize("bad", [float(1.7e18), "1800000000000000000",
                                     True, pd.Timestamp("2026-09-02")])
def test_ambiguous_or_lossy_native_fill_timestamps_fail_closed(bad):
    idx, close, targets = fixture()
    report = pd.DataFrame([{"ts_last": bad, "instrument_id": "SPY.SIM"}])
    with pytest.raises((ValueError, TypeError), match="(exact UTC nanoseconds|aware UTC clock)"):
        _validate_native_fill_signal_coverage(report, close, targets)


def test_first_target_at_last_close_never_mints_actionable_coverage():
    idx, close, targets = fixture()
    weights = targets.iloc[-1:].copy()
    weights.index = idx[-1:]
    report = pd.DataFrame([order(idx[-1], "SPY")])
    with pytest.raises(ValueError, match="before actionable"):
        _validate_native_fill_signal_coverage(report, close, weights)


def test_real_native_report_timezone_aware_timestamps_are_lossless():
    idx, close, targets = fixture()
    order_at = pd.Timestamp(idx[1]).tz_convert("America/New_York")
    report = pd.DataFrame([{"ts_last": order_at,
                            "instrument_id": "SPY.SIM"}])
    assert _validate_native_fill_signal_coverage(report, close, targets) == 1


def test_nan_timestamp_or_mixed_invalid_types_rejected():
    idx, close, targets = fixture()
    for bad in (pd.NaT, float("nan"), np.datetime64("NaT", "ns")):
        report = pd.DataFrame([
            {"ts_last": bad, "instrument_id": "SPY.SIM"}])
        # An invalid *type* raises TypeError; invalid but typed clocks
        # may raise ValueError. Either must fail closed.
        with pytest.raises((ValueError, TypeError), match="exact UTC nanoseconds"):
            _validate_native_fill_signal_coverage(report, close, targets)
