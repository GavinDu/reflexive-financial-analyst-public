"""P68: actual pinned Nautilus order-init clock vs source EOD decision.

Pure tests validate the simulated chronology without native installation.
"""

from __future__ import annotations

import pandas as pd
import pytest

from reflexive.research.nautilus import _validate_native_order_initiation_clock


def frames():
    idx = pd.bdate_range("2026-09-01", periods=7, tz="UTC")
    prices = pd.DataFrame({"SPY": [100.0] * 7, "GLD": [130.0] * 7}, index=idx)
    targets = pd.DataFrame({"SPY": [0.5, 0.3], "GLD": [0.3, 0.5]}, index=idx[[0, 3]])
    return idx, prices, targets


def native_order(init, last, asset="SPY"):
    return {
        "instrument_id": asset + ".SIM",
        "ts_init": pd.Timestamp(init).tz_convert("UTC"),
        "ts_last": pd.Timestamp(last).tz_convert("UTC"),
    }


def test_native_initiation_clock_accepts_next_bar_and_delayed_fill():
    idx, prices, signals = frames()
    final = pd.DataFrame(
        [
            native_order(idx[1], idx[2]),
            native_order(idx[4], idx[5]),
            native_order(idx[1], idx[1], "GLD"),
        ]
    )
    assert _validate_native_order_initiation_clock(final, prices, signals) == 3
    assert _validate_native_order_initiation_clock(None, prices, signals) == 0


@pytest.mark.parametrize(
    "case,pattern",
    [
        ("on_signal_day", "without prior eligible signal"),
        ("two_days_late_initiation", "without prior eligible signal"),
        ("created_before_first_signal", "without prior eligible signal"),
        ("created_on_last_signal_no_future_bar", "without prior eligible signal"),
        ("fill_before_created", "preceded modeled order"),
        ("duplicate_same_signal", "repeated native order"),
        ("unknown_instrument", "no issued target"),
    ],
)
def test_native_initiation_clock_rejects_false_causality(case, pattern):
    idx, prices, signals = frames()
    orders = [native_order(idx[1], idx[4])]
    if case == "on_signal_day":
        orders[0] = native_order(idx[0], idx[5])
    elif case == "two_days_late_initiation":
        orders[0] = native_order(idx[2], idx[4])
    elif case == "created_before_first_signal":
        orders[0] = native_order(idx[0], idx[2])
    elif case == "created_on_last_signal_no_future_bar":
        last_only = signals.iloc[[-1]].copy()
        last_only.index = idx[[-1]]
        signals = last_only
        orders[0] = native_order(idx[6], idx[6])
    elif case == "fill_before_created":
        orders[0] = native_order(idx[4], idx[2])
    elif case == "duplicate_same_signal":
        orders.append(native_order(idx[1], idx[2]))
    elif case == "unknown_instrument":
        orders[0] = native_order(idx[1], idx[2], "BTC")
    with pytest.raises(ValueError, match=pattern):
        _validate_native_order_initiation_clock(pd.DataFrame(orders), prices, signals)


@pytest.mark.parametrize(
    "value",
    [
        pd.Timestamp("2026-09-02"),
        1.8e18,
        "2026-09-02",
        True,
        pd.NaT,
    ],
)
def test_native_order_init_rejects_untyped_or_naive_clock(value):
    idx, prices, signals = frames()
    # Construct the malformed evidence directly. Pandas 3.x/4.x refuses
    # assigning a naive datetime to an existing tz-aware datetime column
    # before the validator is ever invoked.
    orders = pd.DataFrame(
        [
            {
                **native_order(idx[1], idx[2]),
                "ts_init": value,
            }
        ]
    )
    with pytest.raises(
        (TypeError, ValueError), match="(exact UTC nanoseconds|aware UTC clock)"
    ):
        _validate_native_order_initiation_clock(orders, prices, signals)


def test_delayed_final_fill_cannot_hide_illegal_early_order_creation():
    idx, prices, signals = frames()
    # A valid target on idx[3] could superficially justify a final fill on
    # idx[5], but an order created at idx[2] predates that target.
    earlier = pd.DataFrame([native_order(idx[2], idx[5])])
    with pytest.raises(ValueError, match="without prior eligible signal"):
        _validate_native_order_initiation_clock(earlier, prices, signals)
