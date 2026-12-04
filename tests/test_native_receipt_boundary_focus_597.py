"""Adversarial direct native-order, source-clock and float64 binding tests."""

import numpy as np
import pandas as pd
import pytest

from reflexive.research.vectorbt_order_records import (
    validated_vectorbt_order_records as validate,
)


ORDER_DTYPE = np.dtype([
    ("id", "i8"),
    ("col", "i8"),
    ("idx", "i8"),
    ("size", "f8"),
    ("price", "f8"),
    ("fees", "f8"),
    ("side", "i8"),
])


def receipt(price=101.0, fees=0.0505):
    rows = np.zeros(1, dtype=ORDER_DTYPE)
    rows["id"] = 0
    rows["col"] = 0
    rows["idx"] = 1
    rows["size"] = 1.0
    rows["price"] = price
    rows["fees"] = fees
    rows["side"] = 0
    return pd.DataFrame.from_records(rows)


def source(closes=(100.0, 101.0, 102.0), zone="UTC", dtype=None):
    idx = pd.date_range("2026-01-05 21:00", periods=3, freq="B")
    if zone is not None:
        idx = idx.tz_localize(zone)
    marks = pd.Series(closes, index=idx, dtype=dtype)
    return pd.DataFrame({"SPY": marks}, index=idx)


@pytest.mark.parametrize("huge", [10**400, -(10**400)])
def test_huge_integer_bps_fail_with_controlled_error(huge):
    with pytest.raises(ValueError, match="cost bps policy"):
        validate(receipt(), n_sessions=3, n_assets=1, expected_cost_bps=huge)


def test_naive_original_market_source_clock_rejected():
    with pytest.raises(ValueError, match="source close panel invalid"):
        validate(
            receipt(), n_sessions=3, n_assets=1,
            observed_close_prices=source(zone=None),
        )


@pytest.mark.parametrize("original,dtype", [
    (2**53 + 1, np.int64),
    (2**64 - 1, np.uint64),
])
def test_lossy_original_integer_prices_rejected_before_matching(original, dtype):
    marks = source((100, original, 102), dtype=dtype)
    modeled = float(original)
    forged = receipt(price=modeled, fees=modeled * 5 / 10_000)
    with pytest.raises(ValueError, match="source close panel invalid|lossless"):
        validate(
            forged, n_sessions=3, n_assets=1,
            observed_close_prices=marks, expected_cost_bps=5,
        )


@pytest.mark.parametrize("original,dtype", [
    (2**53, np.int64),
    (2**63, np.uint64),
])
def test_exactly_representable_integer_marks_are_retained(original, dtype):
    marks = source((100, original, 102), dtype=dtype)
    modeled = float(original)
    orders = receipt(price=modeled, fees=modeled * 5 / 10_000)
    idx, _, price, _ = validate(
        orders, n_sessions=3, n_assets=1,
        observed_close_prices=marks, expected_cost_bps=5,
    )
    assert idx.tolist() == [1]
    assert price.tolist() == [modeled]


def test_valid_fractional_float_source_is_not_reinterpreted_as_equity_tick():
    marks = source((100.001, 101.001, 102.001))
    orders = receipt(price=101.001, fees=101.001 * 5 / 10_000)
    idx, _, price, _ = validate(
        orders, n_sessions=3, n_assets=1,
        observed_close_prices=marks, expected_cost_bps=5,
    )
    assert idx.tolist() == [1]
    assert price.tolist() == [101.001]


def test_valid_native_receipts_leave_caller_source_unmodified():
    prices = source()
    orders = receipt()
    before_prices = prices.copy(deep=True)
    before_orders = orders.copy(deep=True)
    idx, size, _, fee = validate(
        orders, n_sessions=3, n_assets=1,
        observed_close_prices=prices, expected_cost_bps=5,
    )
    assert idx.tolist() == [1]
    assert size.tolist() == [1.0]
    assert fee.tolist() == pytest.approx([0.0505])
    pd.testing.assert_frame_equal(before_prices, prices)
    pd.testing.assert_frame_equal(before_orders, orders)
