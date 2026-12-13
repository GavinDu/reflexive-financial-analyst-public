"""#547: native-modeled nonzero orders cannot silently become zero turnover.

No native vectorbt import: these are exact pinned v1.2.1 order_dt-shaped source
records and the unmodified real downstream validator, not trading receipts.
"""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.vectorbt_order_records import validated_vectorbt_order_records


def native(size=2.0, price=100.0, fee=0.0):
    arr = np.array([(0, 0, 1, size, price, fee, 0)], dtype=[
        ("id", "i8"), ("col", "i8"), ("idx", "i8"),
        ("size", "f8"), ("price", "f8"), ("fees", "f8"),
        ("side", "i8"),
    ])
    return pd.DataFrame.from_records(arr)


def check(record):
    return validated_vectorbt_order_records(record, n_sessions=3, n_assets=2)


SMALLEST = np.nextafter(0.0, 1.0)


@pytest.mark.parametrize("size,price", [
    (SMALLEST, SMALLEST),
    (SMALLEST, 0.5),
    (0.5, SMALLEST),
    (1e-200, 1e-200),
    (1e-308, 1e-308),
    (1e-300, 1e-100),
])
def test_positive_source_order_with_zero_float64_notional_fails_closed(size, price):
    assert size > 0 and price > 0
    with np.errstate(under="ignore"):
        assert np.float64(size) * np.float64(price) == 0.0
    with pytest.raises(ValueError, match="economic receipt invalid"):
        check(native(size=size, price=price))


def test_mixed_order_inventory_denies_zero_notional_subset():
    report = pd.concat([
        native(), native(size=SMALLEST, price=SMALLEST),
    ], ignore_index=True)
    report.loc[1, "id"] = 1
    report.loc[1, "idx"] = 2
    with pytest.raises(ValueError, match="economic receipt invalid"):
        check(report)


def test_positive_tiny_but_representable_notional_remains_permitted():
    report = native(size=SMALLEST, price=1.0)
    _, size, price, fee = check(report)
    assert size[0] * price[0] == SMALLEST
    assert fee.tolist() == [0.0]


def test_representable_fractional_order_notional_remains_permitted():
    _, size, price, _ = check(native(size=1e-200, price=1e-100))
    assert size[0] * price[0] == pytest.approx(1e-300, rel=1e-12)


def test_normal_native_order_and_zero_fee_still_supported():
    record = native(size=2.0, price=100.0, fee=0.0)
    old = record.copy(deep=True)
    idx, size, price, fees = check(record)
    assert idx.tolist() == [1]
    assert (size * price).tolist() == [200.0]
    assert fees.tolist() == [0.0]
    pd.testing.assert_frame_equal(record, old)


def test_overflow_notional_still_rejected():
    with pytest.raises(ValueError, match="economic receipt invalid"):
        check(native(size=1e308, price=1e308))


def test_empty_native_order_report_stays_valid():
    idx, size, price, fees = check(native().iloc[:0].copy())
    assert all(len(v) == 0 for v in (idx, size, price, fees))
