"""#549: cost_bps-bound vectorbt v1 native order fees must reconcile to notional.

These source-shaped pandas fixtures exercise the *real* receipt validator,
without pretending native vectorbt or original exchange fills were observed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.vectorbt_order_records import validated_vectorbt_order_records


def native(*, size=2.0, price=100.0, fee=0.10, n=1):
    data = np.zeros(n, dtype=[
        ('id', 'i8'), ('col', 'i8'), ('idx', 'i8'),
        ('size', 'f8'), ('price', 'f8'), ('fees', 'f8'), ('side', 'i8'),
    ])
    data['id'] = np.arange(n)
    data['col'] = np.arange(n) % 2
    data['idx'] = np.arange(n) % 3
    data['size'] = size
    data['price'] = price
    data['fees'] = fee
    data['side'] = np.arange(n) % 2
    return pd.DataFrame.from_records(data)


def check(frame, *, bps=5.0):
    return validated_vectorbt_order_records(
        frame, n_sessions=3, n_assets=2, expected_cost_bps=bps)


@pytest.mark.parametrize('fee', [0.0, 0.001, 0.099, 0.11, 1.0, 100.0])
def test_forged_low_or_high_native_fee_is_rejected(fee):
    src = native(fee=fee)
    with pytest.raises(ValueError, match='fee.*rate|commission.*mismatch'):
        check(src)


def test_real_original_unbound_validator_accepts_forged_zero_fee():
    # Pure original legacy direct validation remains supported until the
    # actual adapter supplies its known configured cost_bps explicitly.
    idx, size, price, fee = validated_vectorbt_order_records(
        native(fee=0.0), n_sessions=3, n_assets=2)
    assert idx.tolist() == [0]
    assert (size * price).tolist() == [200.0]
    assert fee.tolist() == [0.0]


def test_valid_percentage_fee_is_accepted_and_does_not_mutate_source():
    frame = native(n=2)
    original = frame.copy(deep=True)
    idx, size, price, fee = check(frame)
    assert idx.tolist() == [0, 1]
    assert (size * price).tolist() == [200.0, 200.0]
    assert fee.tolist() == [0.10, 0.10]
    pd.testing.assert_frame_equal(frame, original)


def test_zero_cost_policy_requires_zero_native_commissions():
    assert check(native(fee=0.0), bps=0.0)[3].tolist() == [0.0]
    with pytest.raises(ValueError, match='fee.*rate|commission.*mismatch'):
        check(native(fee=0.01), bps=0.0)


@pytest.mark.parametrize('bad', [-0.1, 1000.01, True, None, '5', np.float64(5), float('nan'), float('inf')])
def test_invalid_fee_rate_cannot_be_coerced(bad):
    with pytest.raises(ValueError, match='cost.*bps|fee.*rate'):
        check(native(), bps=bad)


def test_correct_fee_ratio_through_near_roundoff():
    result = check(native(fee=0.10000000000000003))
    assert result[3].tolist() == pytest.approx([0.10000000000000003])


def test_zero_native_orders_remain_valid_for_any_valid_policy():
    for bps in (0.0, 5.0, 1000.0):
        vals = check(native(n=0), bps=bps)
        assert all(len(x) == 0 for x in vals)


def test_valid_very_small_finite_fee_and_notional_are_accepted():
    out = check(native(size=1e-100, price=1e-100, fee=5e-204))
    assert out[3][0] == pytest.approx(5e-204, rel=1e-12)


def test_nonzero_rate_underflowing_expected_commission_is_inconclusive():
    # A strictly positive float64 notional survives the #547 guard, but a
    # positive fee rate cannot be represented as a nonzero float64 fee.
    smallest = np.nextafter(0., 1.)
    with pytest.raises(ValueError, match='fee.*rate|commission.*mismatch|underflow'):
        check(native(size=smallest, price=1.0, fee=0.0))


def test_report_with_one_mispriced_fee_cannot_pass_as_two_orders():
    frame = native(n=2)
    frame.loc[1, 'fees'] = 0.0
    with pytest.raises(ValueError, match='fee.*rate|commission.*mismatch'):
        check(frame)


def test_unchanged_pinned_receipt_type_validation_still_applies():
    frame = native()
    frame.at[0, 'idx'] = 7
    with pytest.raises(ValueError, match='session'):
        check(frame)
