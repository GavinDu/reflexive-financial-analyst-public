"""Guard direct VectorBT order fee identity against scale-dependent tolerances.

Source-exact Python3.13 helper; no installed vectorbt execution is asserted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.vectorbt_order_records import validated_vectorbt_order_records


NATIVE_DTYPE = np.dtype([
    ('id', 'i8'), ('col', 'i8'), ('idx', 'i8'), ('size', 'f8'),
    ('price', 'f8'), ('fees', 'f8'), ('side', 'i8'),
])


def native(*, size=1e14, price=100.0, fees=None):
    row = np.zeros(1, dtype=NATIVE_DTYPE)
    row['id'] = 0
    row['col'] = 0
    row['idx'] = 1
    row['side'] = 0
    row['size'] = size
    row['price'] = price
    expected = size * price * (5 / 10_000)
    row['fees'] = expected if fees is None else fees
    return pd.DataFrame.from_records(row)


def validate(rows, bps=5):
    return validated_vectorbt_order_records(
        rows, n_sessions=3, n_assets=1, expected_cost_bps=bps,
    )


@pytest.mark.parametrize('drift', [1.0, 2.0, 9.0, -1.0, -2.0])
def test_reject_material_fee_drift_masked_by_proportional_tolerance(drift):
    correct = 1e14 * 100.0 * 5 / 10_000
    with pytest.raises(ValueError, match='commission fee rate mismatch'):
        validate(native(fees=correct + drift))


def test_exact_funded_large_notional_commission_passes():
    _, _, _, fee = validate(native())
    assert fee.tolist() == [5e12]


def test_one_float64_ulp_fee_noise_passes():
    fee = 5e12
    _, _, _, modeled_fee = validate(native(fees=fee + np.spacing(fee)))
    assert modeled_fee[0] > fee


def test_zero_bps_with_zero_fee_is_allowed():
    _, _, _, modeled_fee = validate(native(fees=0.0), bps=0)
    assert modeled_fee[0] == 0


def test_zero_bps_cannot_attest_positive_fee():
    with pytest.raises(ValueError, match='commission fee rate mismatch'):
        validate(native(fees=1.0), bps=0)


def test_subcent_model_fee_drift_remains_rejected():
    expected = 1.0 * 100.0 * 5 / 10_000
    with pytest.raises(ValueError, match='commission fee rate mismatch'):
        validate(native(size=1.0, fees=expected + 0.00001))


def test_small_exact_fee_model_passes():
    _, _, _, fee = validate(native(size=1.0))
    assert fee.tolist() == [0.05]


def test_nonzero_cost_rate_rejects_missing_positive_fee():
    with pytest.raises(ValueError, match='commission fee rate mismatch'):
        validate(native(size=1.0, fees=0.0))


def test_source_native_fee_dataframe_stays_immutable():
    rows = native()
    before = rows.copy(deep=True)
    validate(rows)
    pd.testing.assert_frame_equal(rows, before)


def test_multiple_orders_keep_per_order_fee_attestation():
    rows = pd.concat((native(), native()), ignore_index=True)
    rows.loc[1, 'id'] = 1
    rows.loc[1, 'fees'] += 1.0
    with pytest.raises(ValueError, match='commission fee rate mismatch'):
        validate(rows)
