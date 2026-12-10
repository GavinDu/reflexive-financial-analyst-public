"""Upstream vectorbt v1.2.1 full Portfolio.orders must have IDs 0..n-1.

This is a standalone pinned order-record contract; native vectorbt is absent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.vectorbt_order_records import validated_vectorbt_order_records

NATIVE_DTYPE = np.dtype([
    ('id','i8'), ('col','i8'), ('idx','i8'), ('size','f8'),
    ('price','f8'), ('fees','f8'), ('side','i8'),
])
DATES = pd.date_range('2026-11-16', periods=5, freq='D', tz='UTC')
PRICES = pd.DataFrame({'SPY': [100., 100., 100., 100., 100.]}, index=DATES)


def rows(ids, *, sessions=None):
    if sessions is None:
        sessions = [1 + k % 3 for k in range(len(ids))]
    data = np.zeros(len(ids), dtype=NATIVE_DTYPE)
    data['id'] = ids
    data['idx'] = sessions
    data['size'] = 1.0
    data['price'] = 100.0
    data['fees'] = 0.05
    return pd.DataFrame.from_records(data)


def validated(frame, *, observed=True):
    return validated_vectorbt_order_records(
        frame, n_sessions=5, n_assets=1, expected_cost_bps=5,
        observed_close_prices=PRICES if observed else None,
    )


@pytest.mark.parametrize('ids', [
    [1], [2], [10], [0, 2], [1, 2], [0, 1, 3],
    [0, 10, 11], [0, 1, 2, 5], [0, np.iinfo(np.int64).max],
])
def test_missing_or_out_of_origin_native_id_must_fail(ids):
    with pytest.raises(ValueError, match='native order.*id|identity|sequence'):
        validated(rows(ids))


def test_complete_order_ids_preserve_identity():
    idx, _size, _price, fee = validated(rows([0,1,2]))
    assert idx.tolist() == [1, 2, 3]
    assert fee.tolist() == [0.05, 0.05, 0.05]


def test_complete_shuffled_order_rows_are_still_accepted():
    idx, _size, _price, _fee = validated(rows([2,0,1], sessions=[3,1,2]))
    assert idx.tolist() == [3, 1, 2]


def test_empty_valid_native_records_remain_accepted():
    idx, size, price, fee = validated(rows([]))
    assert all(len(a) == 0 for a in (idx, size, price, fee))


def test_bad_original_side_still_fails():
    frame = rows([0])
    frame['side'] = np.array([2], dtype=np.int64)
    with pytest.raises(ValueError, match='identity, asset, session or side'):
        validated(frame)


def test_nonmutating_receipt():
    frame = rows([0,1])
    prior = frame.copy(deep=True)
    validated(frame)
    pd.testing.assert_frame_equal(frame, prior)


def test_id_domain_is_exact_regardless_of_fee_policy():
    with pytest.raises(ValueError, match='native order.*id|identity|sequence'):
        validated_vectorbt_order_records(rows([0, 2]), n_sessions=5, n_assets=1)
