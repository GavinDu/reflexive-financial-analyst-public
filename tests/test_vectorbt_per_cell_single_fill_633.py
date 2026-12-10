"""RFA VectorBT v1.2.1 from_orders emits at most one fill per cell.

Source-exact standalone native-order validator tests: no installed vectorbt
or original full checkout is claimed. Test the actual public callable.
"""

import numpy as np
import pandas as pd
import pytest

from reflexive.research.vectorbt_order_records import validated_vectorbt_order_records

SCHEMA = np.dtype([
    ('id', 'i8'), ('col', 'i8'), ('idx', 'i8'), ('size', 'f8'),
    ('price', 'f8'), ('fees', 'f8'), ('side', 'i8'),
])
DATES = pd.date_range('2026-11-16', periods=5, freq='D', tz='UTC')
MARKS = pd.DataFrame({'SPY': [100.0] * 5, 'QQQ': [200.0] * 5}, index=DATES)


def source_rows(instructions):
    """Array fields: source session, asset column, side (0 buy / 1 sell)."""
    array = np.zeros(len(instructions), dtype=SCHEMA)
    for i, (session, asset, side) in enumerate(instructions):
        array[i]['id'] = i
        array[i]['idx'] = session
        array[i]['col'] = asset
        array[i]['side'] = side
        array[i]['size'] = 1.0
        array[i]['price'] = float(MARKS.iloc[session, asset])
        array[i]['fees'] = array[i]['price'] * 0.0005
    return pd.DataFrame.from_records(array)


def inspect(frame, *, with_source=True, bps=5):
    kwargs = {'n_sessions': 5, 'n_assets': 2,
              'expected_cost_bps': bps}
    if with_source:
        kwargs['observed_close_prices'] = MARKS
    return validated_vectorbt_order_records(frame, **kwargs)


@pytest.mark.parametrize('instructions', [
    [(1, 0, 0), (1, 0, 1)],
    [(1, 0, 0), (1, 0, 0)],
    [(2, 1, 1), (2, 1, 0)],
    [(1, 0, 0), (2, 1, 0), (1, 0, 1)],
    [(1, 0, 0), (1, 1, 0), (1, 1, 1)],
    [(2, 1, 0), (2, 1, 0), (3, 0, 1)],
    [(4, 0, 0), (4, 0, 1)],
    [(0, 1, 0), (0, 1, 1)],
])
def test_duplicate_source_session_asset_cannot_be_native_from_orders(instructions):
    with pytest.raises(ValueError, match='duplicate.*session.*asset|source.*cell'):
        inspect(source_rows(instructions))


def test_duplicate_cell_cannot_pass_without_observed_source_prices():
    with pytest.raises(ValueError, match='duplicate.*session.*asset|source.*cell'):
        inspect(source_rows([(1, 0, 0), (1, 0, 1)]), with_source=False)


def test_duplicate_cell_cannot_pass_if_record_rows_reordered():
    frame = source_rows([(1, 0, 0), (1, 1, 0), (1, 0, 1)]).iloc[[2, 0, 1]]
    with pytest.raises(ValueError, match='duplicate.*session.*asset|source.*cell'):
        inspect(frame)


@pytest.mark.parametrize('instructions', [
    [(1, 0, 0), (1, 1, 0)],
    [(1, 0, 0), (2, 0, 1)],
    [(1, 0, 0), (2, 1, 1), (3, 0, 1), (4, 1, 0)],
    [(0, 0, 0), (1, 0, 1)],
    [],
])
def test_distinct_asset_or_session_cells_remain_valid(instructions):
    result = inspect(source_rows(instructions))
    assert len(result[0]) == len(instructions)


def test_valid_shuffled_native_records_preserve_returned_input_order():
    rows = source_rows([(1, 0, 0), (1, 1, 0), (2, 0, 1)])
    shuffled = rows.iloc[[2, 0, 1]]
    idx, _size, price, _fees = inspect(shuffled)
    assert idx.tolist() == [2, 1, 1]
    assert price.tolist() == [100.0, 100.0, 200.0]


def test_no_caller_mutation_for_accepted_unique_source_cells():
    frame = source_rows([(1, 0, 0), (1, 1, 0), (2, 0, 1)])
    before = frame.copy(deep=True)
    inspect(frame)
    pd.testing.assert_frame_equal(frame, before)


def test_existing_fee_contract_still_rejects_poisoned_receipt():
    frame = source_rows([(1, 0, 0), (1, 1, 0)])
    frame.loc[1, 'fees'] += 1.0
    with pytest.raises(ValueError, match='commission fee rate mismatch'):
        inspect(frame)


def test_ordinary_sequential_native_order_id_requirement_unchanged():
    frame = source_rows([(1, 0, 0), (2, 0, 1)])
    frame.loc[1, 'id'] = 3
    with pytest.raises(ValueError, match='identity, asset, session or side'):
        inspect(frame)
