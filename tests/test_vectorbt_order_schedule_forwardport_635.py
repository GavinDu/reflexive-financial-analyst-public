"""Historical #369 native schedule intent must survive the later adapter stack.

Only validates RFA model source intent. Neither live vectorbt nor broker execution.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.vectorbt_order_records import (
    validated_vectorbt_order_records,
    validated_vectorbt_order_schedule,
)

ORDER_DTYPE = np.dtype([
    ('id', 'i8'), ('col', 'i8'), ('idx', 'i8'), ('size', 'f8'),
    ('price', 'f8'), ('fees', 'f8'), ('side', 'i8'),
])


def source():
    ix = pd.date_range('2026-11-16', periods=5, freq='D', tz='UTC')
    close = pd.DataFrame({
        'SPY': [100., 101., 102., 103., 104.],
        'GLD': [200., 201., 202., 203., 204.],
    }, index=ix)
    schedule = pd.DataFrame(np.nan, index=ix, columns=close.columns, dtype='float64')
    schedule.loc[ix[1], 'SPY'] = 0.4
    schedule.loc[ix[1], 'GLD'] = 0.4
    schedule.loc[ix[3], 'SPY'] = 0.0
    schedule.loc[ix[3], 'GLD'] = 0.2
    return close, schedule


def orders(specs, close):
    raw = np.zeros(len(specs), dtype=ORDER_DTYPE)
    for i, (idx, col, side) in enumerate(specs):
        raw['id'][i] = i
        raw['idx'][i] = idx
        raw['col'][i] = col
        raw['side'][i] = side
        raw['size'][i] = 1.0
        raw['price'][i] = float(close.iloc[idx, col])
        raw['fees'][i] = raw['price'][i] * 5 / 10000
    return pd.DataFrame.from_records(raw)


def validate(record, close, schedule, *, source_index=None, assets=None):
    return validated_vectorbt_order_schedule(
        record, schedule,
        source_index=close.index if source_index is None else source_index,
        source_assets=close.columns if assets is None else assets,
        expected_cost_bps=5, observed_close_prices=close,
    )


@pytest.mark.parametrize('cell', [(0,0,0), (2,0,0), (4,1,0), (3,0,0)])
def test_forged_native_fill_on_unscheduled_or_zero_target_rejected(cell):
    close, schedule = source()
    records = orders([cell], close)
    # Native-only schema check wrongly accepts receipts without issued intent.
    assert len(validated_vectorbt_order_records(records, n_sessions=5, n_assets=2,
        observed_close_prices=close, expected_cost_bps=5)[0]) == 1
    with pytest.raises(ValueError, match='unscheduled|source intent|zero target'):
        validate(records, close, schedule)


def test_valid_next_bar_source_and_later_sell_to_zero():
    close, schedule = source()
    rows = orders([(1, 0, 0), (1, 1, 0), (3, 0, 1)], close)
    idx, _size, px, fees = validate(rows, close, schedule)
    assert idx.tolist() == [1, 1, 3]
    assert px.tolist() == [101.0, 201.0, 103.0]
    assert all(f > 0 for f in fees)


def test_empty_native_order_still_validates_schedule():
    close, schedule = source()
    blank = orders([], close)
    result = validate(blank, close, schedule)
    assert all(len(x) == 0 for x in result)
    schedule.iloc[0, 0] = np.inf
    with pytest.raises(ValueError, match='invalid|source intent'):
        validate(blank, close, schedule)


@pytest.mark.parametrize('bad', [0.0, np.nan, np.inf, -np.inf, -0.1, 1.1])
def test_mask_rejects_nonfinite_out_of_range_or_absent_buy(bad):
    close, schedule = source()
    schedule.at[schedule.index[1], 'SPY'] = bad
    rows = orders([(1, 0, 0)], close)
    with pytest.raises(ValueError, match='source intent|invalid|unscheduled|zero target'):
        validate(rows, close, schedule)


@pytest.mark.parametrize('mutate', [
    lambda s: s.iloc[::-1].copy(),
    lambda s: s.rename(columns={'SPY': 'WRONG'}),
    lambda s: s.set_axis(s.index + pd.Timedelta(hours=1)),
])
def test_schedule_exact_source_session_and_assets(mutate):
    close, schedule = source()
    with pytest.raises(ValueError, match='aligned|source|universe'):
        validate(orders([(1,0,0)], close), close, mutate(schedule))


def test_duplicate_utc_session_rejected():
    close, schedule = source()
    source_index = close.index.to_list()
    source_index[1] = source_index[0] + pd.Timedelta(hours=2)
    source_index = pd.DatetimeIndex(source_index)
    shifted = schedule.set_axis(source_index)
    with pytest.raises(ValueError, match='UTC|one source EOD'):
        validate(orders([(1,0,0)], close), close, shifted,
                 source_index=source_index)


def test_no_subclass_coercion_from_schedule():
    close, schedule = source()
    class SpoofSchedule(pd.DataFrame):
        @property
        def _constructor(self):
            return SpoofSchedule
    with pytest.raises(ValueError, match='plain|schedule|source intent'):
        validate(orders([(1,0,0)], close), close, SpoofSchedule(schedule))


def test_schedule_dtype_must_remain_float64():
    close, schedule = source()
    schedule['SPY'] = schedule['SPY'].astype(object)
    with pytest.raises(ValueError, match='float64|source intent'):
        validate(orders([(1,0,0)], close), close, schedule)


def test_canonical_decimal_source_budget_no_tolerance_for_extra_micro_target():
    close, schedule = source()
    schedule.iloc[1] = [1.0, np.nextafter(0., 1.)]
    with pytest.raises(ValueError, match='budget|invalid|source intent'):
        validate(orders([], close), close, schedule)


def test_valid_canonical_decimal_10_90_allocations():
    close, schedule = source()
    schedule.iloc[1] = [0.1, 0.9]
    validate(orders([(1,0,0), (1,1,0)], close), close, schedule)


def test_source_mask_is_not_mutated():
    close, schedule = source()
    original = schedule.copy(deep=True)
    validate(orders([(1,0,0)], close), close, schedule)
    pd.testing.assert_frame_equal(schedule, original)


def test_fee_error_precedes_source_intent_rejection():
    close, schedule = source()
    rows = orders([(0,0,0)], close)
    rows.at[0,'fees'] += 1
    with pytest.raises(ValueError, match='commission fee rate mismatch'):
        validate(rows, close, schedule)


def test_original_strict_source_price_still_enforced():
    close, schedule = source()
    rows = orders([(1,0,0)], close)
    rows.at[0, 'price'] = 95.0
    with pytest.raises(ValueError, match='commission fee rate mismatch|observed source close'):
        validate(rows, close, schedule)


def test_native_column_side_snapshot_survives_late_original_mutation(monkeypatch):
    import reflexive.research.vectorbt_order_records as module
    close, schedule = source()
    frame = orders([(1,0,0)], close)
    original_parser = module.validated_vectorbt_order_records

    def mutate_original_after_validation(private, **kwargs):
        values = original_parser(private, **kwargs)
        frame.at[0, 'col'] = 1
        frame.at[0, 'side'] = 1
        return values

    monkeypatch.setattr(module, 'validated_vectorbt_order_records',
                        mutate_original_after_validation)
    idx, _size, price, _fee = validate(frame, close, schedule)
    assert idx.tolist() == [1]
    assert price.tolist() == [101.0]
    assert frame.at[0, 'col'] == 1  # demonstrate the original was modified


def test_schedule_rejects_untyped_source_asset_id():
    close, schedule = source()
    fake = pd.Index(['SPY', 42])
    with pytest.raises(ValueError, match='source universe'):
        validate(orders([(1,0,0)], close), close, schedule, assets=fake)


@pytest.mark.parametrize('bad_index', [[1, 2, 3], '2026-11-16', object()])
def test_direct_guard_rejects_non_plain_source_index_before_snooping(bad_index):
    close, schedule = source()
    with pytest.raises(ValueError, match='plain source session'):
        validate(orders([(1,0,0)], close), close, schedule,
                 source_index=bad_index)


def test_direct_guard_rejects_non_plain_assets():
    close, schedule = source()
    with pytest.raises(ValueError, match='plain source session'):
        validate(orders([(1,0,0)], close), close, schedule, assets=['SPY','GLD'])


def test_real_valid_sell_to_zero_target_receipt():
    close, schedule = source()
    rows = orders([(1,0,0), (3,0,1)], close)
    idx, *_ = validate(rows, close, schedule)
    assert idx.tolist() == [1,3]


def test_source_close_mismatched_to_schedule_index_fails_closed():
    close, schedule = source()
    changed = close.copy()
    changed.index = close.index + pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match='source intent|aligned'):
        validate(orders([(1,0,0)], changed), changed, schedule)
