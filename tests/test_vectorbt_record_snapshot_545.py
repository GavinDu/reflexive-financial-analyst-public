"""Pinned vectorbt v1 modeled records must not drift during session/cost validation.

Mutate ONLY the external caller-owned ordinary DataFrame during a genuine
pandas column read, while the real validator (not a fake output) runs.
"""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.vectorbt_order_records import validated_vectorbt_order_records


def native() -> pd.DataFrame:
    dtype = [('id', 'i8'), ('col', 'i8'), ('idx', 'i8'), ('size', 'f8'),
             ('price', 'f8'), ('fees', 'f8'), ('side', 'i8')]
    src = np.zeros(2, dtype=dtype)
    src['id'] = [0, 1]
    src['col'] = [0, 1]
    src['idx'] = [0, 1]
    src['size'] = 2.0
    src['price'] = 100.0
    src['fees'] = 1.0
    src['side'] = [0, 1]
    return pd.DataFrame.from_records(src)


def validate(report):
    return validated_vectorbt_order_records(report, n_sessions=2, n_assets=2)


def after_first_column_read(monkeypatch, initial: pd.DataFrame, mutate):
    caller = initial.copy(deep=True)
    original_get = pd.DataFrame.__getitem__
    did = []

    def genuine_column_read(frame, key):
        if not did:
            did.append((frame is caller, key))
            mutate(caller)
        return original_get(frame, key)

    with monkeypatch.context() as context:
        context.setattr(pd.DataFrame, '__getitem__', genuine_column_read)
        result = validate(caller)
    assert did
    assert did[0][1] == 'id'  # direct validator's first dtype inspection
    return result, caller


@pytest.mark.parametrize('field, bad, repaired', [
    ('price', 0.0, 100.0),
    ('price', float('nan'), 100.0),
    ('fees', -1.0, 1.0),
    ('id', 0, 1),
    ('idx', 9, 1),
    ('side', 2, 1),
])
def test_late_source_repair_must_not_erase_original_invalid_native_record(
        monkeypatch, field, bad, repaired):
    frame = native()
    frame.at[1, field] = bad

    def mutate(external):
        external.at[1, field] = repaired

    with pytest.raises(ValueError, match='identity|economic'):
        after_first_column_read(monkeypatch, frame, mutate)


def test_late_source_corruption_must_not_invalidate_original_valid_report(monkeypatch):
    initial = native()

    def mutate(external):
        external.at[1, 'price'] = 0.0

    (idx, _size, price, fees), caller = after_first_column_read(monkeypatch, initial, mutate)
    assert caller.loc[1, 'price'] == 0.0
    assert idx.tolist() == [0, 1]
    assert price.tolist() == [100.0, 100.0]
    assert fees.tolist() == [1.0, 1.0]


def test_genuine_source_change_before_entry_is_still_seen():
    src = native()
    src.at[1, 'price'] = 0.0
    with pytest.raises(ValueError, match='economic'):
        validate(src)


def test_input_not_mutated_and_returned_arrays_stay_independent():
    src = native()
    before = src.copy(deep=True)
    idx, size, price, fees = validate(src)
    pd.testing.assert_frame_equal(src, before)
    src.at[0, 'price'] = 0.0
    assert price.tolist() == [100.0, 100.0]
    assert idx.tolist() == [0, 1]
    assert size.tolist() == [2.0, 2.0]
    assert fees.tolist() == [1.0, 1.0]


def test_schema_without_exact_native_seven_columns_is_still_denied():
    src = native().drop(columns=['fees'])
    with pytest.raises(ValueError, match='schema invalid'):
        validate(src)


def test_empty_plain_report_requires_no_fictitious_fill():
    idx, size, price, fees = validate(native().iloc[:0].copy())
    assert all(len(v) == 0 for v in (idx, size, price, fees))
