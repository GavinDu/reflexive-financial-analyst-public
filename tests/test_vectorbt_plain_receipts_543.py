"""Existing #207: native v1.2.1 order DataFrame subclass spoofing must fail closed."""

import numpy as np
import pandas as pd
import pytest

from reflexive.research.vectorbt_order_records import validated_vectorbt_order_records


def native() -> pd.DataFrame:
    dtype = np.dtype([('id','i8'),('col','i8'),('idx','i8'),('size','f8'),
                      ('price','f8'),('fees','f8'),('side','i8')])
    records = np.zeros(2, dtype=dtype)
    records['id'] = [0, 1]
    records['col'] = [0, 1]
    records['idx'] = [0, 1]
    records['size'] = 2.0
    records['price'] = 100.0
    records['fees'] = 1.0
    records['side'] = [0, 1]
    return pd.DataFrame.from_records(records)


def check(value):
    return validated_vectorbt_order_records(value, n_sessions=2, n_assets=2)


class FakeNative(pd.DataFrame):
    """Caller-owned subclass lies about one exact native field."""
    forged_field = 'price'
    forged_values = None

    def __getitem__(self, key):
        if key == self.forged_field and self.forged_values is not None:
            return pd.Series(self.forged_values, index=self.index, dtype=super().__getitem__(key).dtype)
        return super().__getitem__(key)


class ThrowingNative(pd.DataFrame):
    def __getitem__(self, key):
        raise AssertionError('untrusted DataFrame __getitem__ executed')


@pytest.mark.parametrize('field, original, fake', [
    ('price', [0.0, 0.0], [100.0, 100.0]),
    ('price', [float('nan'), 0.0], [100.0, 100.0]),
    ('fees', [-1.0, -1.0], [1.0, 1.0]),
    ('id', [0, 0], [0, 1]),
    ('idx', [99, 99], [0, 1]),
    ('side', [2, 2], [0, 1]),
])
def test_subclass_cannot_forge_pinned_native_field(field, original, fake):
    original_df = native()
    original_df[field] = np.asarray(original, dtype=original_df[field].dtype)
    source = FakeNative(original_df)
    source.forged_field = field
    source.forged_values = fake
    assert pd.DataFrame(source)[field].tolist() == original_df[field].tolist() or (field == 'price' and np.isnan(original[0]))
    with pytest.raises(ValueError, match='schema|DataFrame'):
        check(source)


def test_subclass_method_must_not_throw_outside_validation():
    source = ThrowingNative(native())
    with pytest.raises(ValueError, match='schema|DataFrame'):
        check(source)


def test_unmodified_genuine_plain_report_is_accepted():
    data = native()
    before = data.copy(deep=True)
    idx, size, price, fees = check(data)
    assert idx.tolist() == [0, 1]
    assert size.tolist() == [2.0, 2.0]
    assert price.tolist() == [100.0, 100.0]
    assert fees.tolist() == [1.0, 1.0]
    pd.testing.assert_frame_equal(data, before)


def test_bad_plain_price_not_rehabilitated():
    source = native()
    source.loc[0, 'price'] = 0.0
    with pytest.raises(ValueError, match='economic receipt'):
        check(source)


def test_empty_exact_native_report_accepted_as_no_observed_orders():
    index, size, price, fees = check(native().iloc[:0].copy())
    assert all(len(item) == 0 for item in (index, size, price, fees))
