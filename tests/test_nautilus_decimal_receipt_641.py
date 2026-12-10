"""Reject forged and unbounded Nautilus modeled quantity/price receipts."""
from decimal import Decimal

import numpy as np
import pytest

from reflexive.research.native_execution_events import _decimal


class MaskedStr(str):
    def __str__(self):
        return '1.0'


class MaskedInt(int):
    def __str__(self):
        return '1.0'


class MaskedDecimal(Decimal):
    def __str__(self):
        return '1.0'


class MaskedNpFloat(np.float64):
    def __str__(self):
        return '1.0'


class LengthSpoofStr(str):
    def __len__(self):
        return 1

    def __str__(self):
        return '1.' + '0' * 5000


@pytest.mark.parametrize('forged', [
    MaskedStr('bogus'), MaskedInt(-5), MaskedDecimal('-7'),
    MaskedNpFloat(-10), LengthSpoofStr('bogus'),
    Decimal('1.' + '0' * 100),
])
def test_forged_or_overlong_receipt_value_must_fail_closed(forged):
    with pytest.raises(ValueError, match='invalid modeled qty decimal'):
        _decimal(forged, 'qty')


@pytest.mark.parametrize('valid', [
    '0.12345678', '1e-32', '1e32', 1, 4.0,
    Decimal('1.25000000'), Decimal('1e32'),
    np.int8(1), np.int16(2), np.int32(3), np.int64(4),
    np.uint8(5), np.uint16(6), np.uint32(7), np.uint64(8),
    np.float16(0.5), np.float32(0.75), np.float64(1.25),
    np.longdouble('1.0000000000001'),
])
def test_ordinary_positive_report_numbers_remain_supported(valid):
    result = _decimal(valid, 'qty')
    assert result == Decimal(str(valid))


@pytest.mark.parametrize('bad', [
    0, -1, -0.1, '0', '-5', 'Infinity', 'NaN',
    '1e33', '1e-33', 'x', True, np.bool_(True),
    object(), None, '1' * 100,
])
def test_existing_nonpositive_nonfinite_and_malformed_policy_unchanged(bad):
    with pytest.raises(ValueError, match='invalid modeled qty decimal'):
        _decimal(bad, 'qty')
