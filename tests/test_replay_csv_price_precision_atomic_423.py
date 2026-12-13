"""Source-CSV decimal numbers cannot silently lose economically material digits."""
from __future__ import annotations

import importlib.util
import sys
from decimal import Decimal
from types import ModuleType

import pytest

source_module = 'reflexive.research.hidden.walkforward'
if source_module not in sys.modules and importlib.util.find_spec(source_module) is None:
    # Import dependency only. The real fitter must not be called from reader tests.
    module = ModuleType(source_module)
    def _no_score(*args, **kwargs):
        raise AssertionError('full factor/KDE scorer not available in source-reader test')
    module.walk_forward_event_score = _no_score
    sys.modules[source_module] = module

from reflexive.research.hidden.walkforward_replay import (
    _observed_utc_prices,
    evaluate_hidden_oos_replay,
)


def source(price: str, other: str = '100') -> bytes:
    return (f'timestamp,GLD,SPY\n2026-11-02T21:00:00Z,{price},{other}\n'
            f'2026-11-03T21:00:00Z,101,201\n').encode()


@pytest.mark.parametrize('number', [
    '9007199254740993',           # first nonrepresentable binary64 integer
    '9223372036854775807',        # int64 max rounded to a different price
    '18446744073709551615',       # uint64 max rounded
    '0.123456789012345678901',    # excessive quoted source price digits
    '1.00000000000000009',       # price changes suppressed by rounding
])
def test_source_csv_numeric_digits_must_survive_float_output(number):
    data = source(number)
    with pytest.raises(ValueError, match='source.*precision|decimal.*loss'):
        _observed_utc_prices(data)
    assert Decimal(number) != Decimal(str(float(number)))


@pytest.mark.parametrize('number', [
    '9007199254740994',          # large but exactly representable integer
    '100.125', '1e-8', '+101.000', '0.1', '18446744073709551616',
])
def test_normal_or_decimal_exact_repr_prices_remain_valid(number):
    frame = _observed_utc_prices(source(number))
    original = Decimal(number)
    if original == original.to_integral_value():
        # float repr may be shortened even when its binary64 value is the
        # *exact* integer (notably powers of two well above 2**53).
        assert int(frame.iloc[0, 0]) == int(original)
    else:
        assert original == Decimal(str(frame.iloc[0, 0]))
    assert frame.index.normalize().is_unique


def test_preserve_original_finite_positive_and_daily_source_gates():
    with pytest.raises(ValueError, match='finite positive'):
        _observed_utc_prices(source('NaN'))
    with pytest.raises(ValueError, match='finite positive'):
        _observed_utc_prices(source('0'))
    day_duplicate = source('100').replace(b'2026-11-03T21:00:00Z', b'2026-11-02T16:00:00Z')
    with pytest.raises(ValueError, match='one observed UTC source bar'):
        _observed_utc_prices(day_duplicate)


def test_replay_parser_refuses_precision_loss_before_any_fitter_side_effect():
    spec = {
        'source_revision_ids': {'prices': 'unattested-local-fixture'},
        'config': {'target': 'GLD', 'horizon': 5, 'step': 1, 'n_factors': 1,
                   'min_events': 1, 'min_assets': 1, 'factor_basis': 'train_frozen'},
        'decision_asof': '2026-11-04T21:00:00Z',
    }
    with pytest.raises(ValueError, match='source.*precision|decimal.*loss'):
        evaluate_hidden_oos_replay(spec, {'prices': source('9007199254740993')})
