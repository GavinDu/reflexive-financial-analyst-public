"""Source integer prices must not silently collapse when sent to float/PCA."""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.source_preflight import validate_mvp_source


def check(frame, assets=None):
    if assets is None:
        assets = ['GLD', 'SPY']
    return validate_mvp_source(frame, assets=assets, focus=('GLD',), n_factors=1)


def panel(values, *, dtype='int64'):
    days = pd.bdate_range('2026-11-02', periods=4, tz='UTC')
    return pd.DataFrame({'GLD': pd.Series(values, dtype=dtype).to_numpy(),
                         'SPY': np.array([100, 101, 102, 103], dtype='int64')}, index=days)


@pytest.mark.parametrize('values,dtype', [
    ([2**53, 2**53+1, 2**53+2, 2**53+3], 'int64'),
    ([2**63-1, 2**63-2, 2**63-3, 2**63-4], 'int64'),
    ([2**64-1, 2**64-2, 2**64-3, 2**64-4], 'uint64'),
])
def test_nonrepresentable_integer_prices_are_rejected_before_float_conversion(values, dtype):
    frame = panel(values, dtype=dtype)
    frame_before = frame.copy(deep=True)
    with pytest.raises(ValueError, match='integer.*precision|lossy'):
        check(frame)
    pd.testing.assert_frame_equal(frame, frame_before)


def test_binary64_exact_integer_boundary_is_still_accepted():
    frame = panel([2**53-2, 2**53-1, 2**53, 2**53-4])
    assert check(frame) == ['GLD', 'SPY']


def test_exactly_representable_integer_above_boundary_is_accepted():
    # Refuse actual precision loss, not every value exceeding 2**53.
    frame = panel([2**53+2, 2**53+4, 2**53+6, 2**53+8])
    assert check(frame) == ['GLD', 'SPY']


def test_unselected_integer_column_is_not_in_model_conversion_budget():
    frame = panel([100, 101, 102, 103])
    frame['EXTRA'] = np.array([2**64-1, 2**64-2, 2**64-3, 2**64-4], dtype='uint64')
    assert check(frame) == ['GLD', 'SPY']


def test_normal_3_return_numeric_int_price_panel_is_accepted():
    assert check(panel([100, 101, 102, 103])) == ['GLD', 'SPY']
