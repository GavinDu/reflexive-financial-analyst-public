"""Validate complete actual joint H5 module's observed-price prefix helper."""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.joint_h5_eligibility import _observed_price_prefix


def panel(vals, *, dtype='int64'):
    days = pd.bdate_range('2026-11-02', periods=len(vals), tz='UTC')
    return pd.DataFrame({'GLD': np.array(vals, dtype=dtype),
                         'SPY': np.array([100 + j for j in range(len(vals))], dtype='int64')},index=days)


@pytest.mark.parametrize('marks,dtype', [
    ([2**53, 2**53+1, 2**53+2, 2**53+3], 'int64'),
    ([2**63-1, 2**63-2, 2**63-3, 2**63-4], 'int64'),
    ([2**64-1, 2**64-2, 2**64-3, 2**64-4], 'uint64'),
])
def test_actual_h5_source_prefix_must_reject_lossy_integer_marks(marks,dtype):
    frame=panel(marks,dtype=dtype)
    original=frame.copy(deep=True)
    with pytest.raises(ValueError,match='integer.*precision|lossy'):
        _observed_price_prefix(frame,3)
    pd.testing.assert_frame_equal(frame,original)


def test_exact_large_integer_marks_remain_valid():
    frame=panel([2**53+2,2**53+4,2**53+6,2**53+8])
    array=_observed_price_prefix(frame,3)
    assert array[:,0].tolist()==[float(2**53+2),float(2**53+4),float(2**53+6),float(2**53+8)]


def test_future_string_does_not_coerce_past_integer_prefix():
    frame=panel([100,101,102,103,104])
    frame['GLD']=frame['GLD'].astype(object)
    frame.iloc[-1,0]='FUTURE BAD TEXT'
    array=_observed_price_prefix(frame,3)
    assert array[:,0].tolist()==[100.,101.,102.,103.]


def test_present_nonnumeric_and_bool_still_denied():
    frame=panel([100,101,102,103]);frame['GLD']=frame['GLD'].astype(object)
    frame.iloc[1,0]='101'
    with pytest.raises(ValueError,match='coercive|nonnumeric'):
        _observed_price_prefix(frame,3)
    frame.iloc[1,0]=True
    with pytest.raises(ValueError,match='coercive|nonnumeric'):
        _observed_price_prefix(frame,3)


def test_price_prefix_only_validates_observations_through_decision():
    frame=panel([100,101,102,2**53+1])
    assert _observed_price_prefix(frame,2).shape==(3,2)
    with pytest.raises(ValueError,match='integer.*precision|lossy'):
        _observed_price_prefix(frame,3)
