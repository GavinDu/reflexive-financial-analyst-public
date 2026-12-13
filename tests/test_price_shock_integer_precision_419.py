"""A standalone price shock detector must not fabricate zero source returns via int->float."""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.price_shock_source import validated_price_shock_returns


def panel(marks, *, dtype='int64'):
    dates=pd.bdate_range('2026-11-02',periods=len(marks),tz='UTC')
    return pd.DataFrame({'GLD':np.array(marks,dtype=dtype),
                         'SPY':np.array([100+i for i in range(len(marks))],dtype='int64')},index=dates)


def validate(frame):
    return validated_price_shock_returns(frame,z_thresh=3.,min_assets=1,merge_days=0)


@pytest.mark.parametrize('marks,dtype',[
    ([2**53,2**53+1,2**53+2,2**53+3],'int64'),
    ([2**63-1,2**63-2,2**63-3,2**63-4],'int64'),
    ([2**64-1,2**64-2,2**64-3,2**64-4],'uint64'),
])
def test_original_source_integer_prices_cannot_collapse_into_flat_returns(marks,dtype):
    frame=panel(marks,dtype=dtype)
    before=frame.copy(deep=True)
    with pytest.raises(ValueError,match='integer.*precision|lossy'):
        validate(frame)
    pd.testing.assert_frame_equal(frame,before)


def test_exact_representable_integers_above_binary64_boundary_remain_accepted():
    frame=panel([2**53+2,2**53+4,2**53+6,2**53+8])
    out=validate(frame)
    assert out.shape==(4,2)
    assert out.iloc[0].isna().all()


def test_normal_price_panel_retains_observed_one_step_returns():
    frame=panel([100,101,102,103]);out=validate(frame)
    assert out['GLD'].iloc[1]==pytest.approx(.01)
    assert out['SPY'].iloc[3]==pytest.approx(1/102)


def test_nonfinite_or_missing_source_marks_still_denied():
    frame=panel([100,101,102,103]).astype(float)
    frame.iloc[1,0]=np.nan
    with pytest.raises(ValueError,match='finite positive'):
        validate(frame)


def test_duplicate_source_day_still_denied():
    frame=panel([100,101,102,103])
    dates=frame.index.to_list();dates[1]=dates[0]+pd.Timedelta(hours=1)
    frame.index=pd.DatetimeIndex(dates)
    with pytest.raises(ValueError,match='one observed source bar'):
        validate(frame)
