"""The first pct_change NaN is not an observed one-session return."""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.source_preflight import validate_mvp_source


def bars(n=4, *, aware=True):
    idx = pd.bdate_range('2026-11-02', periods=n, tz='UTC' if aware else None)
    return pd.DataFrame({'GLD':[100.0+2*i for i in range(n)],
                         'SPY':[200.0+3*i for i in range(n)]}, index=idx)


def check(src):
    return validate_mvp_source(src, assets=['GLD','SPY'], focus=('GLD',), n_factors=1)


@pytest.mark.parametrize('rows',[1,2,3])
def test_too_few_genuinely_observed_returns_fail_before_modeling_structural_zero(rows):
    src=bars(rows)
    with pytest.raises(ValueError,match='three observed one-session returns'):
        check(src)


def test_four_prices_mean_three_actual_nonmissing_one_step_returns():
    src=bars(4)
    original=src.copy(deep=True)
    assert check(src)==['GLD','SPY']
    raw=src.pct_change(fill_method=None)
    assert raw.iloc[0].isna().all()
    assert len(raw.iloc[1:])==3
    assert np.isfinite(raw.iloc[1:].to_numpy(dtype=float)).all()
    pd.testing.assert_frame_equal(src,original)


def test_naive_research_only_marks_keep_three_return_minimum():
    assert check(bars(4,aware=False)) == ['GLD','SPY']
    with pytest.raises(ValueError,match='three observed one-session returns'):
        check(bars(3,aware=False))


def test_duplicate_intraday_source_day_does_not_add_a_return_observation():
    src=bars(4)
    idx=src.index.to_list(); idx[1]=idx[0]+pd.Timedelta(hours=2)
    src.index=pd.DatetimeIndex(idx)
    with pytest.raises(ValueError,match='one observed mark'):
        check(src)


def test_missing_price_still_fails_without_artificial_fill():
    src=bars(4); src.iloc[1,0]=np.nan
    with pytest.raises(ValueError,match='finite positive'):
        check(src)


def test_minimum_source_rows_do_not_pretend_to_identify_latent_factor_rank():
    # Four prices permit a 3-return research panel; the separate PCA gate
    # must still reject flat or rank-deficient returns. The preflight is not alpha.
    src=bars(4)
    src['GLD']=100.0
    assert check(src)==['GLD','SPY']
