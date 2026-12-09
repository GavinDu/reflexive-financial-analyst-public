"""#371: source-exact PCA identifiability and no fabricated latent confidence.

These tests do not attest original first-known market data, economic alpha,
or anything about an installed NautilusTrader/vectorbt engine.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.factors import extract_latent_factors


def clean(n=320, tz="UTC"):
    rng=np.random.default_rng(917)
    idx=pd.bdate_range('2024-01-02', periods=n, tz=tz)
    market=rng.normal(0,.01,n)
    gold=rng.normal(0,.008,n)
    return pd.DataFrame({
        'GLD': market*.2 + gold + rng.normal(0,.002,n),
        'VOO': market*.85 + rng.normal(0,.003,n),
        'TLT': market*(-.35) + rng.normal(0,.004,n),
        'QQQ': market*1.1 + rng.normal(0,.002,n),
    },index=idx)


def test_original_real_pca_contract_valid_multifactor_source():
    panel=clean()
    before=panel.copy(deep=True)
    factors,loadings,expl=extract_latent_factors(panel,3)
    assert factors.shape==(320,3)
    assert loadings.shape==(4,3)
    assert list(factors.columns)==['LF1','LF2','LF3']
    assert list(expl.index)==['LF1','LF2','LF3']
    assert np.isfinite(factors.to_numpy()).all()
    assert np.isfinite(loadings.to_numpy()).all()
    assert np.isfinite(expl.to_numpy()).all()
    np.testing.assert_allclose(factors.std(ddof=0).to_numpy(),np.ones(3),rtol=1e-10)
    assert np.all(np.diff(expl.to_numpy()) <= 1e-12)
    assert 0<expl.sum()<=1.00000001
    pd.testing.assert_frame_equal(panel,before)


def test_completely_flat_returns_cannot_create_nan_factor_confidence():
    idx=clean(10).index
    panel=pd.DataFrame({'GLD':[0.]*10,'VOO':[0.]*10},index=idx)
    with pytest.raises(ValueError, match='variance|identifiable'):
        extract_latent_factors(panel,1)


def test_one_flat_asset_is_not_hidden_by_standardization_zero_fill():
    panel=clean();panel['GLD']=0.0
    with pytest.raises(ValueError,match='variance|identifiable'):
        extract_latent_factors(panel,2)


def test_duplicate_assets_cannot_supply_two_independent_latent_directions():
    panel=clean()[['GLD']].rename(columns={'GLD':'A'})
    panel['B']=panel['A']
    with pytest.raises(ValueError,match='rank|identifiable'):
        extract_latent_factors(panel,2)


def test_near_dependent_assets_refused_at_documented_relative_rank_threshold():
    panel=clean()[['GLD']].rename(columns={'GLD':'A'})
    panel['B']=panel['A']+1e-12*np.sin(np.arange(len(panel)))
    with pytest.raises(ValueError,match='rank|identifiable'):
        extract_latent_factors(panel,2)


def test_one_factor_on_rank_one_source_remains_statistically_identifiable():
    panel=clean()[['GLD']].rename(columns={'GLD':'A'})
    panel['B']=panel['A']
    fac,_loadings,expl=extract_latent_factors(panel,1)
    assert fac.shape==(len(panel),1)
    assert np.isfinite(fac).all().all()
    assert expl.iloc[0]==pytest.approx(1.0,rel=1e-8)


@pytest.mark.parametrize('bad', [0,-1,True,False,1.0,'2',5,None])
def test_no_invalid_or_implicitly_reduced_factor_count(bad):
    with pytest.raises(ValueError,match='factor count|factor request'):
        extract_latent_factors(clean(),bad)


@pytest.mark.parametrize('bad', ['string','boolean','missing','infinite','complex'])
def test_strict_numeric_return_source_no_text_bool_nan_inf_or_complex(bad):
    panel=clean()
    if bad=='string':panel['GLD']=panel['GLD'].astype(str)
    if bad=='boolean':panel['GLD']=panel['GLD']>0
    if bad=='missing':panel.iloc[9,0]=np.nan
    if bad=='infinite':panel.iloc[9,0]=np.inf
    if bad=='complex':panel['GLD']=panel['GLD'].astype(complex)
    with pytest.raises(ValueError,match='typed|finite'):
        extract_latent_factors(panel,2)


@pytest.mark.parametrize('kind', ['short','duplicate','descending','two-bars-same-date','nat','range','duplicate-assets','invalid-asset'])
def test_source_clock_asset_identity_is_strict(kind):
    panel=clean(10)
    if kind=='short':panel=panel.iloc[:2]
    if kind=='duplicate':panel.index=panel.index.insert(0,panel.index[0])[:-1]
    if kind=='descending':panel=panel.iloc[::-1]
    if kind=='two-bars-same-date':
        ix=list(panel.index);ix[1]=ix[0]+pd.Timedelta(hours=2);panel.index=pd.DatetimeIndex(ix)
    if kind=='nat':panel.index=pd.DatetimeIndex([pd.NaT]+list(panel.index[1:]))
    if kind=='range':panel.index=pd.RangeIndex(len(panel))
    if kind=='duplicate-assets':panel.columns=['GLD','GLD','TLT','QQQ']
    if kind=='invalid-asset':panel.columns=['GLD','VOO','TLT','']
    with pytest.raises(ValueError,match='source|session|asset'):
        extract_latent_factors(panel,2)


def test_valid_naive_research_date_grid_remains_compatible_without_pit_claim():
    panel=clean(150,tz=None)
    fac,_,expl=extract_latent_factors(panel,2)
    assert len(fac)==len(panel)
    assert np.isfinite(expl).all()


def test_extreme_large_finite_returns_fail_closed_or_return_finite_outputs():
    panel=clean(12)
    panel.iloc[0,:]=1e308
    panel.iloc[1,:]=-1e308
    try:
        fac,_loads,expl=extract_latent_factors(panel,2)
    except ValueError as exc:
        assert 'finite' in str(exc) or 'identifiable' in str(exc)
    else:
        assert np.isfinite(fac.to_numpy()).all()
        assert np.isfinite(loads.to_numpy()).all()
        assert np.isfinite(expl.to_numpy()).all()


def test_tiny_but_identifiable_returns_are_not_rejected_by_absolute_threshold():
    panel=clean(160)*1e-120
    fac,_loads,expl=extract_latent_factors(panel,2)
    assert np.isfinite(fac).all().all()
    assert expl.sum()>0


def test_no_silent_reduction_when_n_factors_exceeds_source_rank():
    panel=clean(10)
    panel['DUP']=panel['GLD']
    with pytest.raises(ValueError,match='rank|identifiable'):
        extract_latent_factors(panel,5)
