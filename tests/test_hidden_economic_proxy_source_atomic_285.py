"""#285 standalone economic factor return source must never pad missing marks."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.factors import economic_factor_returns


def source():
    idx = pd.bdate_range("2025-01-02", periods=6, tz="UTC")
    return pd.DataFrame({"GLD": [100., 101., 103., 102., 104., 105.],
                         "HYG": [50., 51., 52., 52., 51., 53.],
                         "TLT": [90., 89., 91., 92., 90., 91.]}, index=idx)


def test_valid_gold_rates_credit_factors_are_finite_after_structural_first_missing():
    prices = source()
    original = prices.copy(deep=True)
    result = economic_factor_returns(prices)
    assert result.columns.tolist() == ["rates", "gold", "credit"]
    assert result.iloc[0].isna().all()
    assert np.isfinite(result.iloc[1:].to_numpy(dtype=float)).all()
    assert result.loc[prices.index[1], "gold"] == pytest.approx(.01)
    expected = (51/50 - 1) - (89/90 - 1)
    assert result.loc[prices.index[1], "credit"] == pytest.approx(expected)
    pd.testing.assert_frame_equal(prices, original)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 0., -1.])
def test_invalid_source_price_is_not_padded_or_calculated(bad):
    prices = source()
    prices.iloc[2, 0] = bad
    with pytest.raises(ValueError, match="finite positive economic proxy marks"):
        economic_factor_returns(prices)


@pytest.mark.parametrize("malformed", ["text", "boolean", "object"])
def test_coercive_source_dtype_is_not_an_observation(malformed):
    prices = source()
    if malformed == "text":
        prices["GLD"] = prices["GLD"].astype(str)
    elif malformed == "boolean":
        prices["GLD"] = prices["GLD"] > 0
    else:
        prices["GLD"] = prices["GLD"].astype(object)
    with pytest.raises(ValueError, match="typed numeric economic proxy marks"):
        economic_factor_returns(prices)


@pytest.mark.parametrize("malformed", ["duplicate-date", "reverse", "duplicate-column", "naive-null", "not-frame"])
def test_bad_identity_and_source_clock_refused(malformed):
    prices = source()
    if malformed == "duplicate-date":
        idx = list(prices.index)
        idx[2] = idx[1]
        prices.index = pd.DatetimeIndex(idx)
    elif malformed == "reverse":
        prices = prices.iloc[::-1]
    elif malformed == "duplicate-column":
        prices.columns = ["GLD", "GLD", "TLT"]
    elif malformed == "naive-null":
        prices.index = pd.DatetimeIndex([pd.NaT] + list(prices.index[1:]))
    else:
        prices = {"GLD": [100., 101.]}
    with pytest.raises(ValueError, match="economic proxy source frame"):
        economic_factor_returns(prices)


def test_valid_positive_source_can_still_produce_nonfinite_derived_return():
    prices = source()
    prices.iloc[2, 0] = 1e-320
    with pytest.raises(ValueError, match="nonfinite derived economic returns"):
        economic_factor_returns(prices)


def test_unobserved_proxy_is_not_imputed_as_zero_factor():
    prices = source()[["GLD"]]
    result = economic_factor_returns(prices)
    assert result.columns.tolist() == ["gold"]
    assert result.iloc[0].isna().all()


def test_one_observation_cannot_establish_an_economic_return():
    with pytest.raises(ValueError, match="economic proxy source frame"):
        economic_factor_returns(source().iloc[:1])
