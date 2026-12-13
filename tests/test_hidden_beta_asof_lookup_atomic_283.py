"""#283 beta as-of queries cannot reach beyond observed source end or partial fits."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.factors import beta_at, estimate_betas


def samples():
    rng = np.random.default_rng(283)
    dates = pd.bdate_range("2025-02-03", periods=90, tz="UTC")
    f = pd.DataFrame({"LF1": rng.normal(size=90)}, index=dates)
    r = pd.DataFrame({"GLD": .03 * f.LF1.to_numpy() + rng.normal(0, .001, 90)}, index=dates)
    return estimate_betas(r, f, window=20, step=1, min_periods=10, max_age_sessions=2)


def test_future_query_beyond_last_source_bar_must_not_reuse_beta():
    beta = samples()
    end = beta["GLD"].index[-1]
    assert beta_at(beta, "GLD", end) is not None
    assert beta_at(beta, "GLD", end + pd.Timedelta(nanoseconds=1)) is None
    assert beta_at(beta, "GLD", end + pd.Timedelta(days=3650)) is None


def test_before_first_source_bar_cannot_create_beta():
    beta = samples()
    start = beta["GLD"].index[0]
    assert beta_at(beta, "GLD", start - pd.Timedelta(seconds=1)) is None


def test_time_zone_equivalent_valid_query_is_allowed_within_known_source_span():
    beta = samples()
    date = beta["GLD"].index[-1].tz_convert("America/New_York")
    assert beta_at(beta, "GLD", date) is not None


def test_unknown_asset_is_not_an_exposure():
    beta = samples()
    end = beta["GLD"].index[-1]
    assert beta_at(beta, "MISSING", end) is None


def test_partial_factor_vector_must_not_be_reported_as_complete_exposure():
    idx = pd.bdate_range("2025-02-03", periods=3, tz="UTC")
    partial = {"GLD": pd.DataFrame({"LF1": [np.nan, .1, .2],
                                     "LF2": [np.nan, .4, np.nan]}, index=idx)}
    assert beta_at(partial, "GLD", idx[1]) is not None
    assert beta_at(partial, "GLD", idx[2]) is None


@pytest.mark.parametrize("bad", ["2025-03-05", None, True, pd.NaT, pd.Timestamp("2025-03-05")])
def test_non_timestamp_or_naive_asof_cannot_query_aware_source(bad):
    beta = samples()
    with pytest.raises(ValueError, match="aware matching source clock"):
        beta_at(beta, "GLD", bad)


def test_nonfinite_observed_beta_is_invalid_not_a_missing_value():
    beta = samples()
    end = beta["GLD"].index[-1]
    beta["GLD"].loc[end, "LF1"] = np.inf
    with pytest.raises(ValueError, match="finite beta"):
        beta_at(beta, "GLD", end)


def test_naive_synthetic_source_can_be_queried_with_naive_timestamp():
    idx = pd.bdate_range("2025-01-02", periods=3)
    beta = {"GLD": pd.DataFrame({"LF1": [np.nan, .1, .1]}, index=idx)}
    assert beta_at(beta, "GLD", idx[-1]).loc["LF1"] == .1
    with pytest.raises(ValueError, match="aware matching source clock"):
        beta_at(beta, "GLD", idx[-1].tz_localize("UTC"))


def test_malformed_beta_time_series_fails_closed():
    dates = pd.bdate_range("2025-01-02", periods=3, tz="UTC")
    beta = {"GLD": pd.DataFrame({"LF1": [0., .1, .2]}, index=dates[::-1])}
    with pytest.raises(ValueError, match="ordered beta source"):
        beta_at(beta, "GLD", dates[-1])
