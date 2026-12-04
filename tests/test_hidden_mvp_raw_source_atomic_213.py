"""#213: raw price/asset completeness precedes all hidden-factor fitting."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.mvp import run_mvp
from reflexive.research.hidden.source_preflight import validate_mvp_source


def _panel():
    idx = pd.bdate_range("2024-01-02", periods=160)
    days = np.arange(len(idx), dtype=float)
    return pd.DataFrame({
        "GLD": 100.0 * np.exp(.0002 * days + .015 * np.sin(days / 9)),
        "VOO": 400.0 * np.exp(.0001 * days + .010 * np.cos(days / 7)),
        "TLT": 90.0 * np.exp(-.0001 * days + .01 * np.sin(days / 17)),
    }, index=idx)


def _source(panel, *, assets=None, focus=("GLD", "VOO"), n_factors=2):
    return validate_mvp_source(panel, assets=assets, focus=focus,
                               n_factors=n_factors)


def test_valid_synthetic_naive_research_panel_preserves_selection_and_bytes():
    panel = _panel()
    prior = deepcopy(panel)
    assert _source(panel, assets=["GLD", "VOO"]) == ["GLD", "VOO"]
    assert _source(panel, assets=None, n_factors=3) == list(panel.columns)
    pd.testing.assert_frame_equal(panel, prior)


@pytest.mark.parametrize("case,pattern", [
    ("one_nan", "finite positive and complete"),
    ("zero", "finite positive and complete"),
    ("negative", "finite positive and complete"),
    ("inf", "finite positive and complete"),
    ("bool", "typed numeric"),
    ("string", "typed numeric"),
    ("duplicate_timestamp", "sorted unique dated"),
    ("reverse", "sorted unique dated"),
    ("two_bars_same_day", "one observed mark"),
    ("duplicate_asset_columns", "sorted unique dated"),
    ("missing_target", "unknown or duplicated asset"),
    ("unknown_focus", "focus assets not present"),
    ("bad_factor_count", "invalid latent factor count"),
])
def test_bad_raw_source_is_refused_before_pca(case, pattern, monkeypatch):
    panel = _panel()
    asset_names = ["GLD", "VOO", "TLT"]
    focus = ("GLD", "VOO")
    count = 2
    if case == "one_nan":
        panel.loc[panel.index[90], "GLD"] = np.nan
    elif case == "zero":
        panel.loc[panel.index[90], "GLD"] = 0.0
    elif case == "negative":
        panel.loc[panel.index[90], "GLD"] = -100.0
    elif case == "inf":
        panel.loc[panel.index[90], "GLD"] = np.inf
    elif case == "bool":
        panel["GLD"] = panel["GLD"] > 0
    elif case == "string":
        panel["GLD"] = panel["GLD"].astype(str)
    elif case == "duplicate_timestamp":
        index = list(panel.index)
        index[90] = index[89]
        panel.index = pd.DatetimeIndex(index)
    elif case == "reverse":
        panel = panel.iloc[::-1]
    elif case == "two_bars_same_day":
        index = list(panel.index)
        index[90] = index[89] + pd.Timedelta(hours=1)
        panel.index = pd.DatetimeIndex(index)
    elif case == "duplicate_asset_columns":
        panel.columns = ["GLD", "GLD", "TLT"]
    elif case == "missing_target":
        asset_names = ["GLD", "VOO", "BTC-USD"]
    elif case == "unknown_focus":
        focus = ("GLD", "BTC-USD")
    elif case == "bad_factor_count":
        count = 4
    from reflexive.research.hidden import factors
    monkeypatch.setattr(
        factors, "extract_latent_factors",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("invalid raw prices must never reach PCA")))
    with pytest.raises(ValueError, match=pattern):
        run_mvp(close=panel, assets=asset_names, focus=focus,
                n_factors=count, news_events=[])


@pytest.mark.parametrize("asset_selection", [
    [], ["GLD"], ["GLD", "GLD"], ["GLD", True],
    ["GLD", "VOO", "UNKNOWN"], "GLD", 4,
])
def test_untyped_or_incomplete_asset_selection_does_not_silently_shrink(asset_selection):
    with pytest.raises(ValueError, match="unknown or duplicated|typed selected"):
        _source(_panel(), assets=asset_selection)


@pytest.mark.parametrize("count", [True, False, 0, -1, 4, 2.0, "2", None])
def test_untyped_or_oversized_latent_factor_count_rejected(count):
    with pytest.raises(ValueError, match="invalid latent factor count"):
        _source(_panel(), n_factors=count)


def test_timezone_aware_complete_observation_panel_is_allowed_as_local_research():
    panel = _panel()
    panel.index = panel.index.tz_localize("America/New_York")
    assert _source(panel) == ["GLD", "VOO", "TLT"]
    # Even an aware local timestamp does not provide original first-known
    # publisher or exchange source provenance; no broker permission follows.
