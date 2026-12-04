"""#267 integrates existing #213 complete raw close-price preflight into #249."""
import numpy as np
import pandas as pd
import pytest

from test_hidden_mvp_positive_kernel_atomic_263 import record, run
from reflexive.research.hidden.source_preflight import validate_mvp_source


def panel():
    index = pd.bdate_range("2026-02-02", periods=15)
    return pd.DataFrame({"GLD": np.linspace(101, 115, 15),
                         "VOO": np.linspace(200, 214, 15)}, index=index)


def test_complete_source_reaches_model_and_preserves_values(monkeypatch):
    src = panel()
    before = src.copy(deep=True)
    tap = []
    result = run(monkeypatch, [record(0, 0., .8), record(1, 2., .9)],
                 prices_override=src, returns_tap=tap)
    assert result["n_positive_comparable_analogs"] == 2
    assert len(tap) == 1
    assert tap[0].index.equals(src.index)
    assert np.isfinite(tap[0].to_numpy()).all()
    assert tap[0].iloc[0].eq(0).all()  # only structural first return NaN
    pd.testing.assert_frame_equal(src, before)


@pytest.mark.parametrize("failure,pattern", [
    ("missing", "finite positive and complete"),
    ("zero", "finite positive and complete"),
    ("negative", "finite positive and complete"),
    ("infinite", "finite positive and complete"),
    ("bool", "typed numeric"),
    ("text", "typed numeric"),
    ("reverse", "sorted unique dated"),
    ("duplicate", "sorted unique dated"),
    ("two_same_day", "one observed mark"),
    ("duplicate_symbol", "sorted unique dated"),
])
def test_raw_source_error_before_pca(monkeypatch, failure, pattern):
    src = panel()
    if failure == "missing": src.iloc[3, 0] = np.nan
    elif failure == "zero": src.iloc[3, 0] = 0
    elif failure == "negative": src.iloc[3, 0] = -1
    elif failure == "infinite": src.iloc[3, 0] = np.inf
    elif failure == "bool": src["GLD"] = src["GLD"] > 0
    elif failure == "text": src["GLD"] = src["GLD"].astype(str)
    elif failure == "reverse": src = src.iloc[::-1]
    elif failure == "duplicate":
        idx = list(src.index); idx[3] = idx[2]; src.index = pd.DatetimeIndex(idx)
    elif failure == "two_same_day":
        idx = list(src.index); idx[3] = idx[2] + pd.Timedelta(hours=1)
        src.index = pd.DatetimeIndex(idx)
    elif failure == "duplicate_symbol": src.columns = ["GLD", "GLD"]
    tap = []
    with pytest.raises(ValueError, match=pattern):
        run(monkeypatch, [], prices_override=src, returns_tap=tap)
    assert tap == []  # no PCA reached malformed market evidence


@pytest.mark.parametrize("assets,focus,n_factors,pattern", [
    (["GLD", "MISSING"], ("GLD",), 1, "unknown or duplicated asset"),
    (["GLD", "GLD"], ("GLD",), 1, "unknown or duplicated asset"),
    (["GLD", "VOO"], ("GLD", "MISSING"), 1, "focus assets not present"),
    (["GLD", "VOO"], ("GLD",), True, "invalid latent factor count"),
    (["GLD", "VOO"], ("GLD",), 3, "invalid latent factor count"),
])
def test_requested_symbols_and_factors_are_not_silently_coerced(
        monkeypatch, assets, focus, n_factors, pattern):
    with pytest.raises(ValueError, match=pattern):
        run(monkeypatch, [], prices_override=panel(), selected_assets=assets,
            selected_focus=focus, selected_n_factors=n_factors)


def test_naive_complete_dates_are_not_provider_first_known_receipts():
    src = panel()
    assert validate_mvp_source(src, assets=["GLD", "VOO"],
                               focus=("GLD", "VOO"), n_factors=1) == ["GLD", "VOO"]
