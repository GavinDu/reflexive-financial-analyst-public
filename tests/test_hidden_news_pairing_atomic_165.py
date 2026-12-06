"""#165: all originally declared OOS dates must survive paired news scoring."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.effectiveness import _summarize_incremental


def _pairs():
    dates = pd.date_range("2024-01-02", periods=6, freq="90D", tz="UTC")
    base = pd.DataFrame({"date": dates, "ll_gain": np.zeros(6)})
    news = pd.DataFrame({"date": dates, "ll_gain": np.full(6, 0.1)})
    return base, news


def test_complete_paired_positive_is_modeled_only_and_deterministic():
    base, news = _pairs()
    expected_base, expected_news = deepcopy(base), deepcopy(news)
    result = _summarize_incremental(base, news)
    assert result == _summarize_incremental(base, news)
    pd.testing.assert_frame_equal(base, expected_base)
    pd.testing.assert_frame_equal(news, expected_news)
    assert result["n_folds"] == 6
    assert result["mean_ll_gain"] == 0.1
    assert result["verdict"] == "EFFECTIVE"
    assert result["ci_assumption"] == "uncorrected_gaussian_iid_research_diagnostic"
    for key in (
        "original_market_pit_attested",
        "fold_scores_independently_attested",
        "broker_execution_allowed",
        "promotion_authorized",
    ):
        assert result[key] is False


def test_missing_adverse_candidate_fold_cannot_be_selected_away():
    base, news = _pairs()
    news.loc[2, "ll_gain"] = -100.0
    news = news.drop(index=2)
    result = _summarize_incremental(base, news)
    assert result["verdict"] == "INCONCLUSIVE (unmatched folds)"
    assert result["n_folds"] == 0
    assert result["missing_news_folds"] == 1
    assert result["unexpected_news_folds"] == 0
    assert "mean_ll_gain" not in result
    assert result["broker_execution_allowed"] is False


def test_unexpected_news_fold_also_refuses_comparison():
    base, news = _pairs()
    extra = news.iloc[-1].copy()
    extra["date"] = news["date"].iloc[-1] + pd.Timedelta(days=90)
    news = pd.concat([news, pd.DataFrame([extra])], ignore_index=True)
    result = _summarize_incremental(base, news)
    assert result["verdict"] == "INCONCLUSIVE (unmatched folds)"
    assert result["unexpected_news_folds"] == 1
    assert result["n_news_folds"] == 7


@pytest.mark.parametrize("side", ["price", "news"])
def test_duplicate_oos_date_cannot_cartesian_multiply_evidence(side):
    base, news = _pairs()
    target = base if side == "price" else news
    target.loc[2, "date"] = target.loc[1, "date"]
    with pytest.raises(ValueError, match="unique sorted"):
        _summarize_incremental(base, news)


@pytest.mark.parametrize(
    "kind",
    [
        "nan",
        "infinity",
        "string",
        "bool",
        "unsorted",
        "na_date",
        "string_date",
        "naive_aware_mismatch",
    ],
)
def test_invalid_fold_clock_or_log_score_refused(kind):
    base, news = _pairs()
    if kind == "nan":
        news.loc[2, "ll_gain"] = np.nan
    elif kind == "infinity":
        news.loc[2, "ll_gain"] = np.inf
    elif kind == "string":
        news["ll_gain"] = news["ll_gain"].astype(str)
    elif kind == "bool":
        news["ll_gain"] = news["ll_gain"] > 0
    elif kind == "unsorted":
        news = news.iloc[::-1]
    elif kind == "na_date":
        news.loc[0, "date"] = pd.NaT
    elif kind == "string_date":
        news["date"] = news["date"].astype(str)
    else:
        news["date"] = news["date"].dt.tz_localize(None)
    if kind == "naive_aware_mismatch":
        result = _summarize_incremental(base, news)
        assert result["verdict"].startswith("INCONCLUSIVE")
        return
    with pytest.raises(ValueError, match="OOS|folds"):
        _summarize_incremental(base, news)


def test_no_folds_in_both_sides_is_inconclusive_without_authority():
    base, news = _pairs()
    result = _summarize_incremental(base.iloc[:0], news.iloc[:0])
    assert result["n_folds"] == 0
    assert result["verdict"] == "INCONCLUSIVE (no matched folds)"
    assert result["broker_execution_allowed"] is False
