"""#178: descriptive hidden scores cannot promote from tiny/invalid samples."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.walkforward import summarize_walk_forward


def _folds(values):
    return pd.DataFrame({
        "date": pd.date_range("2022-01-03", periods=len(values), freq="21D"),
        "ll_gain": np.asarray(values, dtype=float),
    })


@pytest.mark.parametrize("n", [1, 2, 7])
def test_one_through_seven_extreme_positive_folds_stay_inconclusive(n):
    frame = _folds([100.0] * n)
    original = deepcopy(frame)
    output = summarize_walk_forward(frame)
    pd.testing.assert_frame_equal(frame, original)
    assert output["n_folds"] == n
    assert output["mean_ll_gain"] == 100.0
    assert output["positive_folds"] == n
    assert output["verdict"] == "INCONCLUSIVE (too few OOS folds)"
    assert output["performance_verdict"] == "INCONCLUSIVE"
    assert output["broker_execution_allowed"] is False


def test_valid_eight_folds_report_descriptive_sign_not_verified_alpha():
    frame = _folds([0.10] * 8).assign(
        ll_cond=0.3, ll_uncond=0.2, n_events=8, ess=5.0,
    )
    result = summarize_walk_forward(frame)
    assert result["score_components_reconciled"] is True
    assert result == summarize_walk_forward(frame)
    assert result["n_folds"] == 8
    assert result["mean_ll_gain"] == .1
    assert result["verdict"] == "modeled positive pattern (unverified)"
    assert result["performance_verdict"] == "INCONCLUSIVE"
    assert result["descriptive_mean_log_score_only"] is True
    for key in ("original_market_pit_attested",
                "independent_event_clusters_attested",
                "multiple_trial_adjustment_attested",
                "broker_execution_allowed", "promotion_authorized"):
        assert result[key] is False


def test_empty_typed_data_is_inconclusive():
    out = summarize_walk_forward(_folds([]))
    assert out["n_folds"] == 0
    assert out["verdict"] == "INCONCLUSIVE (no OOS folds)"
    assert out["broker_execution_allowed"] is False


@pytest.mark.parametrize("case,pattern", [
    ("nan", "finite"), ("infinity", "finite"),
    ("bool", "dated numeric"), ("text", "dated numeric"),
    ("object", "dated numeric"), ("duplicate", "unique and ordered"),
    ("unsorted", "unique and ordered"), ("missing_date", "unique and ordered"),
    ("text_date", "dated numeric"),
])
def test_malformed_or_pseudoreplicated_oos_score_fails_closed(case, pattern):
    frame = _folds([0.1] * 8)
    if case == "nan":
        frame.loc[2, "ll_gain"] = np.nan
    elif case == "infinity":
        frame.loc[2, "ll_gain"] = np.inf
    elif case == "bool":
        frame["ll_gain"] = frame["ll_gain"] > 0
    elif case == "text":
        frame["ll_gain"] = frame["ll_gain"].astype(str)
    elif case == "object":
        frame["ll_gain"] = frame["ll_gain"].astype(object)
    elif case == "duplicate":
        frame.loc[2, "date"] = frame.loc[1, "date"]
    elif case == "unsorted":
        frame = frame.iloc[::-1]
    elif case == "missing_date":
        frame.loc[2, "date"] = pd.NaT
    else:
        frame["date"] = frame["date"].astype(str)
    with pytest.raises(ValueError, match=pattern):
        summarize_walk_forward(frame)


def test_eight_gain_only_folds_cannot_claim_reconciled_descriptive_pattern():
    result = summarize_walk_forward(_folds([0.10] * 8))
    assert result["verdict"] == "INCONCLUSIVE (unreconciled score components)"
    assert result["score_components_reconciled"] is False
    assert result["promotion_authorized"] is False
