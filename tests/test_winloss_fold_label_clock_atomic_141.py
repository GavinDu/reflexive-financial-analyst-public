"""#141: walk-forward learns regimes only from dated, observed sessions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.winloss import walk_forward_winloss


def _frames():
    idx = pd.bdate_range("2022-01-03", periods=810)
    daily = np.where(np.arange(len(idx)) % 7 == 0, -0.005, 0.004)
    close = pd.DataFrame(
        {
            "GLD": 100.0 * np.exp(np.cumsum(daily)),
            "VOO": 100.0 * np.exp(np.cumsum(daily[::-1])),
        },
        index=idx,
    )
    labels = pd.Series(
        np.where(np.arange(len(idx)) % 12 < 6, "calm", "stress"),
        index=idx + pd.offsets.BDay(5),
    )
    return close, labels


def _one_fold(close, labels):
    return walk_forward_winloss(
        close,
        labels,
        {"GLD": 0.5, "VOO": 0.5},
        horizon=21,
        min_train=756,
        step=100,
        n_sim=250,
        seed=141,
    )


def test_poisoned_future_label_at_first_decision_cannot_change_fold_forecast():
    close, shifted = _frames()
    decision = close.index[756]
    assert shifted.index[756] > decision
    baseline = _one_fold(close, shifted)
    future = shifted.copy()
    future.iloc[756] = "not_yet_observed_crisis"
    observed = _one_fold(close, future)
    assert len(baseline["folds"]) == len(observed["folds"]) == 1
    pd.testing.assert_frame_equal(
        baseline["folds"], observed["folds"], check_exact=True
    )
    assert baseline["summary"]["crps_regime"] == (observed["summary"]["crps_regime"])
    assert baseline["summary"]["broker_execution_allowed"] is False
    assert baseline["summary"]["economic_alpha_verified"] is False
    assert baseline["summary"]["source_first_known_attested"] is False


def test_unobserved_wholly_future_labels_yield_inconclusive_not_forecast():
    close, shifted = _frames()
    future_only = shifted.loc[shifted.index > close.index[-1]].copy()
    out = _one_fold(close, future_only)
    assert out["summary"]["verdict"] == "INCONCLUSIVE (no folds)"
    assert out["summary"]["n_folds"] == 0
    assert out["summary"]["broker_execution_allowed"] is False


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s.set_axis([s.index[0]] * len(s)),
        lambda s: s.iloc[::-1],
        lambda s: s.set_axis(s.index + pd.Timedelta(days=1)).iloc[::-1],
    ],
)
def test_duplicate_or_unsorted_timestamp_labels_fail_closed(change):
    close, labels = _frames()
    with pytest.raises(ValueError, match="sorted unique dated source clocks"):
        _one_fold(close, change(labels))


def test_naive_close_and_aware_labels_rejected_not_silently_empty():
    close, labels = _frames()
    labels.index = labels.index.tz_localize("UTC")
    with pytest.raises(ValueError, match="clock awareness mismatch"):
        _one_fold(close, labels)


def test_time_aligned_labels_preserve_existing_single_fold_research():
    close, _ = _frames()
    idx = close.index
    labels = pd.Series(
        np.where(np.arange(len(idx)) % 9 < 5, "calm", "stress"), index=idx
    )
    out = _one_fold(close, labels)
    assert out["summary"]["n_folds"] == 1
    assert len(out["folds"]) == 1
    assert out["summary"]["broker_execution_allowed"] is False
