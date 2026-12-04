"""PIT frozen latent PCA must count source-observed sessions, not intraday rows."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.pit_factors import fit_frozen_latent_pca


def panel(n=12):
    timestamps = pd.bdate_range("2026-11-02", periods=n, tz="UTC") + pd.Timedelta(hours=21)
    x = np.arange(n, dtype=float)
    return pd.DataFrame({"GLD": .01 * np.sin(x * 1.37) + x * .0002,
                         "SPY": .01 * np.cos(x * .91) - x * .0003}, index=timestamps)


def train(frame):
    return fit_frozen_latent_pca(frame, 1, decision_asof=frame.index[-1])


@pytest.mark.parametrize("which", ["first", "middle", "last"])
def test_two_intraday_returns_must_not_count_as_two_training_sessions(which):
    frame = panel()
    idx = list(frame.index)
    if which == "first":
        idx[0] = idx[1] - pd.Timedelta(minutes=5)
    elif which == "middle":
        idx[4] = idx[5] - pd.Timedelta(minutes=5)
    else:
        idx[-2] = idx[-1] - pd.Timedelta(minutes=5)
    frame.index = pd.DatetimeIndex(idx)
    assert frame.index.is_monotonic_increasing and frame.index.is_unique
    assert frame.index.tz is not None
    before = frame.copy(deep=True)
    with pytest.raises(ValueError, match="source.*day|one.*day|session"):
        train(frame)
    pd.testing.assert_frame_equal(frame, before)


def test_heldout_transform_rejects_intraday_source_rows():
    model = train(panel())
    ts = model.last_train_bar + pd.Timedelta(days=1)
    heldout = pd.DataFrame({"GLD": [.002, .003], "SPY": [.004, .005]},
                           index=pd.DatetimeIndex([ts + pd.Timedelta(minutes=1),
                                                   ts + pd.Timedelta(minutes=2)]))
    with pytest.raises(ValueError, match="source.*day|one.*day|session"):
        model.transform_future(heldout)


def test_valid_one_session_per_utc_date_fits_and_transforms():
    frame = panel()
    result = train(frame)
    assert result.n_train_sessions == len(frame)
    future_ts = frame.index[-1] + pd.Timedelta(days=1)
    heldout = pd.DataFrame({"GLD": [.001], "SPY": [.002]}, index=pd.DatetimeIndex([future_ts]))
    scores = result.transform_future(heldout)
    assert scores.shape == (1, 1)
    assert np.isfinite(scores.to_numpy()).all()
    assert result.broker_execution_allowed is False
    assert result.source_first_known_attested is False


def test_dst_shift_equivalent_aware_ny_source_bars_not_falsely_rejected():
    # NY close converts to differing UTC instants across DST but distinct UTC days.
    frame = panel().tz_convert("America/New_York")
    result = train(frame)
    assert result.n_train_sessions == len(frame)


def test_true_utc_day_identity_not_naive_local_date():
    # Two distinct local New York dates can still be one UTC day.
    frame = panel()
    idx = list(frame.index)
    idx[0] = pd.Timestamp("2026-11-03T00:30:00+00:00")
    idx[1] = pd.Timestamp("2026-11-03T22:00:00+00:00")
    frame.index = pd.DatetimeIndex(idx)
    assert frame.index.is_monotonic_increasing
    with pytest.raises(ValueError, match="source.*day|one.*day|session"):
        train(frame)


def test_heldout_different_timestamp_same_last_training_day_not_a_new_session():
    model = train(panel())
    same_day = model.last_train_bar + pd.Timedelta(minutes=30)
    heldout = pd.DataFrame({"GLD": [.001], "SPY": [.002]},
                           index=pd.DatetimeIndex([same_day]))
    with pytest.raises(ValueError, match="source.*day|one.*day|session"):
        model.transform_future(heldout)


@pytest.mark.parametrize("location", ["training", "heldout", "train_heldout_boundary"])
def test_frozen_five_session_fold_rejects_intraday_rows_masquerading_as_days(location):
    from reflexive.research.hidden.fold_factors import fit_frozen_asof_fold

    frame = panel(20)
    idx = list(frame.index)
    pos = {"training": 3, "heldout": 17,
           "train_heldout_boundary": 14}[location]
    idx[pos] = idx[pos + 1] - pd.Timedelta(minutes=5)
    frame.index = pd.DatetimeIndex(idx)
    assert frame.index.is_unique and frame.index.is_monotonic_increasing
    with pytest.raises(ValueError, match="source.*day|one.*day|session"):
        fit_frozen_asof_fold(frame, decision_asof=frame.index[-1],
                             n_factors=1, label_horizon_sessions=5)
