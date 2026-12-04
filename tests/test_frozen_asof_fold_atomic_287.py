"""#287: strict source-observed fold labelling and frozen cross-boundary PCA."""
from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.fold_factors import fit_frozen_asof_fold


def _returns(n=90, seed=287):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2025-01-02", periods=n, tz="UTC")
    x = rng.normal(0, .01, n)
    y = rng.normal(0, .01, n)
    return pd.DataFrame({"GLD": x + rng.normal(0, .002, n),
                         "VOO": .5*x + y + rng.normal(0, .002, n),
                         "TLT": -.4*x + .7*y + rng.normal(0, .002, n)}, index=idx)


def _fit(source, *, horizon=5, n_factors=2, asof=None):
    return fit_frozen_asof_fold(source, decision_asof=(source.index[-1] if asof is None else asof),
                                n_factors=n_factors, label_horizon_sessions=horizon)


def test_train_stops_at_label_maturity_boundary_and_current_bar_is_oos():
    source = _returns()
    original = source.copy(deep=True)
    fold = _fit(source)
    assert len(fold.train_scores) == len(source) - 5
    assert len(fold.heldout_scores) == 5
    assert fold.model.n_train_sessions == len(source)-5
    assert fold.last_label_mature_train_bar == source.index[-6]
    assert fold.model.training_cutoff == source.index[-6]
    assert fold.decision_asof == source.index[-1]
    assert fold.scores.index.equals(source.index)
    assert fold.scores.columns.tolist() == ["LF1", "LF2"]
    assert np.isfinite(fold.scores.to_numpy()).all()
    assert not fold.original_source_first_known_attested
    assert not fold.model.source_first_known_attested
    assert not fold.promotion_authorized and not fold.broker_execution_allowed
    pd.testing.assert_frame_equal(source, original)


def test_extreme_future_shock_cannot_rewrite_training_fit_or_past_scores():
    original = _returns()
    a = _fit(original)
    shocked = original.copy(deep=True)
    shocked.loc[shocked.index[-2]:, "GLD"] *= -1000000
    shocked.loc[shocked.index[-2]:, "VOO"] += 1000
    b = _fit(shocked)
    assert a.model == b.model
    pd.testing.assert_frame_equal(a.train_scores, b.train_scores, check_exact=True)
    pd.testing.assert_frame_equal(a.heldout_scores.iloc[:-2],
                                  b.heldout_scores.iloc[:-2], check_exact=True)
    assert not a.heldout_scores.iloc[-1].equals(b.heldout_scores.iloc[-1])


def test_train_source_change_changes_model_digest_without_touching_input():
    source = _returns()
    b = source.copy(deep=True)
    b.iloc[10, 0] += .05
    assert _fit(source).model.training_digest_sha256 != _fit(b).model.training_digest_sha256


def test_one_day_horizon_only_holds_out_latest_source_row():
    source = _returns(30)
    f = _fit(source, horizon=1, n_factors=1)
    assert f.last_label_mature_train_bar == source.index[-2]
    assert len(f.train_scores) == 29 and len(f.heldout_scores) == 1


@pytest.mark.parametrize("bad", [None, False, True, 0, 2, 21, 5.0, "5"])
def test_invalid_horizon_fails_closed(bad):
    with pytest.raises(ValueError, match="1 or 5"):
        _fit(_returns(20), horizon=bad)


def test_naive_timestamp_not_assumed_to_be_a_real_release_clock():
    source = _returns()
    with pytest.raises(ValueError, match="timezone-aware"):
        _fit(source, asof=pd.Timestamp("2025-07-01"))
    with pytest.raises(ValueError, match="UTC-aware source returns"):
        _fit(source.tz_localize(None), asof=source.index[-1])


def test_decision_must_be_exact_final_available_bar_not_after_or_before():
    source = _returns()
    for bad in (source.index[-2], source.index[-1] + pd.Timedelta(hours=1)):
        with pytest.raises(ValueError, match="end exactly"):
            _fit(source, asof=bad)


def test_equal_instants_in_another_timezone_produce_equal_numeric_projection():
    source = _returns()
    eastern = source.tz_convert("America/New_York")
    a, b = _fit(source), _fit(eastern)
    assert a.model.training_digest_sha256 == b.model.training_digest_sha256
    np.testing.assert_array_equal(a.scores.to_numpy(), b.scores.to_numpy())


def test_short_training_cohort_fails_before_model_fit():
    source = _returns(7)
    with pytest.raises(ValueError, match="UTC-aware source returns"):
        _fit(source, horizon=5)


def test_source_timestamps_and_asset_identity_are_strict():
    s = _returns(30)
    for invalid in (s.iloc[::-1], s.set_axis(["GLD", "GLD", "TLT"], axis=1),
                    s.set_axis(s.index.insert(4, s.index[4])[:len(s)])):
        with pytest.raises(ValueError, match="UTC-aware source returns"):
            _fit(invalid)


def test_model_and_fold_flags_cannot_be_reassigned():
    f = _fit(_returns())
    with pytest.raises(FrozenInstanceError):
        f.promotion_authorized = True
    with pytest.raises(FrozenInstanceError):
        f.model.broker_execution_allowed = True


def test_scores_property_does_not_share_dataframe_storage():
    f = _fit(_returns())
    composite = f.scores
    composite.iloc[0, 0] = -9e9
    assert f.train_scores.iloc[0, 0] != -9e9
    assert f.scores.iloc[0, 0] != -9e9


def test_numerical_bad_return_is_rejected_not_filled_with_zero():
    s = _returns()
    s.iloc[-2, 1] = np.nan
    with pytest.raises(ValueError, match="complete finite observations"):
        _fit(s)
    s = _returns()
    s.iloc[12, 0] = np.inf
    with pytest.raises(ValueError, match="complete finite observations"):
        _fit(s)
