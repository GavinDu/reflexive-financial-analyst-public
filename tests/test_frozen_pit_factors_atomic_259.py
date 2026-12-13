"""Train-only frozen PCA: directly test statistical as-of isolation, not alpha."""
from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.pit_factors import fit_frozen_latent_pca


def _returns(n=70, *, seed=42, tz="UTC"):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2025-02-03", periods=n, tz=tz)
    f1 = rng.normal(0.0, .01, n)
    f2 = rng.normal(0.0, .008, n)
    return pd.DataFrame({
        "GLD": f1 + rng.normal(0, .003, n),
        "VOO": .5 * f1 + f2 + rng.normal(0, .002, n),
        "TLT": -.2 * f1 + .8 * f2 + rng.normal(0, .002, n),
    }, index=idx)


def _fit(frame, k=2, cutoff=None):
    return fit_frozen_latent_pca(
        frame, k, decision_asof=frame.index[-1] if cutoff is None else cutoff,
    )


def test_clean_train_and_heldout_transform_are_finite_and_source_bounded():
    frame = _returns()
    train, heldout = frame.iloc[:54], frame.iloc[54:]
    original = frame.copy(deep=True)
    model = _fit(train)
    scores = model.transform_future(heldout)
    assert scores.shape == (16, 2)
    assert scores.columns.tolist() == ["LF1", "LF2"]
    assert scores.index.equals(heldout.index)
    assert np.isfinite(scores.to_numpy()).all()
    assert all(0 < v <= 1 for v in model.explained_variance)
    assert not model.source_first_known_attested
    assert not model.broker_execution_allowed
    pd.testing.assert_frame_equal(frame, original)
    assert model.assets == ("GLD", "VOO", "TLT")
    assert model.n_train_sessions == 54


def test_no_future_rows_can_rewrite_frozen_train_parameters_or_earlier_oos():
    frame = _returns(n=90)
    train, heldout = frame.iloc[:50], frame.iloc[50:]
    fit1 = _fit(train)
    scores1 = fit1.transform_future(heldout.iloc[:8])
    extreme = frame.copy(deep=True)
    extreme.loc[extreme.index[60]:, "GLD"] *= -900
    extreme.loc[extreme.index[60]:, "VOO"] += 44
    fit2 = _fit(extreme.iloc[:50])
    scores2 = fit2.transform_future(extreme.iloc[50:58])
    assert fit1 == fit2
    pd.testing.assert_frame_equal(scores1, scores2)
    # A *bad* full-history refit would change loadings. Our API never does it.
    refit_all = _fit(extreme)
    assert fit1.training_digest_sha256 != refit_all.training_digest_sha256
    assert fit1.components != refit_all.components


def test_training_cutoff_must_not_precede_any_fitted_observation():
    frame = _returns(n=12)
    with pytest.raises(ValueError, match="later than decision cutoff"):
        _fit(frame, cutoff=frame.index[-2])


def test_stale_or_same_timestamp_heldout_row_cannot_be_scored():
    frame = _returns(n=40)
    model = _fit(frame.iloc[:35])
    with pytest.raises(ValueError, match="after fit cutoff|must follow training session"):
        model.transform_future(frame.iloc[34:39])
    with pytest.raises(ValueError, match="after fit cutoff|must follow training session"):
        model.transform_future(frame.iloc[:2])


def test_future_column_order_is_exact_identity_not_set_or_coercion():
    frame = _returns(n=40)
    model = _fit(frame.iloc[:30])
    bad = frame.iloc[30:][["VOO", "GLD", "TLT"]]
    with pytest.raises(ValueError, match="asset order"):
        model.transform_future(bad)
    with pytest.raises(ValueError, match="asset order"):
        model.transform_future(frame.iloc[30:][["GLD", "VOO"]])


def test_sign_anchor_and_source_digest_repeat_byte_for_byte():
    frame = _returns(n=65)
    first, second = _fit(frame), _fit(frame.copy(deep=True))
    assert first == second
    assert len(first.training_digest_sha256) == 64
    for row in first.components:
        pivot = int(np.argmax(np.abs(row)))
        assert row[pivot] >= 0
    with pytest.raises(FrozenInstanceError):
        first.training_cutoff = frame.index[0]


def test_modified_train_row_changes_train_digest_and_parameters():
    frame = _returns(n=60)
    other = frame.copy(deep=True)
    other.iloc[5, 0] += .17
    first, second = _fit(frame), _fit(other)
    assert first.training_digest_sha256 != second.training_digest_sha256
    assert first.means != second.means


@pytest.mark.parametrize("bad", [True, 1.5, 0, -1, 4, "2", None])
def test_invalid_factor_count_refused(bad):
    with pytest.raises(ValueError, match="factor count"):
        _fit(_returns(n=12), bad)


def test_one_factor_allowed_with_one_real_asset():
    frame = _returns(n=16)[["GLD"]]
    model = _fit(frame, 1)
    future = _returns(n=20).iloc[16:][["GLD"]]
    assert np.isfinite(model.transform_future(future).to_numpy()).all()


def test_duplicate_or_missing_session_and_unaware_dates_refused():
    frame = _returns(n=14)
    for bad in (frame.iloc[::-1], frame.set_axis(frame.index.tz_localize(None)),
                frame.set_axis(frame.index.insert(4, frame.index[4])[:len(frame)]),
                frame.set_axis(pd.DatetimeIndex([pd.NaT] + list(frame.index[1:])))):
        with pytest.raises(ValueError, match="UTC-aware source returns"):
            _fit(bad)


def test_bad_timezone_cutoff_refused():
    frame = _returns(n=12)
    with pytest.raises(ValueError, match="explicit aware decision cutoff"):
        _fit(frame, cutoff=pd.Timestamp("2025-03-01"))


def test_equivalent_timezone_labels_have_identical_utc_fit_digest():
    frame = _returns(n=60)
    eastern = frame.tz_convert("America/New_York")
    a = _fit(frame)
    b = _fit(eastern)
    assert a.training_digest_sha256 == b.training_digest_sha256
    assert a.components == b.components


@pytest.mark.parametrize("bad", [True, "0.2", np.inf, -np.inf, np.nan, complex(0, 1)])
def test_bad_training_measurement_rejected_without_coercion(bad):
    frame = _returns(n=12).astype(object)
    frame.iloc[3, 0] = bad
    with pytest.raises(ValueError, match="typed UTC-aware source returns"):
        _fit(frame)


def test_one_constant_train_asset_rejected_and_not_promoted():
    frame = _returns(n=12)
    frame["GLD"] = 0.0
    with pytest.raises(ValueError, match="constant assets"):
        _fit(frame)


def test_exact_linear_dependence_cannot_claim_two_factors():
    frame = _returns(n=16)[["GLD", "VOO"]].copy()
    frame["VOO"] = 2 * frame["GLD"]
    with pytest.raises(ValueError, match="rank deficient"):
        _fit(frame, 2)


def test_near_collinear_second_factor_rejected_by_relative_rank_threshold():
    frame = _returns(n=16)[["GLD", "VOO"]].copy()
    frame["VOO"] = 2 * frame["GLD"] + np.linspace(0, 1e-15, len(frame))
    with pytest.raises(ValueError, match="rank deficient"):
        _fit(frame, 2)


def test_future_bad_source_values_rejected_and_model_stays_unchanged():
    frame = _returns(n=45)
    model = _fit(frame.iloc[:30])
    bad = frame.iloc[30:].copy()
    bad.iloc[2, 1] = np.nan
    with pytest.raises(ValueError, match="complete finite observations"):
        model.transform_future(bad)
    assert model.transform_future(frame.iloc[30:]).shape == (15, 2)


def test_frozen_scores_reproduce_manual_train_only_projection():
    frame = _returns(n=35)
    model = _fit(frame.iloc[:25])
    heldout = frame.iloc[25:28]
    actual = model.transform_future(heldout).to_numpy()
    expected = (((heldout.to_numpy() - model.means) / model.asset_scales)
                @ np.asarray(model.components).T / model.factor_scales)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def test_equal_singular_values_do_not_claim_an_identified_factor_orientation():
    dates = pd.bdate_range("2025-01-01", periods=4, tz="UTC")
    frame = pd.DataFrame({"GLD": [1.0, -1.0, 0.0, 0.0],
                          "VOO": [0.0, 0.0, 1.0, -1.0]}, index=dates)
    for n_factors in (1, 2):
        with pytest.raises(ValueError, match="orientation is not identifiable"):
            _fit(frame, n_factors)
