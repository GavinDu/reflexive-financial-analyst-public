"""P44 quant challenger: numeric inputs and label maturity must fail closed."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from reflexive.research.probability_calibration import (
    brier_decomposition,
    chronological_calibration,
    rolling_origin_calibration,
)


def records(n=260):
    start = datetime(2024, 1, 1, tzinfo=UTC)
    return [
        {
            "issued_at": (start + timedelta(days=i)).isoformat(),
            "label_available_at": (start + timedelta(days=i, hours=12)).isoformat(),
            "score": -3.0 if i % 2 == 0 else 3.0,
            "outcome": i % 2,
            "case_id": f"independent-fixture-{i}",
            "regime": "stable",
        }
        for i in range(n)
    ]


@pytest.mark.parametrize(
    "p,y",
    [
        (["0.1", "0.9"], [0, 1]),
        ([0.1, 0.9], ["0", "1"]),
        ([False, True], [0, 1]),
        ([0.1, 0.9], [False, True]),
        (np.array(["0.1", "0.9"]), np.array([0, 1])),
        (np.array([0.1, 0.9]), np.array([False, True])),
        ([0.1, np.inf], [0, 1]),
        ([0.1, -0.1], [0, 1]),
    ],
)
def test_public_brier_metric_rejects_untyped_or_infinite_evidence(p, y):
    with pytest.raises(ValueError, match="invalid binary probabilities"):
        brier_decomposition(p, y)


@pytest.mark.parametrize("bins", [True, 2.5, "10", 1, 1001])
def test_bins_must_be_bounded_strict_integer(bins):
    with pytest.raises(ValueError, match="invalid binary probabilities"):
        brier_decomposition([0.1, 0.9], [0, 1], bins=bins)


def test_valid_metric_still_obeys_murphy_identity():
    report = brier_decomposition([0.1, 0.1, 0.9, 0.9], [0, 1, 1, 0])
    assert abs(report["murphy_residual"]) < 1e-12
    assert report["n"] == 4


@pytest.mark.parametrize(
    "opts",
    [
        {"train_fraction": "0.7"},
        {"train_fraction": float("nan")},
        {"min_train": True},
        {"min_test": 30.5},
        {"min_brier_skill": -0.5},
        {"min_brier_skill": float("inf")},
    ],
)
def test_chronological_config_never_silently_coerces_or_weakens(opts):
    with pytest.raises(ValueError):
        chronological_calibration(records(), **opts)


@pytest.mark.parametrize(
    "opts",
    [
        {"min_train": True},
        {"test_size": 10.5},
        {"min_folds": True},
        {"n_boot": False},
        {"n_boot": 100001},
        {"min_brier_skill": -1},
    ],
)
def test_rolling_config_never_silently_coerces_or_weakens(opts):
    with pytest.raises(ValueError, match="invalid rolling calibration"):
        rolling_origin_calibration(records(), **opts)


def test_label_available_at_same_issuance_is_not_prior_for_first_fold():
    data = records(220)
    # First fold starts at index 80. A label revealed at EXACTLY the
    # first next-forecast instant cannot be assumed available beforehand.
    boundary = data[80]["issued_at"]
    data[79]["label_available_at"] = boundary
    result = rolling_origin_calibration(
        data, min_train=80, test_size=20, min_folds=5, min_regime_n=1, n_boot=250
    )
    assert result["n_skipped_folds"] > 0
    assert result["folds"][0]["n_training"] == 79
    assert result["folds"][0]["status"] == "insufficient_time_eligible_labels"
    assert result["calibration_eligible"] is False
    assert "incomplete_chronological_fold_coverage" in result["reason_codes"]


def test_same_boundary_label_reduces_chronological_eligible_train():
    data = records(150)
    boundary = int(len(data) * 0.7)
    data[boundary - 1]["label_available_at"] = data[boundary]["issued_at"]
    a = chronological_calibration(data, min_train=80, min_test=40)
    assert a["n_time_eligible_train"] == boundary - 1
    assert a["promotion_authorized"] is False


def test_underpowered_resampling_cannot_claim_calibrated_skill():
    data = records()
    report = rolling_origin_calibration(
        data, min_train=80, test_size=20, min_folds=5, min_regime_n=1, n_boot=50
    )
    assert report["calibration_eligible"] is False
    assert "too_few_bootstrap_replicates_for_inference" in report["reason_codes"]
    assert report["promotion_authorized"] is False
    assert report["broker_execution_allowed"] is False


def test_good_complete_fixture_remains_descriptively_eligible_without_promotion():
    data = records()
    report = chronological_calibration(data, min_train=80, min_test=40)
    assert report["calibration_eligible"] is True
    assert report["promotion_authorized"] is False
    assert report["broker_execution_allowed"] is False
