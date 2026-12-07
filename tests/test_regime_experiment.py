"""Falsifiable PIT-delayed HMM vs transparent baselines, synthetic data only."""

from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from reflexive.research.regime_experiment import (
    RegimeFold,
    RegimeProtocol,
    SessionEvidence,
    _filter_step,
    _fit_hmm,
    evaluate_regime_protocol,
    permute_hmm_state_labels,
)


def fixture(seed=44, *, null=False, rows=340):
    rng = np.random.default_rng(seed)
    start = datetime(2025, 1, 1, tzinfo=UTC)
    times = [start + timedelta(days=i) for i in range(rows)]
    state = np.zeros(rows, dtype=int)
    for i in range(1, rows):
        state[i] = (1 - state[i - 1]) if rng.random() < 0.07 else state[i - 1]
    features = np.column_stack(
        (
            np.where(state == 1, 1.2, -0.9) + rng.normal(0, 0.7, rows),
            np.where(state == 1, -0.7, 0.8) + rng.normal(0, 0.9, rows),
        )
    )
    if null:
        outcome = rng.binomial(1, 0.45, size=rows)
    else:
        outcome = (rng.random(rows) < np.where(state == 1, 0.8, 0.18)).astype(int)
    samples = []
    for i in range(rows):
        mature = i + 21
        samples.append(
            SessionEvidence(
                idx=i,
                decision_at=times[i].isoformat(),
                feature_known_at=times[i].isoformat(),
                features=(float(features[i, 0]), float(features[i, 1])),
                outcome=int(outcome[i]) if mature < rows else None,
                label_known_at=times[mature].isoformat() if mature < rows else None,
            )
        )
    spec = RegimeProtocol(
        source_panel_sha256="e" * 64,
        source_revision="synthetic-not-vendor-attested-1",
        calendar_version="synthetic-trading-session-calendar-1",
        feature_names=("trailing_volatility", "trailing_momentum"),
        ontology="forward_21_session_drawdown_at_least_5pct",
        horizon_sessions=21,
        evaluation_asof=times[-1].isoformat(),
        registered_trials=3,
        hmm_seed=2026,
        hmm_max_iter=25,
        min_labeled_train=50,
        min_oos_labeled=30,
        min_oos_coverage=0.80,
        bootstrap_seed=17,
        bootstrap_resamples=1000,
        bootstrap_block_sessions=21,
        folds=(
            RegimeFold(
                name="test-1", train_end_idx=175, test_start_idx=198, test_end_idx=226
            ),
            RegimeFold(
                name="test-2", train_end_idx=244, test_start_idx=267, test_end_idx=297
            ),
        ),
    )
    return spec, samples


def test_strict_matched_fold_report_is_non_authorizing_and_deterministic():
    spec, sessions = fixture()
    baseline = deepcopy(sessions)
    a = evaluate_regime_protocol(spec, sessions)
    b = evaluate_regime_protocol(spec, sessions)
    assert a == b
    assert sessions == baseline
    assert len(a["manifest_sha256"]) == len(a["report_sha256"]) == 64
    assert a["baseline_models"] == [
        "B0_constant",
        "B1_median_volatility",
        "B2_ridge_logistic",
    ]
    assert len(a["folds"]) == 2
    assert a["n_oos_expected"] == 60
    assert a["n_oos_scored"] == 60
    assert a["evaluation_coverage"] == 1
    assert a["candidate_verdict"] in {
        "INCONCLUSIVE",
        "REJECTED",
        "LOCAL_SYNTHETIC_PREDICTIVE_LIFT",
    }
    assert a["source_first_availability_independently_attested"] is False
    assert a["economic_lift_verified"] is False
    assert a["market_predictive_lift_verified"] is False
    assert a["broker_execution_allowed"] is False
    assert a["new_risk_authorized"] is False
    assert a["strategy_promotion_authorized"] is False
    assert all("outcome" not in row for row in a["forecasts"])
    assert all(
        row["outcome_revealed_to_training"] is False
        for row in a["forecasts"]
        if row["status"] == "research_forecast"
    )


def test_null_signal_does_not_get_automatic_hmm_promotion():
    spec, sessions = fixture(null=True)
    result = evaluate_regime_protocol(spec, sessions)
    assert result["candidate_verdict"] in {"INCONCLUSIVE", "REJECTED"}
    assert result["strategy_promotion_authorized"] is False


def test_oos_label_permutation_does_not_change_pre_registered_forecasts():
    spec, sessions = fixture()
    spec = spec.model_copy(update={"folds": (spec.folds[0],)})
    first = evaluate_regime_protocol(spec, sessions)
    changed = deepcopy(sessions)
    for idx in range(spec.folds[0].test_start_idx, spec.folds[0].test_end_idx + 1):
        row = changed[idx]
        changed[idx] = row.model_copy(update={"outcome": 1 - row.outcome})
    second = evaluate_regime_protocol(spec, changed)
    assert first["forecasts"] == second["forecasts"]
    assert first["manifest_sha256"] != second["manifest_sha256"]
    assert first["scores"] != second["scores"]


def test_hmm_state_label_switching_cannot_change_probabilities():
    spec, rows = fixture()
    raw = np.array([row.features for row in rows[:180]], dtype=float)
    z = (raw - raw.mean(axis=0)) / np.maximum(raw.std(axis=0), 1e-6)
    model = _fit_hmm(z, spec.hmm_seed, spec.hmm_max_iter)
    swapped = permute_hmm_state_labels(model)
    p = q = None
    mapping = np.array([0.15, 0.8])
    for point in z:
        p = _filter_step(p, point, model)
        q = _filter_step(q, point, swapped)
        assert np.allclose(p[::-1], q, atol=1e-10)
        assert np.dot(p, mapping) == pytest.approx(np.dot(q, mapping[::-1]), abs=1e-10)


def test_unknown_fallback_on_insufficient_mature_labels():
    spec, sessions = fixture()
    spec = spec.model_copy(
        update={
            "min_labeled_train": 10000,
        }
    )
    result = evaluate_regime_protocol(spec, sessions)
    assert result["candidate_verdict"] == "INCONCLUSIVE"
    assert "unknown_regime_or_insufficient_training_evidence" in result["reason_codes"]
    assert all(row["hmm_status"] == "unknown" for row in result["folds"])
    assert result["n_oos_scored"] == 0
    assert result["broker_execution_allowed"] is False


def test_missing_test_decision_features_are_unknown_not_forward_filled():
    spec, rows = fixture()
    bad = deepcopy(rows)
    row = bad[201]
    bad[201] = row.model_copy(update={"features": (None, row.features[1])})
    report = evaluate_regime_protocol(spec, bad)
    one = next(x for x in report["forecasts"] if x["idx"] == 201)
    assert one["status"] == "UNKNOWN"
    assert one["hmm_p_event"] is None
    assert one["reason_code"] == "missing_decision_features"
    # Later fold trains across the missing earlier feature. Do not impute it:
    # that fold must fail closed rather than claim full OOS coverage.
    assert report["n_oos_scored"] == 28
    assert report["folds"][1]["hmm_status"] == "unknown"
    assert "missing_training_features" in report["folds"][1]["reason_codes"]
    assert report["candidate_verdict"] == "INCONCLUSIVE"
    assert report["evaluation_coverage"] < 1


def test_future_decision_feature_and_future_known_label_cannot_leak():
    spec, rows = fixture()
    future = deepcopy(rows)
    future[205] = future[205].model_copy(
        update={"feature_known_at": future[206].decision_at}
    )
    with pytest.raises(ValueError, match="feature first availability"):
        evaluate_regime_protocol(spec, future)
    early = deepcopy(rows)
    early[80] = early[80].model_copy(update={"label_known_at": early[81].decision_at})
    with pytest.raises(ValueError, match="before horizon maturity"):
        evaluate_regime_protocol(spec, early)
    # A label that is known AFTER the evaluation clock is not scoreable.
    delayed = deepcopy(rows)
    delayed[205] = delayed[205].model_copy(
        update={
            "label_known_at": (
                datetime.fromisoformat(spec.evaluation_asof) + timedelta(days=7)
            ).isoformat()
        }
    )
    result = evaluate_regime_protocol(spec, delayed)
    assert result["n_oos_scored"] == 59
    assert (
        next(x for x in result["forecasts"] if x["idx"] == 205)[
            "label_available_for_evaluation"
        ]
        is False
    )


def test_train_only_model_and_strict_horizon_embargo():
    spec, rows = fixture()
    not_purged = spec.model_dump()
    not_purged["folds"][0]["test_start_idx"] = (
        not_purged["folds"][0]["train_end_idx"] + 21
    )
    with pytest.raises(ValueError, match="embargo"):
        RegimeProtocol.model_validate(not_purged)
    changed = deepcopy(rows)
    # The model can never train on a purported later-received historical label.
    changed[100] = changed[100].model_copy(
        update={"label_known_at": changed[290].decision_at}
    )
    spec1 = spec.model_copy(update={"folds": (spec.folds[0],)})
    original = evaluate_regime_protocol(spec1, rows)
    revised = evaluate_regime_protocol(spec1, changed)
    assert revised["folds"][0]["matured_training_labels"] == (
        original["folds"][0]["matured_training_labels"] - 1
    )
    assert revised["manifest_sha256"] != original["manifest_sha256"]


@pytest.mark.parametrize(
    "change,pattern",
    [
        (lambda s: s.update(source_panel_sha256="bogus"), "panel SHA"),
        (lambda s: s.update(feature_names=("volatility", "volatility")), "duplicate"),
        (lambda s: s.update(bootstrap_resamples=5), "greater than or equal"),
        (lambda s: s.update(horizon_sessions=10), "Input should be 21"),
        (lambda s: s.update(registered_trials=0), "greater than or equal"),
        (lambda s: s.update(bootstrap_block_sessions=5), "greater than or equal"),
        (lambda s: s["folds"][1].update(test_start_idx=225), "embargo|overlap"),
    ],
)
def test_invalid_preregistered_protocol_cannot_evaluate(change, pattern):
    spec, _ = fixture()
    raw = spec.model_dump()
    change(raw)
    with pytest.raises(ValueError, match=pattern):
        RegimeProtocol.model_validate(raw)


def test_duplicate_session_and_missing_label_contract_rejected():
    spec, rows = fixture()
    dup = deepcopy(rows)
    dup[200] = dup[200].model_copy(update={"idx": 199})
    with pytest.raises(ValueError, match="consecutive"):
        evaluate_regime_protocol(spec, dup)
    missing = deepcopy(rows)
    missing[200] = missing[200].model_copy(update={"label_known_at": None})
    with pytest.raises(ValueError, match="must agree"):
        evaluate_regime_protocol(spec, missing)
