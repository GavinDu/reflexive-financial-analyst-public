"""Synthetic adversarial benchmark method, not evidence of actual alpha."""

from __future__ import annotations

from copy import deepcopy

import pytest
from pydantic import ValidationError

from reflexive.research.matched_fold_evaluation import (
    MatchedFoldExperiment,
    evaluate_matched_folds,
    evaluate_universe_stability,
    matched_fold_protocol_sha256,
)
from reflexive.research.research_splits import (
    HoldoutAccessLedger,
    make_research_data_split,
)


def spec(**edits):
    values = {
        "assets": ("GLD", "VOO", "TLT", "UUP", "BTC"),
        "source_panel_sha256": "a" * 64,
        "capacity_volume_source_sha256": "b" * 64,
        "data_split_manifest": make_research_data_split(
            split_id="rfa-split-2026q1",
            holdout_id="final-holdout-2026q1",
            source_panel_sha256="a" * 64,
            exploratory_start_idx=0,
            exploratory_end_idx=0,
            validation_start_idx=22,
            validation_end_idx=10000,
            holdout_start_idx=10022,
            holdout_end_idx=20000,
            registered_at="2026-01-01T12:00:00Z",
        ),
        "horizon_sessions": 21,
        "signal_execution_lag_sessions": 1,
        "registered_trials": 3,
        "commission_bps": 2.0,
        "spread_bps": 3.0,
        "slippage_bps": 3.0,
        "impact_bps": 2.0,
        "bootstrap_block_folds": 4,
        "bootstrap_resamples": 1000,
        "bootstrap_seed": 19,
        "min_oos_folds": 12,
    }
    values.update(edits)
    if (
        "source_panel_sha256" in edits
        and "data_split_manifest" not in edits
    ):
        split = values["data_split_manifest"]
        values["data_split_manifest"] = make_research_data_split(
            split_id=split.split_id,
            holdout_id=split.holdout_id,
            source_panel_sha256=values["source_panel_sha256"],
            exploratory_start_idx=split.exploratory_start_idx,
            exploratory_end_idx=split.exploratory_end_idx,
            validation_start_idx=split.validation_start_idx,
            validation_end_idx=split.validation_end_idx,
            holdout_start_idx=split.holdout_start_idx,
            holdout_end_idx=split.holdout_end_idx,
            registered_at=split.registered_at,
        )
    return MatchedFoldExperiment(**values)


def data(
    n=24, *, candidate=0.0, baseline=0.0, turnover=0.0,
    participation_rate=0.01,
):
    return [
        {
            "fold_id": f"synthetic-{i:03d}",
            # Last included train decision at i*21 uses an h=21 outcome;
            # its label finishes at i*21+21. The first OOS bar is >=+22.
            "train_end_idx": i * 21,
            "test_start_idx": i * 21 + 22,
            "test_end_idx": i * 21 + 42,
            "first_action_idx": i * 21 + 22,
            "model_scores": {
                "candidate": {
                    "gross_return": candidate,
                    "turnover": turnover,
                    "participation_rate": participation_rate,
                },
                **{
                    b: {
                        "gross_return": baseline,
                        "turnover": turnover,
                        "participation_rate": participation_rate,
                    }
                    for b in ("B0", "B1", "B2")
                },
            },
        }
        for i in range(n)
    ]


def test_synthetic_frozen_manifest_determinism_and_zero_alpha_no_lift():
    rows = data()
    original = deepcopy(rows)
    first = evaluate_matched_folds(spec(), rows)
    assert first == evaluate_matched_folds(spec(), rows)
    assert rows == original
    assert first["performance_verdict"] == "INCONCLUSIVE"
    # Flat gross returns with *zero* turnover incur exactly zero cost.
    assert first["per_model"]["candidate"]["mean_net_fold_return"] == pytest.approx(0.0)
    assert first["manifest_sha256"] != first["report_sha256"]
    assert not first["economic_lift_verified_on_original_market_data"]
    assert not first["broker_execution_allowed"]
    assert not first["promotion_authorized"]


def test_negative_control_cannot_magically_become_positive_lift():
    report = evaluate_matched_folds(spec(), data(candidate=-0.02))
    assert report["performance_verdict"] == "INCONCLUSIVE"
    assert report["modeled_paired_verdict"] == "NEGATIVE_MODELED_PAIRED_LIFT"
    assert "candidate_below_at_least_one_baseline" in report["reason_codes"]
    assert "original_pit_and_execution_returns_not_attested" in report["reason_codes"]


def test_informative_synthetic_fixture_is_descriptive_not_trade_authorization():
    report = evaluate_matched_folds(spec(), data(candidate=0.03))
    assert report["performance_verdict"] == "INCONCLUSIVE"
    assert report["modeled_paired_verdict"] == "POSITIVE_MODELED_PAIRED_LIFT"
    assert "synthetic_paired_net_lift_over_all_baselines" in report["reason_codes"]
    assert "original_pit_and_execution_returns_not_attested" in report["reason_codes"]
    assert report["fold_scores_independently_attested"] is False
    assert report["trial_registry_independently_attested"] is False
    assert report["broker_execution_allowed"] is False
    assert report["economic_lift_verified_on_original_market_data"] is False


def test_shuffle_control_with_no_mean_paired_edge_remains_inconclusive():
    rows = data()
    for i, fold in enumerate(rows):
        fold["model_scores"]["candidate"]["gross_return"] = 0.02 if i % 2 else -0.02
    result = evaluate_matched_folds(spec(), rows)
    assert result["performance_verdict"] == "INCONCLUSIVE"
    assert result["modeled_paired_verdict"] != "POSITIVE_MODELED_PAIRED_LIFT"
    assert not result["promotion_authorized"]


def test_costs_are_model_relative_and_change_the_verdict():
    rows = data(candidate=0.001, baseline=0.0)
    for row in rows:
        row["model_scores"]["candidate"]["turnover"] = 5.0
    result = evaluate_matched_folds(spec(), rows)
    assert result["performance_verdict"] == "INCONCLUSIVE"
    assert result["modeled_paired_verdict"] == "NEGATIVE_MODELED_PAIRED_LIFT"


def test_underpowered_fold_count_is_reported_not_positive():
    result = evaluate_matched_folds(spec(), data(n=5, candidate=0.10))
    assert result["performance_verdict"] == "INCONCLUSIVE"
    assert "too_few_matched_oos_folds" in result["reason_codes"]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda rows: rows[1].__setitem__("fold_id", rows[0]["fold_id"]),
        lambda rows: rows[1].__setitem__("test_start_idx", rows[0]["test_start_idx"]),
        lambda rows: rows[1].__setitem__("first_action_idx", rows[1]["train_end_idx"]),
        lambda rows: rows[1].__setitem__(
            "test_end_idx", rows[1]["test_start_idx"] + 20 - 1
        ),
        lambda rows: rows[1]["model_scores"].pop("B2"),
        lambda rows: rows[1]["model_scores"]["candidate"].__setitem__(
            "gross_return", float("nan")
        ),
        lambda rows: rows[1]["model_scores"]["candidate"].__setitem__("turnover", -1.0),
    ],
)
def test_bad_fold_or_missing_benchmark_is_not_ignored(mutate):
    rows = data()
    mutate(rows)
    with pytest.raises((ValueError, ValidationError)):
        evaluate_matched_folds(spec(), rows)


@pytest.mark.parametrize(
    "changes",
    [
        {"source_panel_sha256": "not-a-hash"},
        {"registered_trials": 0},
        {"registered_trials": "2"},
        {"bootstrap_resamples": 50},
        {"commission_bps": -1.0},
        {"spread_bps": float("nan")},
        {"horizon_sessions": 5},
        {"signal_execution_lag_sessions": 0},
        {"assets": ["GLD", "GLD"]},
    ],
)
def test_experiment_manifest_rejects_unverified_coercions(changes):
    with pytest.raises(ValidationError):
        spec(**changes)


def test_changed_costs_trial_count_or_panel_receipt_change_manifest_hash():
    rows = data()
    report = evaluate_matched_folds(spec(), rows)
    for changed in (
        {"source_panel_sha256": "b" * 64},
        {"impact_bps": 5.0},
        {"registered_trials": 7},
        {"signal_execution_lag_sessions": 2},
    ):
        new = spec(**changed)
        # For a 2-session lag, adjust the first-execution index so the
        # fixture is chronologically valid without touching return outcomes.
        value = deepcopy(rows)
        if new.signal_execution_lag_sessions == 2:
            for fold in value:
                fold["first_action_idx"] += 1
        other = evaluate_matched_folds(new, value)
        assert other["manifest_sha256"] != report["manifest_sha256"]


def test_identical_zero_alpha_with_nonzero_turnover_incur_costs_but_not_lift():
    report = evaluate_matched_folds(
        spec(), data(candidate=0.0, baseline=0.0, turnover=1.0)
    )
    assert report["performance_verdict"] == "INCONCLUSIVE"
    assert report["per_model"]["candidate"]["mean_net_fold_return"] < 0
    assert report["per_model"]["candidate"]["mean_net_fold_return"] == pytest.approx(
        -0.001
    )
    assert report["broker_execution_allowed"] is False


@pytest.mark.parametrize("candidate", [0.15, 5.0, 100.0])
def test_forged_huge_synthetic_fold_lift_never_becomes_tradable_alpha(candidate):
    # Arbitrary fabricated modeled folds with even overwhelming statistical
    # separation do not prove the data source, fills, or independent trials.
    input_rows = data(candidate=candidate, baseline=0.0)
    before = deepcopy(input_rows)
    scored = evaluate_matched_folds(spec(), input_rows)
    assert input_rows == before
    assert scored["modeled_paired_verdict"] == "POSITIVE_MODELED_PAIRED_LIFT"
    assert all(
        value["ci_lower"] > 0 for value in scored["paired_vs_baselines"].values()
    )
    assert scored["performance_verdict"] == "INCONCLUSIVE"
    assert scored["market_pit_provenance_attested"] is False
    assert scored["economic_lift_verified_on_original_market_data"] is False
    assert scored["promotion_authorized"] is False
    assert scored["broker_execution_allowed"] is False
    assert "original_pit_and_execution_returns_not_attested" in scored["reason_codes"]


def test_synced_source_sha_does_not_upgrade_to_original_pit_evidence():
    rows = data(candidate=0.03)
    a = evaluate_matched_folds(spec(source_panel_sha256="a" * 64), rows)
    b = evaluate_matched_folds(spec(source_panel_sha256="b" * 64), rows)
    assert a["manifest_sha256"] != b["manifest_sha256"]
    assert a["performance_verdict"] == b["performance_verdict"] == "INCONCLUSIVE"
    assert a["modeled_paired_verdict"] == b["modeled_paired_verdict"]
    assert not a["fold_scores_independently_attested"]
    assert not b["trial_registry_independently_attested"]


def test_unbounded_folds_refused_before_parsing_caller_records():
    # These intentionally malformed records must never enter Pydantic or the
    # moving-block resampler: the outer inventory budget must win first.
    with pytest.raises(ValueError, match="too many modeled matched"):
        evaluate_matched_folds(spec(), [{}] * 10001)


def test_bootstrap_work_budget_refuses_large_expensive_valid_spec(monkeypatch):
    import reflexive.research.matched_fold_evaluation as evaluation

    called = False

    def never_bootstrap(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("unbounded bootstrap was executed")

    monkeypatch.setattr(evaluation, "_paired_ci", never_bootstrap)
    with pytest.raises(ValueError, match="deterministic work budget"):
        evaluate_matched_folds(spec(bootstrap_resamples=100000), [{}] * 1000)
    assert called is False


def test_absurd_but_finite_gross_scores_are_not_valid_research_returns():
    rows = data(candidate=1e308)
    with pytest.raises(ValidationError, match="gross_return"):
        evaluate_matched_folds(spec(), rows)


def test_many_very_large_finite_fold_gains_cannot_overflow_equity_report():
    rows = data(n=80, candidate=1_000_000.0)
    with pytest.raises(ValueError, match="nonfinite compounded modeled OOS equity"):
        evaluate_matched_folds(spec(), rows)


def test_valid_bounded_fold_comparison_remains_finite_deterministic_and_no_trade():
    import math

    report = evaluate_matched_folds(spec(), data(n=24, candidate=100.0))
    assert report == evaluate_matched_folds(spec(), data(n=24, candidate=100.0))
    assert report["modeled_paired_verdict"] == "POSITIVE_MODELED_PAIRED_LIFT"
    assert report["performance_verdict"] == "INCONCLUSIVE"
    assert all(
        math.isfinite(metric)
        for model in report["per_model"].values()
        for metric in model.values()
    )
    assert all(
        math.isfinite(v)
        for paired in report["paired_vs_baselines"].values()
        for v in paired.values()
    )
    assert report["broker_execution_allowed"] is False
    assert report["promotion_authorized"] is False


def test_immature_horizon_labels_cannot_train_a_favorable_oos_candidate():
    """An apparent positive modeled bootstrap lift must not hide lookahead."""
    for missing_gap in (1, 5, 20, 21):
        rows = data(candidate=0.20, baseline=0.0)
        test_start = rows[0]["test_start_idx"]
        rows[0]["train_end_idx"] = test_start - missing_gap
        with pytest.raises(ValueError, match="immature forward training label"):
            evaluate_matched_folds(spec(), rows)


def test_strict_label_maturity_boundary_plus_one_is_accepted_but_not_alpha():
    rows = data(candidate=0.03, baseline=0.0)
    for row in rows:
        assert row["train_end_idx"] + 21 < row["test_start_idx"]
    report = evaluate_matched_folds(spec(), rows)
    assert report["strict_forward_label_horizon_embargo_checked"] is True
    assert report["training_label_maturity_verified_from_original_source"] is False
    assert report["modeled_paired_verdict"] == "POSITIVE_MODELED_PAIRED_LIFT"
    assert report["performance_verdict"] == "INCONCLUSIVE"
    assert report["broker_execution_allowed"] is False
    assert report["promotion_authorized"] is False


def test_mature_label_does_not_relax_execution_lag_or_oos_overlap():
    rows = data()
    rows[0]["first_action_idx"] = rows[0]["test_start_idx"] - 1
    with pytest.raises(ValueError, match="signal/execution leakage"):
        evaluate_matched_folds(spec(), rows)
    rows = data()
    rows[1]["test_start_idx"] = rows[0]["test_end_idx"]
    with pytest.raises(ValueError):
        evaluate_matched_folds(spec(), rows)


def _registered_trial_manifest(*, count=3, panel="a" * 64):
    from hashlib import sha256

    from reflexive.research.trial_registry import make_trial_family_manifest

    return make_trial_family_manifest(
        family_id="momentum-family-2026q1",
        hypothesis_family="cross-asset momentum",
        primary_metric="net_21_session_return",
        source_panel_sha256=panel,
        registered_at="2026-01-02T12:00:00Z",
        first_holdout_access_at="2026-01-05T12:00:00Z",
        trials=[
            {
                "trial_id": f"candidate-{i}",
                "parameter_sha256": sha256(f"params-{i}".encode()).hexdigest(),
                "source_panel_sha256": panel,
                "registered_at": "2026-01-01T12:00:00Z",
            }
            for i in range(count)
        ],
    )


def test_multiple_testing_correction_is_bound_to_enumerated_trial_family():
    manifest = _registered_trial_manifest()
    report = evaluate_matched_folds(
        spec(), data(candidate=0.03), trial_family_manifest=manifest
    )
    assert report["trial_family_manifest_verified"] is True
    assert report["trial_family_manifest_sha256"] == manifest.manifest_sha256
    assert report["trial_count_used_for_correction"] == 3
    assert report["multiple_testing_family"] == {
        "baseline_comparisons": 3,
        "declared_candidate_trials": 3,
        "adjustment": "Bonferroni",
        "familywise_alpha": 0.05,
        "per_comparison_alpha": pytest.approx(0.05 / 9),
    }
    assert report["trial_family_completeness_independently_attested"] is False
    assert report["performance_verdict"] == "INCONCLUSIVE"
    assert report["promotion_authorized"] is False


def test_oos_evaluation_rejects_trial_count_or_panel_mismatch():
    with pytest.raises(ValueError, match="registered trial count differs"):
        evaluate_matched_folds(
            spec(), data(), trial_family_manifest=_registered_trial_manifest(count=2)
        )
    with pytest.raises(ValueError, match="source panel differs"):
        evaluate_matched_folds(
            spec(),
            data(),
            trial_family_manifest=_registered_trial_manifest(panel="b" * 64),
        )


def test_oos_report_discloses_self_declared_trial_count_without_manifest():
    report = evaluate_matched_folds(spec(), data())
    assert report["trial_family_manifest_verified"] is False
    assert report["trial_family_manifest_sha256"] is None
    assert "trial_family_manifest_missing" in report["reason_codes"]
    assert report["trial_count_used_for_correction"] == spec().registered_trials
    assert report["performance_verdict"] == "INCONCLUSIVE"


def test_validation_evaluation_cannot_read_final_holdout_indices():
    fold = data(n=1)[0]
    fold["test_start_idx"] = 10022
    fold["test_end_idx"] = 10042
    fold["first_action_idx"] = 10023
    with pytest.raises(ValueError, match="outside its declared research split"):
        evaluate_matched_folds(spec(), [fold])


def test_final_holdout_requires_one_shot_registered_access_receipt(tmp_path):
    experiment = spec(evaluation_role="final_holdout")
    trial_manifest = _registered_trial_manifest()
    protocol_sha256 = matched_fold_protocol_sha256(experiment, trial_manifest)
    ledger = HoldoutAccessLedger(tmp_path / "holdout-access.sqlite3")
    receipt = ledger.record_access(
        split=experiment.data_split_manifest,
        protocol_sha256=protocol_sha256,
        accessed_at="2026-01-05T12:00:00Z",
        purpose="single final holdout evaluation",
    )
    fold = {
        "fold_id": "final-holdout",
        "train_end_idx": 10000,
        "test_start_idx": 10022,
        "test_end_idx": 10042,
        "first_action_idx": 10023,
        "model_scores": {
            "candidate": {"gross_return": 0.02, "turnover": 0.1, "participation_rate": 0.01},
            "B0": {"gross_return": 0.01, "turnover": 0.1, "participation_rate": 0.01},
            "B1": {"gross_return": 0.01, "turnover": 0.1, "participation_rate": 0.01},
            "B2": {"gross_return": 0.01, "turnover": 0.1, "participation_rate": 0.01},
        },
    }
    report = evaluate_matched_folds(
        experiment,
        [fold],
        trial_family_manifest=trial_manifest,
        holdout_access_receipt=receipt,
        holdout_access_ledger=ledger,
    )
    assert report["evaluation_role"] == "final_holdout"
    assert report["final_holdout_access_registered"] is True
    assert report["final_holdout_untouched"] is False
    assert report["holdout_access_receipt_sha256"] == receipt.receipt_sha256
    assert report["performance_verdict"] == "INCONCLUSIVE"
    assert report["promotion_authorized"] is False

    with pytest.raises(PermissionError, match="already been accessed"):
        ledger.record_access(
            split=experiment.data_split_manifest,
            protocol_sha256=protocol_sha256,
            accessed_at="2026-01-06T12:00:00Z",
            purpose="repeat final holdout evaluation",
        )


def test_final_holdout_rejects_missing_or_wrong_protocol_access_receipt(tmp_path):
    experiment = spec(evaluation_role="final_holdout")
    trial_manifest = _registered_trial_manifest()
    fold = {
        "fold_id": "final-holdout",
        "train_end_idx": 10000,
        "test_start_idx": 10022,
        "test_end_idx": 10042,
        "first_action_idx": 10023,
        "model_scores": {
            "candidate": {"gross_return": 0.02, "turnover": 0.1, "participation_rate": 0.01},
            "B0": {"gross_return": 0.01, "turnover": 0.1, "participation_rate": 0.01},
            "B1": {"gross_return": 0.01, "turnover": 0.1, "participation_rate": 0.01},
            "B2": {"gross_return": 0.01, "turnover": 0.1, "participation_rate": 0.01},
        },
    }
    with pytest.raises(PermissionError, match="one-shot access receipt"):
        evaluate_matched_folds(
            experiment, [fold], trial_family_manifest=trial_manifest
        )

    ledger = HoldoutAccessLedger(tmp_path / "wrong-protocol.sqlite3")
    receipt = ledger.record_access(
        split=experiment.data_split_manifest,
        protocol_sha256="f" * 64,
        accessed_at="2026-01-05T12:00:00Z",
        purpose="mismatched protocol",
    )
    with pytest.raises(PermissionError, match="does not match frozen protocol"):
        evaluate_matched_folds(
            experiment,
            [fold],
            trial_family_manifest=trial_manifest,
            holdout_access_receipt=receipt,
            holdout_access_ledger=ledger,
        )


def test_cost_sensitivity_reports_lifts_across_predeclared_cost_multipliers():
    report = evaluate_matched_folds(
        spec(), data(candidate=0.03, baseline=0.01, turnover=0.1)
    )
    scenarios = report["cost_sensitivity"]
    assert [item["cost_multiplier"] for item in scenarios] == [0.5, 1.0, 1.5, 2.0]
    assert [item["effective_total_cost_bps"] for item in scenarios] == [
        5.0, 10.0, 15.0, 20.0
    ]
    for item in scenarios:
        assert all(
            lift > 0.0
            for lift in item["paired_mean_lift_vs_baseline"].values()
        )


def test_capacity_assumptions_are_reported_and_breaches_are_explicit():
    within_limit = evaluate_matched_folds(
        spec(max_participation_rate=0.05), data(participation_rate=0.03)
    )
    assert within_limit["capacity_assessment"]["verdict"] == "WITHIN_DECLARED_LIMIT"
    assert within_limit["capacity_assessment"]["volume_source_independently_attested"] is False

    breached = evaluate_matched_folds(
        spec(max_participation_rate=0.05), data(participation_rate=0.10)
    )
    assert breached["capacity_assessment"]["verdict"] == "FAIL"
    assert breached["capacity_assessment"]["breach_count"] == 24 * 4
    assert "modeled_capacity_limit_exceeded" in breached["reason_codes"]
    assert breached["promotion_authorized"] is False


def test_cost_sensitivity_requires_base_cost_and_sorted_unique_multipliers():
    with pytest.raises(ValidationError, match="include 1.0"):
        spec(cost_sensitivity_multipliers=(0.5, 1.5, 2.0))
    with pytest.raises(ValidationError, match="unique, positive, sorted"):
        spec(cost_sensitivity_multipliers=(0.5, 1.0, 1.0, 2.0))
    with pytest.raises(ValidationError, match="unique, positive, sorted"):
        spec(cost_sensitivity_multipliers=(0.5, 1.0, 10.1))


def test_final_holdout_rejects_receipt_not_recorded_in_supplied_ledger(tmp_path):
    experiment = spec(evaluation_role="final_holdout")
    trial_manifest = _registered_trial_manifest()
    protocol_sha256 = matched_fold_protocol_sha256(experiment, trial_manifest)
    receipt_ledger = HoldoutAccessLedger(tmp_path / "receipt.sqlite3")
    receipt = receipt_ledger.record_access(
        split=experiment.data_split_manifest,
        protocol_sha256=protocol_sha256,
        accessed_at="2026-01-05T12:00:00Z",
        purpose="single final holdout evaluation",
    )
    empty_ledger = HoldoutAccessLedger(tmp_path / "empty.sqlite3")
    fold = {
        "fold_id": "final-holdout",
        "train_end_idx": 10000,
        "test_start_idx": 10022,
        "test_end_idx": 10042,
        "first_action_idx": 10023,
        "model_scores": {
            "candidate": {"gross_return": 0.02, "turnover": 0.1, "participation_rate": 0.01},
            "B0": {"gross_return": 0.01, "turnover": 0.1, "participation_rate": 0.01},
            "B1": {"gross_return": 0.01, "turnover": 0.1, "participation_rate": 0.01},
            "B2": {"gross_return": 0.01, "turnover": 0.1, "participation_rate": 0.01},
        },
    }
    with pytest.raises(PermissionError, match="absent from durable ledger"):
        evaluate_matched_folds(
            experiment,
            [fold],
            trial_family_manifest=trial_manifest,
            holdout_access_receipt=receipt,
            holdout_access_ledger=empty_ledger,
        )


def test_universe_stability_requires_positive_lift_cost_and_capacity_across_universes():
    first = evaluate_matched_folds(
        spec(assets=("GLD", "VOO")),
        data(candidate=0.03, baseline=0.01, turnover=0.1),
    )
    second = evaluate_matched_folds(
        spec(assets=("TLT", "UUP")),
        data(candidate=0.03, baseline=0.01, turnover=0.1),
    )
    result = evaluate_universe_stability([first, second])
    assert result["universe_count"] == 2
    assert result["stability_verdict"] == "POSITIVE_ACROSS_DECLARED_UNIVERSES"
    assert result["performance_verdict"] == "INCONCLUSIVE"
    assert result["promotion_authorized"] is False
    assert result["broker_execution_allowed"] is False


def test_universe_stability_fails_on_one_universe_negative_or_duplicate():
    positive = evaluate_matched_folds(
        spec(assets=("GLD", "VOO")), data(candidate=0.03, baseline=0.01)
    )
    negative = evaluate_matched_folds(
        spec(assets=("TLT", "UUP")), data(candidate=-0.02, baseline=0.01)
    )
    result = evaluate_universe_stability([positive, negative])
    assert result["stability_verdict"] == "NOT_ROBUST_ACROSS_DECLARED_UNIVERSES"
    with pytest.raises(ValueError, match="duplicate universe"):
        evaluate_universe_stability([positive, positive])
