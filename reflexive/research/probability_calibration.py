"""Point-in-time binary forecast diagnostics and honest holdout calibration.

A calibration report is research evidence, NOT trade authorization. The fitter
only uses labels that were already observable at the first holdout forecast.
All evaluation metrics are measured on a disjoint later chronological holdout.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit


def _utc(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if pd.isna(ts) or ts.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware and valid")
    return ts.tz_convert("UTC")


def brier_decomposition(probabilities, outcomes, bins: int = 10) -> dict:
    """Exact Murphy Brier decomposition, grouping by distinct forecast values.

    Reliability - resolution + uncertainty = Brier exactly (up to numerical
    error) when each group contains identical predicted probabilities.
    ECE is independently estimated using equal-width bins and is diagnostic.
    """
    # This is a public-facing research metric, not a permissive CSV parser.
    # np.asarray(..., dtype=float) silently promotes "0.9" and True to
    # credible quantitative observations, bypassing the typed ledger.
    raw_p, raw_y = np.asarray(probabilities), np.asarray(outcomes)
    if (
        type(bins) is not int
        or not 2 <= bins <= 1000
        or raw_p.ndim != 1
        or raw_y.shape != raw_p.shape
        or not len(raw_p)
        or raw_p.dtype.kind not in "iuf"
        or raw_y.dtype.kind not in "iuf"
    ):
        raise ValueError("invalid binary probabilities, labels, or bins")
    try:
        p = np.asarray(raw_p, dtype=float)
        y = np.asarray(raw_y, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("invalid binary probabilities, labels, or bins") from exc
    if (
        not np.isfinite(p).all()
        or not np.isfinite(y).all()
        or (p < 0).any()
        or (p > 1).any()
        or not np.isin(y, [0.0, 1.0]).all()
    ):
        raise ValueError("invalid binary probabilities, labels, or bins")
    n = len(p)
    base = float(y.mean())
    reliability = resolution = 0.0
    for val in np.unique(p):
        subset = y[p == val]
        fraction = len(subset) / n
        empirical = float(subset.mean())
        reliability += fraction * (float(val) - empirical) ** 2
        resolution += fraction * (empirical - base) ** 2
    uncertainty = base * (1.0 - base)
    brier = float(np.mean((p - y) ** 2))
    assigned = np.minimum((p * bins).astype(int), bins - 1)
    ece = 0.0
    bucket_counts = []
    for i in range(bins):
        mask = assigned == i
        if mask.any():
            ece += float(mask.mean() * abs(float(y[mask].mean() - p[mask].mean())))
        bucket_counts.append(int(mask.sum()))
    return {
        "n": n,
        "base_rate": base,
        "brier": brier,
        "reliability": float(reliability),
        "resolution": float(resolution),
        "uncertainty": float(uncertainty),
        "murphy_residual": float(brier - (reliability - resolution + uncertainty)),
        "ece_equal_width": ece,
        "bin_counts": bucket_counts,
        "log_loss": float(
            -np.mean(
                y * np.log(np.clip(p, 1e-12, 1.0))
                + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1.0))
            )
        ),
    }


def _fit_platt(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Regularized logistic calibration of existing logit-like forecast scores."""
    x = (scores - scores.mean()) / max(scores.std(), 1e-8)
    y = labels

    def objective(ab):
        probability = np.clip(expit(ab[0] * x + ab[1]), 1e-12, 1 - 1e-12)
        nll = -np.mean(y * np.log(probability) + (1 - y) * np.log(1 - probability))
        return float(nll + 0.01 * ab[0] ** 2)

    fit = minimize(
        objective,
        [0.0, float(np.log(y.mean() / (1 - y.mean())))],
        method="L-BFGS-B",
        bounds=[(-20.0, 20.0), (-20.0, 20.0)],
    )
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError("Platt optimization failed: cannot attest calibration")
    return float(fit.x[0]), float(fit.x[1])


def _validated_records(records: list[dict]) -> list[tuple]:
    """Validate timestamped forecast/label evidence once for all evaluators."""
    if not isinstance(records, list):
        raise TypeError("calibration records must be an array of observations")
    if not all(isinstance(row, dict) for row in records):
        raise TypeError("calibration records must contain mapping observations")
    parsed = []
    for row in records:
        # The local ledger identifies forecasts that were first recorded
        # after their outcome. Even a perfect synthetic holdout cannot turn
        # retrospective evidence into an ex-ante forecast.
        retrospective = row.get("recorded_after_outcome", False)
        if type(retrospective) is not bool:
            raise ValueError("recorded_after_outcome must be a strict boolean")
        if retrospective:
            raise ValueError(
                "retrospective forecast evidence is ineligible for calibration"
            )
        issue = _utc(row["issued_at"])
        available = _utc(row["label_available_at"])
        # Do not silently turn an LLM-provided text probability, boolean or
        # unbounded numeric into a measured forecast score.
        score_raw = row["score"]
        if isinstance(score_raw, bool) or not isinstance(score_raw, (int, float)):
            raise ValueError("forecast score must be typed finite numeric evidence")
        try:
            score = float(score_raw)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(
                "forecast score must be typed finite numeric evidence"
            ) from exc
        outcome_raw = row["outcome"]
        if (
            isinstance(outcome_raw, bool)
            or not isinstance(outcome_raw, (int, float))
            or outcome_raw not in (0, 1, 0.0, 1.0)
        ):
            raise ValueError("outcome must be exactly binary numeric evidence")
        outcome = int(outcome_raw)
        if not np.isfinite(score) or available <= issue:
            raise ValueError("invalid score/outcome or leaked label timestamp")
        regime = row.get("regime", "unclassified")
        if not isinstance(regime, str) or not regime.strip():
            raise ValueError("regime must be an explicit nonblank label")
        case_id = row.get("case_id", "")
        if "case_id" in row and (not isinstance(case_id, str) or not case_id.strip()):
            raise ValueError("event case_id must be a nonblank string")
        # Absent case identity is retained as an explicitly incomplete
        # *descriptive* sample. It must never receive positive OOS eligibility.
        parsed.append((issue, available, score, outcome, regime, case_id))
    parsed.sort(key=lambda x: x[0])
    if len({x[0] for x in parsed}) != len(parsed):
        raise ValueError(
            "duplicate forecast issue timestamps: define unique forecast cohort"
        )
    # Distinct issuance times do not make observations of the SAME event
    # independent. When supplied, case_id must be unique across folds.
    event_keys = [x[5] for x in parsed if x[5]]
    if len(set(event_keys)) != len(event_keys):
        raise ValueError("duplicate event case_id requires clustered OOS protocol")
    return parsed


def chronological_calibration(
    records: list[dict],
    *,
    train_fraction: float = 0.7,
    min_train: int = 80,
    min_test: int = 40,
    min_class_count: int = 10,
    min_brier_skill: float = 0.0,
) -> dict:
    """Fit only on past labeled examples and assess a chronological holdout.

    records: issued_at, label_available_at, score, outcome (0/1), optional
    regime and case_id. All times must include UTC offsets. Score is NOT
    interpreted as a probability and must not contain post-outcome features.
    """
    if (
        type(train_fraction) not in (float, int)
        or not np.isfinite(train_fraction)
        or not 0.4 <= train_fraction <= 0.9
    ):
        raise ValueError("train_fraction outside validated range")
    if (
        any(type(k) is not int for k in (min_train, min_test, min_class_count))
        or min_train < 10
        or min_test < 10
        or min_class_count < 2
    ):
        raise ValueError("minimum samples must be positive and meaningful")
    if (
        type(min_brier_skill) not in (float, int)
        or not np.isfinite(min_brier_skill)
        or not 0 <= min_brier_skill <= 1
    ):
        raise ValueError("invalid minimum Brier skill threshold")
    parsed = _validated_records(records)
    if len(parsed) < min_train + min_test:
        return {
            "status": "insufficient_evidence",
            "calibration_eligible": False,
            "reason_codes": ["too_few_forecasts"],
            "n": len(parsed),
        }
    boundary = max(1, int(len(parsed) * train_fraction))
    t0 = parsed[boundary][0]
    # At an identical timestamp the label and next forecast have unknown
    # causal ordering. This is not verified prior information.
    training = [r for r in parsed[:boundary] if r[1] < t0]
    test = parsed[boundary:]
    reasons = []
    if any(not row[5] for row in parsed):
        reasons.append("missing_event_identity_for_independent_oos")
    if len(training) < min_train:
        reasons.append("too_few_time_eligible_training_labels")
    if len(test) < min_test:
        reasons.append("too_few_holdout_forecasts")
    y_train = np.array([x[3] for x in training], dtype=float)
    if (
        len(y_train)
        and min(int(y_train.sum()), len(y_train) - int(y_train.sum())) < min_class_count
    ):
        reasons.append("insufficient_training_class_balance")
    if reasons:
        return {
            "status": "insufficient_evidence",
            "calibration_eligible": False,
            "reason_codes": reasons,
            "n": len(parsed),
            "n_time_eligible_train": len(training),
            "n_holdout": len(test),
        }
    x_train = np.array([x[2] for x in training], dtype=float)
    x_test = np.array([x[2] for x in test], dtype=float)
    y_test = np.array([x[3] for x in test], dtype=float)
    slope, intercept = _fit_platt(x_train, y_train)
    mean, std = float(x_train.mean()), max(float(x_train.std()), 1e-8)
    p = expit(slope * ((x_test - mean) / std) + intercept)
    base = float(y_train.mean())
    metrics = brier_decomposition(p, y_test)
    base_brier = float(np.mean((y_test - base) ** 2))
    skill = float(1 - metrics["brier"] / base_brier) if base_brier > 0 else float("nan")
    if not np.isfinite(skill) or skill <= min_brier_skill:
        reasons.append("no_holdout_brier_skill_over_prior_base_rate")
    # Report per-regime sample size; do not label low-coverage groups validated.
    regimes = sorted({x[4] for x in test})
    regime_scores = {}
    for state in regimes:
        mask = np.array([x[4] == state for x in test], dtype=bool)
        regime_scores[state] = {
            "n": int(mask.sum()),
            "brier": float(np.mean((p[mask] - y_test[mask]) ** 2)),
            "sufficient_sample": bool(mask.sum() >= min_test),
        }
    return {
        "status": "holdout_pass" if not reasons else "holdout_failed",
        "calibration_eligible": not reasons,
        "reason_codes": reasons or ["positive_holdout_brier_skill"],
        "method": "regularized_platt_chronological_one_holdout",
        "model": {
            "slope": slope,
            "intercept": intercept,
            "score_mean": mean,
            "score_std": std,
        },
        "n": len(parsed),
        "n_time_eligible_train": len(training),
        "n_holdout": len(test),
        "first_holdout_issued_at": t0.isoformat(),
        "last_holdout_issued_at": test[-1][0].isoformat(),
        "training_prior": base,
        "holdout_baseline_brier": base_brier,
        "holdout_brier_skill": skill,
        "holdout": metrics,
        "regimes": regime_scores,
        "limitations": [
            "Single chronological holdout: use repeated nested rolling folds for promotion.",
            "Scores and outcome labels require independent point-in-time provenance.",
            "Selection, model-family multiplicity and market deployment drift untested.",
            "Research-only: no brokerage authorization or model promotion.",
        ],
        "promotion_authorized": False,
        "broker_execution_allowed": False,
    }


def rolling_origin_calibration(
    records: list[dict],
    *,
    min_train: int = 80,
    test_size: int = 20,
    min_class_count: int = 10,
    min_folds: int = 8,
    min_regime_n: int = 40,
    min_brier_skill: float = 0.0,
    n_boot: int = 1000,
) -> dict:
    """Walk-forward calibrated reliability without overlapping holdout folds.

    The Platt parameters are re-estimated using only forecasts whose labels
    were available BEFORE each next fold. Never select a model or threshold
    based on the final evaluation fold. Bootstrap tests paired, chronological
    per-fold Brier differences, with an INCONCLUSIVE verdict when low-powered.
    """
    from .baselines import paired_block_bootstrap

    if (
        any(
            type(k) is not int
            for k in (
                min_train,
                test_size,
                min_folds,
                min_regime_n,
                min_class_count,
                n_boot,
            )
        )
        or min_train < 20
        or test_size < 5
        or min_folds < 3
        or min_regime_n < 1
        or min_class_count < 2
        or not 1 <= n_boot <= 100_000
        or type(min_brier_skill) not in (float, int)
        or not np.isfinite(min_brier_skill)
        or not 0 <= min_brier_skill <= 1
    ):
        raise ValueError("invalid rolling calibration sample requirements")
    parsed = _validated_records(records)
    folds = []
    predictions = []
    if len(parsed) < min_train + test_size:
        return {
            "status": "insufficient_evidence",
            "calibration_eligible": False,
            "reason_codes": ["too_few_forecasts"],
            "n": len(parsed),
        }
    fold_starts = list(range(min_train, len(parsed) - test_size + 1, test_size))
    # A partial final holdout cannot be silently discarded: its outcomes
    # may contain the model's worst errors. A preregistered roll-forward
    # protocol is required to intentionally defer it.
    n_unscored = len(parsed) - min_train - len(fold_starts) * test_size
    for start in fold_starts:
        now = parsed[start][0]
        # No same-timestamp source ordering has been attested; require
        # the source label to have matured strictly before this fold.
        available = [x for x in parsed[:start] if x[1] < now]
        if len(available) < min_train:
            folds.append(
                {
                    "first_holdout_issued_at": now.isoformat(),
                    "status": "insufficient_time_eligible_labels",
                    "n_training": len(available),
                }
            )
            continue
        train_labels = np.asarray([x[3] for x in available], dtype=float)
        if (
            min(int(train_labels.sum()), len(train_labels) - int(train_labels.sum()))
            < min_class_count
        ):
            folds.append(
                {
                    "first_holdout_issued_at": now.isoformat(),
                    "status": "insufficient_class_balance",
                    "n_training": len(available),
                }
            )
            continue
        train_scores = np.asarray([x[2] for x in available], dtype=float)
        test = parsed[start : start + test_size]
        slope, intercept = _fit_platt(train_scores, train_labels)
        center = float(train_scores.mean())
        scale = max(float(train_scores.std()), 1e-8)
        prob = expit(
            slope * ((np.asarray([x[2] for x in test]) - center) / scale) + intercept
        )
        true = np.asarray([x[3] for x in test], dtype=float)
        prior = float(train_labels.mean())
        score = float(np.mean((prob - true) ** 2))
        reference = float(np.mean((prior - true) ** 2))
        folds.append(
            {
                "first_holdout_issued_at": now.isoformat(),
                "last_holdout_issued_at": test[-1][0].isoformat(),
                "status": "evaluated",
                "n_training": len(available),
                "n_holdout": len(test),
                "brier": score,
                "base_rate_brier": reference,
                "paired_improvement": reference - score,
            }
        )
        predictions.extend(
            (float(p), float(t), float(prior), item[4])
            for p, t, item in zip(prob, true, test)
        )
    valid = [f for f in folds if f["status"] == "evaluated"]
    n_skipped = len(folds) - len(valid)
    reasons = []
    if any(not row[5] for row in parsed):
        reasons.append("missing_event_identity_for_independent_oos")
    if len(valid) < min_folds:
        reasons.append("too_few_valid_rolling_folds")
    # Discarding unavailable-label or class-imbalanced folds while scoring
    # only later winners is outcome-dependent selection. Every scheduled
    # fold must be accounted for; a skipped fold makes this trial incomplete.
    if n_skipped:
        reasons.append("incomplete_chronological_fold_coverage")
    if n_unscored:
        reasons.append("incomplete_final_holdout_fold")
    # A tiny simulation may be useful for smoke tests but cannot justify
    # statistical eligibility with unreliable tail quantiles.
    if n_boot < 200:
        reasons.append("too_few_bootstrap_replicates_for_inference")
    if not predictions:
        return {
            "status": "insufficient_evidence",
            "calibration_eligible": False,
            "reason_codes": reasons or ["no_valid_rolling_folds"],
            "n": len(parsed),
            "n_valid_folds": 0,
            "n_scheduled_folds": len(folds),
            "n_skipped_folds": n_skipped,
            "n_unscored_forecasts": n_unscored,
            "folds": folds,
            "promotion_authorized": False,
            "broker_execution_allowed": False,
        }
    p, y, base = (np.asarray([x[i] for x in predictions]) for i in (0, 1, 2))
    metrics = brier_decomposition(p, y)
    base_brier = float(np.mean((base - y) ** 2))
    skill = 1 - metrics["brier"] / base_brier if base_brier > 0 else float("nan")
    fold_diffs = np.asarray([f["paired_improvement"] for f in valid])
    ci = paired_block_bootstrap(
        fold_diffs, block=min(4, max(1, len(valid) // 2)), n_boot=n_boot, seed=0
    )
    if ci["verdict"] != "BETTER" or not np.isfinite(skill) or skill <= min_brier_skill:
        reasons.append("no_significant_paired_brier_improvement")
    regimes = {}
    for regime in sorted({x[3] for x in predictions}):
        mask = np.asarray([x[3] == regime for x in predictions])
        group_brier = float(np.mean((p[mask] - y[mask]) ** 2))
        group_base = float(np.mean((base[mask] - y[mask]) ** 2))
        coverage = int(mask.sum())
        group_skill = 1 - group_brier / group_base if group_base else float("nan")
        regimes[regime] = {
            "n": coverage,
            "brier": group_brier,
            "base_rate_brier": group_base,
            "brier_skill": group_skill,
            "adequate": coverage >= min_regime_n
            and np.isfinite(group_skill)
            and group_skill > min_brier_skill,
        }
        if not regimes[regime]["adequate"]:
            reasons.append("regime_coverage_or_skill_failed")
    return {
        "status": "rolling_holdout_pass" if not reasons else "inconclusive_or_failed",
        "calibration_eligible": not reasons,
        "reason_codes": sorted(set(reasons)) or ["rolling_skill_and_coverage_passed"],
        "method": "regularized_platt_rolling_origin",
        "n": len(parsed),
        "n_valid_folds": len(valid),
        "n_scheduled_folds": len(folds),
        "n_skipped_folds": n_skipped,
        "n_unscored_forecasts": n_unscored,
        "n_holdout_predictions": len(predictions),
        "folds": folds,
        "holdout": metrics,
        "holdout_baseline_brier": base_brier,
        "holdout_brier_skill": float(skill),
        "paired_block_bootstrap": ci,
        "regimes": regimes,
        "limitations": [
            "Not a nested hyperparameter or model-selection validation.",
            "Source scores and outcome labels require independent bitemporal proof.",
            "Strong tail-dependence, data snooping and deploy-time drift are not resolved.",
            "Every scheduled holdout must be evaluated: skipped or trailing folds fail the screen.",
        ],
        "promotion_authorized": False,
        "broker_execution_allowed": False,
    }
