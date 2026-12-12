"""Falsifiable two-state HMM versus transparent baseline experiment.

Research only: source/vintage claims are self-declared, the label generator
is not audited, and no regime result is eligible for allocation or trading.
All train scalers, hidden states and outcome mapping are fitted PRE-FOLD only.
CPython 3.13; no dynamic broker imports or network/LLM access.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import UTC, datetime
from itertools import pairwise
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.optimize import minimize
from scipy.special import expit, logsumexp


def _clock(text: str) -> datetime:
    if not isinstance(text, str):
        raise TypeError("experiment clock must be a string")
    if "Z" in text[:-1]:
        raise ValueError("regime clock contains embedded Z")
    try:
        value = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError("invalid experiment clock") from exc
    if value.tzinfo is None:
        raise ValueError("regime experiment needs UTC-offset clocks")
    return value.astimezone(UTC)


def _digest(data: object) -> str:
    body = json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


class SessionEvidence(BaseModel):
    """Source is alleged PIT, not independently attested."""

    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )
    idx: int = Field(ge=0)
    decision_at: str
    feature_known_at: str
    features: tuple[float | None, ...]
    outcome: Literal[0, 1] | None = None
    label_known_at: str | None = None

    @model_validator(mode="after")
    def clocks(self):
        if _clock(self.feature_known_at) > _clock(self.decision_at):
            raise ValueError("feature first availability after decision: lookahead")
        if (self.outcome is None) != (self.label_known_at is None):
            raise ValueError("missing outcome and label availability must agree")
        if self.label_known_at is not None and _clock(self.label_known_at) <= _clock(
            self.decision_at
        ):
            raise ValueError("outcome label predates prediction decision")
        return self


class RegimeFold(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    name: str = Field(min_length=1, max_length=64)
    train_end_idx: int = Field(ge=1)
    test_start_idx: int = Field(ge=1)
    test_end_idx: int = Field(ge=1)


class RegimeProtocol(BaseModel):
    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )
    schema_version: Literal["rfa/regime-protocol/1"] = "rfa/regime-protocol/1"
    source_panel_sha256: str
    source_revision: str = Field(min_length=1)
    calendar_version: str = Field(min_length=1)
    feature_names: tuple[str, ...] = Field(min_length=2, max_length=8)
    ontology: Literal["forward_21_session_drawdown_at_least_5pct"]
    horizon_sessions: Literal[21] = 21
    evaluation_asof: str
    registered_trials: int = Field(ge=1, le=100)
    hmm_seed: int = Field(ge=0, le=2**32 - 1)
    hmm_max_iter: int = Field(ge=5, le=60)
    min_labeled_train: int = Field(ge=24, le=100000)
    min_oos_labeled: int = Field(ge=20, le=100000)
    min_oos_coverage: float = Field(ge=0.8, le=1.0)
    bootstrap_seed: int = Field(ge=0, le=2**32 - 1)
    bootstrap_resamples: int = Field(ge=1000, le=10000)
    bootstrap_block_sessions: int = Field(ge=21, le=100)
    folds: tuple[RegimeFold, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_contract(self):
        if not re.fullmatch("[a-f0-9]{64}", self.source_panel_sha256):
            raise ValueError("unrecognized input panel SHA")
        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("duplicate regime feature")
        if any(
            not re.fullmatch("[A-Za-z][A-Za-z0-9_]{0,63}", x)
            for x in self.feature_names
        ):
            raise ValueError("invalid feature name")
        _clock(self.evaluation_asof)
        previous_end = -1
        names = set()
        for fold in self.folds:
            if fold.name in names:
                raise ValueError("duplicate regime fold")
            names.add(fold.name)
            if (
                fold.test_start_idx <= fold.train_end_idx + self.horizon_sessions
                or fold.test_start_idx > fold.test_end_idx
                or fold.test_start_idx <= previous_end
            ):
                raise ValueError("regime horizon embargo or OOS fold overlap")
            previous_end = fold.test_end_idx
        return self


def _normal_logpdf(x: np.ndarray, mean: np.ndarray, var: np.ndarray) -> np.ndarray:
    # x: (T,D), mean/var: (2,D)
    return -0.5 * np.sum(
        np.log(2 * np.pi * var)[None, :, :]
        + (x[:, None, :] - mean[None, :, :]) ** 2 / var[None, :, :],
        axis=2,
    )


def _smoother(
    log_e: np.ndarray, pi: np.ndarray, transition: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    length = len(log_e)
    log_t = np.log(transition)
    forward = np.empty_like(log_e)
    backward = np.zeros_like(log_e)
    forward[0] = np.log(pi) + log_e[0]
    for t in range(1, length):
        forward[t] = log_e[t] + logsumexp(forward[t - 1, :, None] + log_t, axis=0)
    likelihood = float(logsumexp(forward[-1]))
    for t in range(length - 2, -1, -1):
        backward[t] = logsumexp(
            log_t + log_e[t + 1][None, :] + backward[t + 1][None, :], axis=1
        )
    gamma = np.exp(forward + backward - likelihood)
    xi = np.zeros((2, 2))
    for t in range(length - 1):
        xi += np.exp(
            forward[t, :, None]
            + log_t
            + log_e[t + 1][None, :]
            + backward[t + 1][None, :]
            - likelihood
        )
    return gamma, xi, likelihood


def _fit_hmm(x: np.ndarray, seed: int, iterations: int) -> dict:
    """Regularized two-state diagonal Gaussian HMM, deterministic seed."""
    if x.ndim != 2 or x.shape[0] < 24:
        raise ValueError("too few training samples for an HMM")
    rng = np.random.default_rng(seed)
    pivot = np.median(x[:, 0])
    lower, upper = x[x[:, 0] <= pivot], x[x[:, 0] > pivot]
    if len(lower) < 3 or len(upper) < 3:
        raise ValueError("indistinguishable initial HMM states")
    means = np.stack((lower.mean(axis=0), upper.mean(axis=0)), axis=0)
    means += rng.normal(0, 0.0001, size=means.shape)
    vars_ = np.stack((lower.var(axis=0), upper.var(axis=0)), axis=0)
    vars_ = np.maximum(vars_, 0.05)
    pi = np.array([0.5, 0.5], dtype=float)
    trans = np.array([[0.95, 0.05], [0.05, 0.95]], dtype=float)
    previous = -np.inf
    for _ in range(iterations):
        gamma, xi, likelihood = _smoother(_normal_logpdf(x, means, vars_), pi, trans)
        if not math.isfinite(likelihood):
            raise ValueError("degenerate HMM likelihood")
        if likelihood < previous - 1e-5:
            raise ValueError("HMM likelihood decreased beyond tolerance")
        if likelihood - previous < 1e-6:
            break
        previous = likelihood
        counts = np.maximum(gamma.sum(axis=0), 1e-10)
        means = (gamma.T @ x) / counts[:, None]
        vars_ = (gamma.T @ (x * x)) / counts[:, None] - means**2
        vars_ = np.maximum(vars_, 0.05)
        # Pseudocounts keep the filter nondegenerate in small synthetic folds.
        pi = (gamma[0] + 0.1) / (gamma[0].sum() + 0.2)
        trans = xi + 0.5
        trans /= trans.sum(axis=1, keepdims=True)
    return {"pi": pi, "trans": trans, "means": means, "vars": vars_}


def _filter_step(
    previous: np.ndarray | None, point: np.ndarray, model: dict
) -> np.ndarray:
    prior = model["pi"] if previous is None else previous @ model["trans"]
    logp = (
        np.log(prior) + _normal_logpdf(point[None, :], model["means"], model["vars"])[0]
    )
    result = np.exp(logp - logsumexp(logp))
    if not np.isfinite(result).all():
        raise ValueError("invalid filtered hidden-state probabilities")
    return result


def _logistic_fit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    z = np.column_stack((np.ones(len(x)), x))

    def loss_grad(theta):
        logits = z @ theta
        reg = 2.0 * np.dot(theta[1:], theta[1:])
        loss = np.logaddexp(0, logits).sum() - np.dot(y, logits) + reg
        grad = z.T @ (expit(logits) - y)
        grad[1:] += 4.0 * theta[1:]
        return float(loss), grad

    start = np.zeros(x.shape[1] + 1)
    p = np.clip((y.sum() + 1) / (len(y) + 2), 1e-6, 1 - 1e-6)
    start[0] = math.log(p / (1 - p))
    optimized = minimize(loss_grad, start, jac=True, method="L-BFGS-B")
    if not optimized.success or not np.isfinite(optimized.x).all():
        raise ValueError("train-only logistic baseline failed")
    return optimized.x


def _bootstrap_pair(
    deltas: list[float], *, block: int, samples: int, alpha: float, seed: int
) -> dict:
    """Paired circular-block uncertainty, not an IID confidence interval."""
    rng = np.random.default_rng(seed)
    values = np.array(deltas, dtype=float)
    count = len(values)
    draws = np.empty(samples)
    for i in range(samples):
        starts = rng.integers(0, count, size=math.ceil(count / block))
        indices = (starts[:, None] + np.arange(block)[None, :]) % count
        draws[i] = values[indices.ravel()[:count]].mean()
    lower, upper = np.quantile(draws, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "paired_mean_improvement": float(values.mean()),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "block_sessions": block,
        "samples": samples,
    }


def _losses(probabilities: list[float], outcomes: list[int]) -> dict:
    p = np.clip(np.asarray(probabilities), 1e-6, 1 - 1e-6)
    y = np.asarray(outcomes, dtype=float)
    brier = (p - y) ** 2
    logloss = -(y * np.log(p) + (1 - y) * np.log1p(-p))
    return {
        "brier": brier,
        "logloss": logloss,
        "mean_brier": float(brier.mean()),
        "mean_logloss": float(logloss.mean()),
    }


def evaluate_regime_protocol(
    spec: RegimeProtocol, sessions: list[SessionEvidence]
) -> dict:
    """Fit/read only prior-fold labels; always return a non-authorizing report."""
    if not isinstance(spec, RegimeProtocol):
        raise TypeError("validated RegimeProtocol required")
    spec = RegimeProtocol.model_validate(spec.model_dump())
    if not isinstance(sessions, list):
        raise TypeError("typed session evidence list required")
    rows = [
        SessionEvidence.model_validate(v.model_dump())
        if isinstance(v, SessionEvidence)
        else SessionEvidence.model_validate(v)
        for v in sessions
    ]
    if not rows or any(row.idx != i for i, row in enumerate(rows)):
        raise ValueError("sessions must have consecutive unique time indices")
    evaluation = _clock(spec.evaluation_asof)
    times = [_clock(row.decision_at) for row in rows]
    if any(a >= b for a, b in pairwise(times)):
        raise ValueError("market decision session clocks not strictly increasing")
    dim = len(spec.feature_names)
    if any(len(row.features) != dim for row in rows):
        raise ValueError("feature matrix does not match frozen feature ontology")
    for row in rows:
        if row.label_known_at is not None and (
            row.idx + spec.horizon_sessions >= len(rows)
            or _clock(row.label_known_at) < times[row.idx + spec.horizon_sessions]
        ):
            raise ValueError("forward label known before horizon maturity")
    if any(
        fold.test_end_idx >= len(rows) or times[fold.test_end_idx] > evaluation
        for fold in spec.folds
    ):
        raise ValueError("fold not contained in evaluation source panel")
    source_receipt = {
        "protocol": spec.model_dump(mode="json"),
        "sessions": [row.model_dump(mode="json") for row in rows],
    }
    report = {
        "schema": "rfa/regime-experiment/1",
        "manifest_sha256": _digest(source_receipt),
        "candidate_model": "train_only_two_state_regularized_gaussian_hmm",
        "baseline_models": ["B0_constant", "B1_median_volatility", "B2_ridge_logistic"],
        "ontology": spec.ontology,
        "folds": [],
        "forecasts": [],
        "candidate_verdict": "INCONCLUSIVE",
        "reason_codes": [],
        "paired_vs_baselines": {},
        "scores": {},
        "source_first_availability_independently_attested": False,
        "market_predictive_lift_verified": False,
        "economic_lift_verified": False,
        "strategy_promotion_authorized": False,
        "new_risk_authorized": False,
        "broker_execution_allowed": False,
    }
    actual: list[int] = []
    predictions = {key: [] for key in ("HMM", "B0", "B1", "B2")}
    attempted = 0
    missing = 0
    fallback = False
    for fold_idx, fold in enumerate(spec.folds):
        train = rows[: fold.train_end_idx + 1]
        train_at = times[fold.train_end_idx]
        known = [
            r
            for r in train
            if r.outcome is not None and _clock(r.label_known_at) <= train_at
        ]
        training_x = [r for r in train if all(v is not None for v in r.features)]
        fold_info = {
            "fold": fold.name,
            "train_end_idx": fold.train_end_idx,
            "test_start_idx": fold.test_start_idx,
            "test_end_idx": fold.test_end_idx,
            "train_decision_at": train_at.isoformat(),
            "matured_training_labels": len(known),
            "train_feature_count": len(training_x),
            "hmm_state_event_probabilities": None,
            "hmm_state_effective_counts": None,
            "hmm_status": "unknown",
            "reason_codes": [],
        }
        if len(training_x) != len(train):
            fold_info["reason_codes"].append("missing_training_features")
        if len(known) < spec.min_labeled_train or len({r.outcome for r in known}) < 2:
            fold_info["reason_codes"].append("insufficient_matured_training_labels")
        if fold_info["reason_codes"]:
            fallback = True
            report["folds"].append(fold_info)
            continue
        train_x = np.array([r.features for r in train], dtype=float)
        if not np.isfinite(train_x).all():
            raise ValueError("nonfinite prior training feature")
        mu = train_x.mean(axis=0)
        scale = np.maximum(train_x.std(axis=0), 1e-6)
        x = (train_x - mu) / scale
        label_idxs = np.array([r.idx for r in known], dtype=int)
        y = np.array([r.outcome for r in known], dtype=float)
        x_known = x[label_idxs]
        base = float((y.sum() + 1) / (len(y) + 2))
        pivot = float(np.median(x_known[:, 0]))
        high = x_known[:, 0] > pivot

        # Explicitly shrink both threshold bins to the unconditional rate.
        def bin_rate(mask, y=y, base=base):
            return float((y[mask].sum() + 8.0 * base) / (mask.sum() + 8.0))

        low_rate, high_rate = bin_rate(~high), bin_rate(high)
        logreg = _logistic_fit(x_known, y)
        try:
            model = _fit_hmm(x, spec.hmm_seed + fold_idx, spec.hmm_max_iter)
            state_posteriors = []
            probability = None
            for point in x:
                probability = _filter_step(probability, point, model)
                state_posteriors.append(probability)
            posterior = np.asarray(state_posteriors)
            occupation = posterior[label_idxs].sum(axis=0)
            if (
                np.min(occupation) < 5
                or np.linalg.norm(model["means"][0] - model["means"][1]) < 0.15
            ):
                raise ValueError("unidentified_or_collapsed_hmm_states")
            mapping = (posterior[label_idxs].T @ y + 8.0 * base) / (occupation + 8.0)
            if not np.isfinite(mapping).all():
                raise ValueError("invalid train-only HMM state outcome mapping")
            fold_info["hmm_state_event_probabilities"] = [float(v) for v in mapping]
            fold_info["hmm_state_effective_counts"] = [float(v) for v in occupation]
            fold_info["hmm_status"] = "fitted_train_only"
        except ValueError as exc:
            fallback = True
            fold_info["reason_codes"].append("unknown_regime: " + str(exc))
            report["folds"].append(fold_info)
            continue
        # A filtering step never touches a row's outcome/label; outcomes are
        # consulted only below to score already emitted test predictions.
        for idx in range(fold.train_end_idx + 1, fold.test_end_idx + 1):
            row = rows[idx]
            if any(value is None for value in row.features):
                probability = probability @ model["trans"]
                if idx >= fold.test_start_idx:
                    missing += 1
                    report["forecasts"].append(
                        {
                            "fold": fold.name,
                            "idx": idx,
                            "status": "UNKNOWN",
                            "reason_code": "missing_decision_features",
                            "hmm_p_event": None,
                        }
                    )
                continue
            point = (np.asarray(row.features, dtype=float) - mu) / scale
            if not np.isfinite(point).all():
                raise ValueError("nonfinite test feature")
            probability = _filter_step(probability, point, model)
            if idx < fold.test_start_idx:
                continue
            attempted += 1
            forecast = {
                "fold": fold.name,
                "idx": idx,
                "status": "research_forecast",
                "hmm_p_event": float(np.dot(probability, mapping)),
                "B0": base,
                "B1": high_rate if point[0] > pivot else low_rate,
                "B2": float(expit(np.r_[1.0, point] @ logreg)),
                "outcome_revealed_to_training": False,
            }
            if row.outcome is not None and _clock(row.label_known_at) <= evaluation:
                actual.append(row.outcome)
                for key, values in predictions.items():
                    forecasts = "hmm_p_event" if key == "HMM" else key
                    values.append(forecast[forecasts])
                forecast["label_available_for_evaluation"] = True
            else:
                missing += 1
                forecast["label_available_for_evaluation"] = False
            report["forecasts"].append(forecast)
        report["folds"].append(fold_info)
    n_total = sum(f.test_end_idx - f.test_start_idx + 1 for f in spec.folds)
    coverage = len(actual) / n_total
    report["n_oos_scored"] = len(actual)
    report["n_oos_expected"] = n_total
    report["evaluation_coverage"] = coverage
    reasons = []
    if fallback:
        reasons.append("unknown_regime_or_insufficient_training_evidence")
    if len(actual) < spec.min_oos_labeled:
        reasons.append("too_few_matured_oos_labels")
    if coverage < spec.min_oos_coverage:
        reasons.append("oos_coverage_below_preregistered_minimum")
    if len(actual) < 2 * spec.bootstrap_block_sessions:
        reasons.append("insufficient_oos_block_sample")
    if actual:
        losses = {key: _losses(v, actual) for key, v in predictions.items()}
        report["scores"] = {
            key: {"mean_brier": v["mean_brier"], "mean_logloss": v["mean_logloss"]}
            for key, v in losses.items()
        }
        if not reasons:
            # 3 baselines x 2 proper scoring rules x registered trials.
            alpha = 0.05 / (6 * spec.registered_trials)
            for model_idx, key in enumerate(("B0", "B1", "B2")):
                report["paired_vs_baselines"][key] = {}
                for metric_idx, metric in enumerate(("brier", "logloss")):
                    deltas = (losses[key][metric] - losses["HMM"][metric]).tolist()
                    report["paired_vs_baselines"][key][metric] = _bootstrap_pair(
                        deltas,
                        block=spec.bootstrap_block_sessions,
                        samples=spec.bootstrap_resamples,
                        alpha=alpha,
                        seed=spec.bootstrap_seed + 2 * model_idx + metric_idx,
                    )
            comparisons = [
                values
                for item in report["paired_vs_baselines"].values()
                for values in item.values()
            ]
            if all(x["ci_lower"] > 0 for x in comparisons):
                report["candidate_verdict"] = "LOCAL_SYNTHETIC_PREDICTIVE_LIFT"
                reasons.append("self_declared_synthetic_panel_only_no_market_claim")
            elif any(x["ci_upper"] < 0 for x in comparisons):
                report["candidate_verdict"] = "REJECTED"
                reasons.append("hmm_worse_than_at_least_one_preregistered_baseline")
            else:
                reasons.append("paired_skill_uncertainty_not_resolved")
    report["reason_codes"] = reasons
    report["report_sha256"] = _digest(report)
    return report


def permute_hmm_state_labels(model: dict) -> dict:
    """Adversarial exact state-permutation fixture; does not fit/reselect."""
    return {
        "pi": model["pi"][::-1].copy(),
        "trans": model["trans"][::-1, ::-1].copy(),
        "means": model["means"][::-1].copy(),
        "vars": model["vars"][::-1].copy(),
    }
