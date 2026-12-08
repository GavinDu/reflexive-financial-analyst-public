"""Matched 21-session OOS benchmark methodology; synthetic research only.

No source-vintage authentication, broker-fill reconciliation, alpha promotion,
or trading authorization is provided. Forecast/return observations must
already be aligned and independently reconstructed outside this module.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from datetime import datetime
from statistics import mean
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from reflexive.research.research_splits import (
    HoldoutAccessLedger,
    HoldoutAccessReceipt,
    ResearchDataSplit,
    verify_holdout_access_receipt,
    verify_research_data_split,
)
from reflexive.research.trial_registry import (
    TrialFamilyManifest,
    verify_trial_family_manifest,
)

# CPython 3.13 research-only guardrails, not empirical source truth or a claim
# that a +1,000,000x 21-session return is economically plausible.
MAX_MODELED_FOLDS = 10_000
MAX_BOOTSTRAP_FOLD_DRAWS = 20_000_000
MAX_SIMPLE_FOLD_GROSS_RETURN = 1_000_000.0


def _hash(value: object) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(payload).hexdigest()


class FoldEngineScore(BaseModel):
    """A single model's registered gross return and two-sided turnover."""

    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )
    gross_return: float = Field(ge=-1.0, le=MAX_SIMPLE_FOLD_GROSS_RETURN)
    turnover: float = Field(ge=0.0, le=10.0)
    participation_rate: float = Field(ge=0.0, le=1.0)


class MatchedFold(BaseModel):
    """Session indices refer to a common, preregistered source panel."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    fold_id: str = Field(min_length=1)
    train_end_idx: int = Field(ge=0)
    test_start_idx: int = Field(ge=1)
    test_end_idx: int = Field(ge=1)
    first_action_idx: int = Field(ge=1)
    model_scores: dict[str, FoldEngineScore]

    @model_validator(mode="after")
    def temporal_scope(self):
        if self.train_end_idx >= self.test_start_idx:
            raise ValueError("train fold must precede OOS period")
        if self.test_start_idx > self.test_end_idx:
            raise ValueError("invalid test window")
        if self.first_action_idx > self.test_end_idx:
            raise ValueError("first action occurs after test window")
        return self


class MatchedFoldExperiment(BaseModel):
    """Frozen methodological contract; no independently verified observations."""

    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )
    schema_version: Literal["rfa/matched-fold-experiment/1"] = (
        "rfa/matched-fold-experiment/1"
    )
    assets: tuple[str, ...] = Field(min_length=1)
    source_panel_sha256: str
    capacity_volume_source_sha256: str
    max_participation_rate: float = Field(default=0.05, gt=0.0, le=1.0)
    cost_sensitivity_multipliers: tuple[float, ...] = Field(
        default=(0.5, 1.0, 1.5, 2.0), min_length=3, max_length=20
    )
    data_split_manifest: ResearchDataSplit
    evaluation_role: Literal["validation", "final_holdout"] = "validation"
    horizon_sessions: Literal[21] = 21
    signal_execution_lag_sessions: int = Field(ge=1, le=21)
    registered_trials: int = Field(ge=1, le=1000)
    commission_bps: float = Field(ge=0.0, le=1000.0)
    spread_bps: float = Field(ge=0.0, le=1000.0)
    slippage_bps: float = Field(ge=0.0, le=1000.0)
    impact_bps: float = Field(ge=0.0, le=1000.0)
    bootstrap_block_folds: int = Field(ge=1, le=100)
    bootstrap_resamples: int = Field(ge=1000, le=100000)
    bootstrap_seed: int = Field(ge=0, le=2**32 - 1)
    min_oos_folds: int = Field(ge=12, le=10000)

    @model_validator(mode="after")
    def validate_spec(self):
        if len(set(self.assets)) != len(self.assets) or any(
            not x.strip() for x in self.assets
        ):
            raise ValueError("assets must be nonempty unique names")
        if not re.fullmatch(r"[a-f0-9]{64}", self.source_panel_sha256):
            raise ValueError("invalid source panel SHA-256")
        if not re.fullmatch(r"[a-f0-9]{64}", self.capacity_volume_source_sha256):
            raise ValueError("invalid capacity volume source SHA-256")
        if (
            len(self.cost_sensitivity_multipliers) < 3
            or any(
                value <= 0.0 or value > 10.0
                for value in self.cost_sensitivity_multipliers
            )
            or tuple(sorted(set(self.cost_sensitivity_multipliers)))
            != self.cost_sensitivity_multipliers
            or 1.0 not in self.cost_sensitivity_multipliers
        ):
            raise ValueError("cost sensitivity multipliers must be unique, positive, sorted and include 1.0")
        verify_research_data_split(self.data_split_manifest)
        if self.data_split_manifest.source_panel_sha256 != self.source_panel_sha256:
            raise ValueError("research split source panel differs from experiment")
        if (
            self.commission_bps + self.spread_bps + self.slippage_bps + self.impact_bps
        ) > 1000.0:
            raise ValueError("unrealistically unconstrained total cost rate")
        return self


def _quantile(sorted_values: list[float], probability: float) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = probability * (len(sorted_values) - 1)
    low = int(position)
    high = min(len(sorted_values) - 1, low + 1)
    frac = position - low
    return sorted_values[low] * (1 - frac) + sorted_values[high] * frac


def _paired_ci(
    diffs: list[float], *, block: int, n_boot: int, significance: float, seed: int
) -> dict:
    """Fixed-seed moving circular block bootstrap of paired fold differences."""
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(n_boot):
        sample = []
        while len(sample) < n:
            start = rng.randrange(n)
            sample.extend(diffs[(start + step) % n] for step in range(block))
        means.append(math.fsum(sample[:n]) / n)
    means.sort()
    return {
        "mean_paired_net_lift": math.fsum(diffs) / n,
        "ci_lower": _quantile(means, significance / 2.0),
        "ci_upper": _quantile(means, 1.0 - significance / 2.0),
        "bootstrap_samples": n_boot,
        "block_folds": block,
        "significance_bonferroni": significance,
    }


def _net_return(gross: float, turnover: float, total_bps: float) -> float:
    cost_rate = turnover * total_bps / 10000.0
    if cost_rate >= 1.0:
        raise ValueError("modeled transaction costs exceed available equity")
    result = (1.0 + gross) * (1.0 - cost_rate) - 1.0
    if not math.isfinite(result):
        raise ValueError("nonfinite modeled net-fold return")
    return result


def _risk_metrics(fold_returns: list[float]) -> dict:
    equity = peak = 1.0
    max_dd = 0.0
    for period_return in fold_returns:
        equity *= 1 + period_return
        if not math.isfinite(equity):
            raise ValueError("nonfinite compounded modeled OOS equity")
        peak = max(peak, equity)
        max_dd = max(max_dd, 1.0 - equity / peak)
    losses = sorted((-r for r in fold_returns), reverse=True)
    # Descriptive worst five-percent fold expected shortfall; not daily VaR.
    mass = 0.05 * len(losses)
    whole = int(mass)
    remainder = mass - whole
    aggregate = math.fsum(losses[:whole])
    if remainder:
        aggregate += remainder * losses[whole]
    return {
        "mean_net_fold_return": mean(fold_returns),
        "max_drawdown_over_oos_folds": max_dd,
        "fold_cvar95_loss": max(0.0, aggregate / mass),
    }


def matched_fold_protocol_sha256(
    spec: MatchedFoldExperiment,
    trial_family_manifest: TrialFamilyManifest,
) -> str:
    """Fingerprint the frozen split, experiment assumptions and trial family."""
    verify_trial_family_manifest(trial_family_manifest)
    return _hash(
        {
            "spec": spec.model_dump(mode="json"),
            "trial_family_manifest_sha256": trial_family_manifest.manifest_sha256,
        }
    )


def _aware_clock(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("holdout access timestamp must be timezone-aware")
    return parsed


def evaluate_matched_folds(
    spec: MatchedFoldExperiment,
    folds: list[MatchedFold],
    *,
    trial_family_manifest: TrialFamilyManifest | None = None,
    holdout_access_receipt: HoldoutAccessReceipt | None = None,
    holdout_access_ledger: HoldoutAccessLedger | None = None,
) -> dict:
    """Compare same fold/clock/cost basis; do not treat this as market alpha."""
    if not isinstance(spec, MatchedFoldExperiment):
        raise TypeError("validated experiment specification required")
    spec = MatchedFoldExperiment.model_validate(spec.__dict__)
    if trial_family_manifest is not None:
        verify_trial_family_manifest(trial_family_manifest)
        if len(trial_family_manifest.trials) != spec.registered_trials:
            raise ValueError("registered trial count differs from frozen trial-family manifest")
        if trial_family_manifest.source_panel_sha256 != spec.source_panel_sha256:
            raise ValueError("trial-family manifest source panel differs from experiment")
    trial_count_used = (
        len(trial_family_manifest.trials)
        if trial_family_manifest is not None
        else spec.registered_trials
    )
    holdout_ledger_history = []
    if spec.evaluation_role == "validation":
        if holdout_access_receipt is not None or holdout_access_ledger is not None:
            raise ValueError("validation evaluation cannot consume final holdout access")
        split_start = spec.data_split_manifest.validation_start_idx
        split_end = spec.data_split_manifest.validation_end_idx
    else:
        if (
            trial_family_manifest is None
            or holdout_access_receipt is None
            or holdout_access_ledger is None
        ):
            raise PermissionError(
                "final holdout evaluation requires a preregistered trial family, durable ledger and one-shot access receipt"
            )
        verify_holdout_access_receipt(holdout_access_receipt)
        holdout_ledger_history = holdout_access_ledger.history()
        if not any(
            item.receipt_sha256 == holdout_access_receipt.receipt_sha256
            for item in holdout_ledger_history
        ):
            raise PermissionError("holdout access receipt is absent from durable ledger")
        expected_protocol_sha256 = matched_fold_protocol_sha256(
            spec, trial_family_manifest
        )
        if (
            _aware_clock(spec.data_split_manifest.registered_at)
            > _aware_clock(trial_family_manifest.registered_at)
            or holdout_access_receipt.holdout_id != spec.data_split_manifest.holdout_id
            or holdout_access_receipt.split_manifest_sha256
            != spec.data_split_manifest.split_sha256
            or holdout_access_receipt.source_panel_sha256
            != spec.data_split_manifest.source_panel_sha256
            or holdout_access_receipt.holdout_start_idx
            != spec.data_split_manifest.holdout_start_idx
            or holdout_access_receipt.holdout_end_idx
            != spec.data_split_manifest.holdout_end_idx
            or holdout_access_receipt.protocol_sha256 != expected_protocol_sha256
            or _aware_clock(holdout_access_receipt.accessed_at)
            < _aware_clock(spec.data_split_manifest.registered_at)
            or _aware_clock(holdout_access_receipt.accessed_at)
            != _aware_clock(trial_family_manifest.first_holdout_access_at)
        ):
            raise PermissionError("final holdout access receipt does not match frozen protocol")
        split_start = spec.data_split_manifest.holdout_start_idx
        split_end = spec.data_split_manifest.holdout_end_idx
    if not isinstance(folds, list) or not folds:
        raise ValueError("at least one matched fold required")
    if len(folds) > MAX_MODELED_FOLDS:
        raise ValueError("too many modeled matched OOS folds")
    # Fail closed BEFORE validating thousands of objects or running any
    # Python bootstrap loop on an unbounded user-defined work request.
    if len(folds) * spec.bootstrap_resamples > MAX_BOOTSTRAP_FOLD_DRAWS:
        raise ValueError("modeled OOS bootstrap exceeds deterministic work budget")
    frozen = [
        MatchedFold.model_validate(x.__dict__)
        if isinstance(x, MatchedFold)
        else MatchedFold.model_validate(x)
        for x in folds
    ]
    if any(
        fold.train_end_idx < spec.data_split_manifest.exploratory_start_idx
        or fold.test_start_idx < split_start
        or fold.test_end_idx > split_end
        for fold in frozen
    ):
        raise ValueError("fold train/test window falls outside its declared research split")
    required = {"candidate", "B0", "B1", "B2"}
    prior_test_end = -1
    prior_ids: set[str] = set()
    gross = {key: [] for key in sorted(required)}
    net = {key: [] for key in sorted(required)}
    fee_bps = (
        spec.commission_bps + spec.spread_bps + spec.slippage_bps + spec.impact_bps
    )
    capacity_breaches = []
    for fold in frozen:
        if fold.fold_id in prior_ids:
            raise ValueError("duplicate fold identifier")
        prior_ids.add(fold.fold_id)
        # A training forecast labelled with its h-session *future* return
        # cannot be used to fit an OOS candidate until all h observations
        # have finished. An adjacent train/test boundary leaks 20 future
        # sessions even if the action itself is correctly lagged.
        # train_end_idx is the final INCLUDED training decision, therefore
        # maturity must be strictly earlier than the OOS test start.
        if fold.train_end_idx + spec.horizon_sessions >= fold.test_start_idx:
            raise ValueError("immature forward training label overlaps OOS test start")
        if (
            fold.test_start_idx <= prior_test_end
            or fold.test_end_idx - fold.test_start_idx + 1 != 21
            or fold.first_action_idx < fold.test_start_idx
            or fold.first_action_idx
            < fold.train_end_idx + spec.signal_execution_lag_sessions
        ):
            raise ValueError("overlap, wrong horizon or signal/execution leakage")
        prior_test_end = fold.test_end_idx
        if set(fold.model_scores) != required:
            raise ValueError("candidate and B0/B1/B2 must score identical folds")
        for key in sorted(required):
            sample = fold.model_scores[key]
            gross[key].append(sample.gross_return)
            net[key].append(_net_return(sample.gross_return, sample.turnover, fee_bps))
            if sample.participation_rate > spec.max_participation_rate:
                capacity_breaches.append(
                    {
                        "fold_id": fold.fold_id,
                        "model": key,
                        "participation_rate": sample.participation_rate,
                    }
                )
    n = len(frozen)
    # Model identity, chosen baseline and score source are all explicit and
    # stable, but the source's claimed SHA is NOT an upstream attestation.
    baseline = max(("B0", "B1", "B2"), key=lambda key: (mean(net[key]), key))
    cost_sensitivity = []
    for multiplier in spec.cost_sensitivity_multipliers:
        scenario_net = {
            key: [
                _net_return(
                    fold.model_scores[key].gross_return,
                    fold.model_scores[key].turnover,
                    fee_bps * multiplier,
                )
                for fold in frozen
            ]
            for key in sorted(required)
        }
        scenario_lifts = {
            key: mean(
                [candidate - control for candidate, control in zip(
                    scenario_net["candidate"], scenario_net[key]
                )]
            )
            for key in ("B0", "B1", "B2")
        }
        cost_sensitivity.append(
            {
                "cost_multiplier": multiplier,
                "effective_total_cost_bps": fee_bps * multiplier,
                "per_model": {
                    key: _risk_metrics(values)
                    for key, values in scenario_net.items()
                },
                "paired_mean_lift_vs_baseline": scenario_lifts,
            }
        )
    audit = {
        "spec": spec.model_dump(mode="json"),
        "trial_family_manifest": (
            trial_family_manifest.model_dump(mode="json")
            if trial_family_manifest is not None
            else None
        ),
        "holdout_access_receipt": (
            holdout_access_receipt.model_dump(mode="json")
            if holdout_access_receipt is not None
            else None
        ),
        "holdout_access_ledger_history": [
            item.model_dump(mode="json") for item in holdout_ledger_history
        ],
        "folds": [f.model_dump(mode="json") for f in frozen],
    }
    report = {
        "schema": "rfa/matched-fold-evaluation/1",
        "source_panel_sha256": spec.source_panel_sha256,
        "manifest_sha256": _hash(audit),
        "n_oos_folds": n,
        "best_ex_post_baseline": baseline,
        "net_cost_bps_per_unit_turnover": fee_bps,
        "method": "paired_circular_block_bootstrap_bonferroni",
        "per_model": {key: _risk_metrics(net[key]) for key in sorted(required)},
        "universe": {
            "universe_id": _hash(sorted(spec.assets))[:16],
            "assets": sorted(spec.assets),
            "asset_count": len(spec.assets),
        },
        "capacity_assessment": {
            "model_id": "bar-volume-participation-v1",
            "volume_source_sha256": spec.capacity_volume_source_sha256,
            "max_participation_rate": spec.max_participation_rate,
            "observed_max_participation_rate": max(
                fold.model_scores[key].participation_rate
                for fold in frozen
                for key in sorted(required)
            ),
            "breach_count": len(capacity_breaches),
            "breaches": capacity_breaches,
            "verdict": "FAIL" if capacity_breaches else "WITHIN_DECLARED_LIMIT",
            "volume_source_independently_attested": False,
        },
        "cost_sensitivity": cost_sensitivity,
        # This API can measure self-reported fold differences, but cannot
        # verify original market vintages, independent test registration,
        # or broker-executable net returns. Never claim verified OOS edge.
        "performance_verdict": "INCONCLUSIVE",
        "modeled_paired_verdict": "INSUFFICIENT_MODELED_FOLD_EVIDENCE",
        "reason_codes": [],
        "paired_vs_baselines": {},
        "trial_count_self_declared": spec.registered_trials,
        "trial_count_used_for_correction": trial_count_used,
        "trial_family_manifest_sha256": (
            trial_family_manifest.manifest_sha256
            if trial_family_manifest is not None
            else None
        ),
        "trial_family_manifest_verified": trial_family_manifest is not None,
        "trial_family_completeness_independently_attested": False,
        "evaluation_role": spec.evaluation_role,
        "research_data_split_sha256": spec.data_split_manifest.split_sha256,
        "final_holdout_access_registered": holdout_access_receipt is not None,
        "holdout_access_ledger_verified": holdout_access_ledger is not None,
        "holdout_access_receipt_sha256": (
            holdout_access_receipt.receipt_sha256
            if holdout_access_receipt is not None
            else None
        ),
        "final_holdout_untouched": (
            spec.evaluation_role == "validation"
            and holdout_access_receipt is None
        ),
        "holdout_ledger_independently_attested": False,
        "multiple_testing_family": {
            "baseline_comparisons": 3,
            "declared_candidate_trials": trial_count_used,
            "adjustment": "Bonferroni",
            "familywise_alpha": 0.05,
            "per_comparison_alpha": 0.05 / (3 * trial_count_used),
        },
        "strict_forward_label_horizon_embargo_checked": True,
        "training_label_maturity_verified_from_original_source": False,
        "market_pit_provenance_attested": False,
        "fold_scores_independently_attested": False,
        "trial_registry_independently_attested": False,
        "economic_lift_verified_on_original_market_data": False,
        "promotion_authorized": False,
        "broker_execution_allowed": False,
    }
    reasons = []
    if n < spec.min_oos_folds:
        reasons.append("too_few_matched_oos_folds")
    if n < 2 * spec.bootstrap_block_folds:
        reasons.append("insufficient_folds_for_block_uncertainty")
    if not reasons:
        # Familywise Bonferroni adjustment covers three baseline comparisons
        # and the registered number of candidate experiments.
        alpha = 0.05 / (3 * trial_count_used)
        for index, key in enumerate(("B0", "B1", "B2")):
            differences = [a - b for a, b in zip(net["candidate"], net[key])]
            report["paired_vs_baselines"][key] = _paired_ci(
                differences,
                block=spec.bootstrap_block_folds,
                n_boot=spec.bootstrap_resamples,
                significance=alpha,
                seed=spec.bootstrap_seed + index,
            )
        results = report["paired_vs_baselines"]
        if all(v["ci_lower"] > 0 for v in results.values()):
            report["modeled_paired_verdict"] = "POSITIVE_MODELED_PAIRED_LIFT"
            reasons.append("synthetic_paired_net_lift_over_all_baselines")
        elif any(v["ci_upper"] < 0 for v in results.values()):
            report["modeled_paired_verdict"] = "NEGATIVE_MODELED_PAIRED_LIFT"
            reasons.append("candidate_below_at_least_one_baseline")
        else:
            report["modeled_paired_verdict"] = "UNCERTAIN_MODELED_PAIRED_LIFT"
            reasons.append("paired_uncertainty_overlaps_zero")
    # Source and fill evidence are never independently ingested by this
    # function. A positive bootstrap signal is therefore descriptive only.
    reasons.append("original_pit_and_execution_returns_not_attested")
    if trial_family_manifest is None:
        reasons.append("trial_family_manifest_missing")
    else:
        reasons.append("declared_trial_family_not_independently_attested")
    if capacity_breaches:
        reasons.append("modeled_capacity_limit_exceeded")
    report["reason_codes"] = reasons
    report["report_sha256"] = _hash(report)
    return report


def evaluate_universe_stability(reports: list[dict]) -> dict:
    """Compare frozen matched-fold reports across distinct declared universes.

    This is a robustness diagnostic only. It cannot independently attest the
    universe membership, source panels, or the provenance of fold scores.
    """
    if not isinstance(reports, list) or not 2 <= len(reports) <= 50:
        raise ValueError("cross-universe stability requires 2 to 50 reports")
    per_universe = []
    seen_universes = set()
    for report in reports:
        if not isinstance(report, dict):
            raise TypeError("universe stability inputs must be evaluation reports")
        claimed_hash = report.get("report_sha256")
        payload = {key: value for key, value in report.items() if key != "report_sha256"}
        if not isinstance(claimed_hash, str) or _hash(payload) != claimed_hash:
            raise ValueError("matched-fold report checksum mismatch")
        if report.get("evaluation_role") != "validation":
            raise ValueError("universe stability may only aggregate validation reports")
        if not isinstance(report.get("source_panel_sha256"), str) or not re.fullmatch(
            r"[a-f0-9]{64}", report["source_panel_sha256"]
        ):
            raise ValueError("invalid source panel identity in universe report")
        universe = report.get("universe")
        if not isinstance(universe, dict):
            raise TypeError("matched-fold report universe must be an object")
        universe_id = universe.get("universe_id")
        assets = universe.get("assets")
        if (
            not isinstance(universe_id, str)
            or not universe_id
            or not isinstance(assets, list)
            or not assets
            or not all(isinstance(asset, str) and asset.strip() for asset in assets)
            or len(assets) != len(set(assets))
            or universe_id != _hash(sorted(assets))[:16]
        ):
            raise ValueError("invalid declared universe identity")
        if universe_id in seen_universes:
            raise ValueError("duplicate universe in stability aggregation")
        seen_universes.add(universe_id)
        paired = report.get("paired_vs_baselines")
        if not isinstance(paired, dict) or set(paired) != {"B0", "B1", "B2"}:
            raise ValueError("universe report lacks complete paired baseline evidence")
        if not all(
            isinstance(paired[baseline], dict)
            and isinstance(paired[baseline].get("mean_paired_net_lift"), (int, float))
            for baseline in ("B0", "B1", "B2")
        ):
            raise ValueError("invalid paired baseline evidence in universe report")
        base_lifts = {
            baseline: float(paired[baseline]["mean_paired_net_lift"])
            for baseline in ("B0", "B1", "B2")
        }
        scenarios = report.get("cost_sensitivity")
        if not isinstance(scenarios, list) or not scenarios:
            raise ValueError("universe report lacks cost sensitivity evidence")
        cost_robust = True
        for scenario in scenarios:
            if not isinstance(scenario, dict):
                raise TypeError("invalid cost sensitivity scenario")
            scenario_lifts = scenario.get("paired_mean_lift_vs_baseline")
            if not isinstance(scenario_lifts, dict) or set(scenario_lifts) != {"B0", "B1", "B2"}:
                raise ValueError("invalid cost sensitivity baseline evidence")
            cost_robust = cost_robust and all(
                isinstance(value, (int, float)) and value > 0.0
                for value in scenario_lifts.values()
            )
        capacity = report.get("capacity_assessment")
        if not isinstance(capacity, dict):
            raise TypeError("universe report lacks capacity assessment")
        capacity_ok = capacity.get("verdict") == "WITHIN_DECLARED_LIMIT"
        positive_all_baselines = all(value > 0.0 for value in base_lifts.values())
        per_universe.append(
            {
                "universe_id": universe_id,
                "assets": assets,
                "source_panel_sha256": report["source_panel_sha256"],
                "paired_mean_lift_vs_baselines": base_lifts,
                "positive_vs_all_baselines": positive_all_baselines,
                "positive_across_cost_scenarios": cost_robust,
                "capacity_within_declared_limit": capacity_ok,
            }
        )
    robust = all(
        item["positive_vs_all_baselines"]
        and item["positive_across_cost_scenarios"]
        and item["capacity_within_declared_limit"]
        for item in per_universe
    )
    result = {
        "schema": "rfa/universe-stability/1",
        "universe_count": len(per_universe),
        "per_universe": per_universe,
        "stability_verdict": (
            "POSITIVE_ACROSS_DECLARED_UNIVERSES"
            if robust
            else "NOT_ROBUST_ACROSS_DECLARED_UNIVERSES"
        ),
        "performance_verdict": "INCONCLUSIVE",
        "source_panels_independently_attested": False,
        "universe_membership_independently_attested": False,
        "promotion_authorized": False,
        "broker_execution_allowed": False,
        "reason_codes": [
            "cross_universe_stability_is_descriptive",
            "source_and_universe_provenance_not_independently_attested",
        ],
    }
    result["report_sha256"] = _hash(result)
    return result
