# EPIC #12 — Issue #21 OOS statistical qualification

## Existing qualification components

- `reflexive/research/hidden/walkforward.py` builds its factor/event pipeline from past-only observations and excludes forward outcomes that have not matured before an evaluation point.
- `reflexive/research/matched_fold_evaluation.py` requires non-overlapping 21-session matched OOS folds, explicit signal/execution lag, a strict forward-label maturity gap, candidate plus three matched baselines, turnover-aware costs, and fixed-seed paired circular block-bootstrap intervals.
- `reflexive/research/probability_calibration.py` provides chronological holdout calibration diagnostics and Brier decomposition.
- `reflexive/research/regime_experiment.py` evaluates regime-conditioned hypotheses while retaining explicit research-only limitations.

## Trial-family registration

`reflexive/research/trial_registry.py` adds immutable Pydantic trial registrations and a content-addressed family manifest. Every declared trial binds:
- Unique trial identifier.
- Parameter/configuration SHA-256.
- Source-panel SHA-256.
- Timezone-aware registration timestamp.

The family manifest additionally binds the hypothesis family, primary metric, family freeze timestamp and first holdout access timestamp. It rejects duplicate trials, mixed source panels, registrations after family freeze, family freeze after declared holdout access and checksum tampering.

`evaluate_matched_folds(..., trial_family_manifest=...)` verifies the manifest, requires its enumerated trial count and source panel to match the experiment, includes the manifest in the evaluation hash, and applies Bonferroni correction across the three baseline comparisons and every declared candidate trial.

When no manifest is supplied, the report explicitly identifies the trial count as self-declared and emits `trial_family_manifest_missing`.

## Important limitations

The manifest is a self-declared, integrity-checked record, not an external timestamp authority. It cannot prove that no unregistered experiment was run, that the declared holdout was never accessed early, or that the source panel is vendor-authenticated. The matched-fold evaluator therefore keeps:
- `performance_verdict = INCONCLUSIVE`
- `trial_family_completeness_independently_attested = false`
- `market_pit_provenance_attested = false`
- `fold_scores_independently_attested = false`
- `promotion_authorized = false`
- `broker_execution_allowed = false`

No synthetic positive lift, bootstrap interval, calibration score or manifest hash authorizes alpha promotion or execution. Provider-vintage authentication is governed separately under issue #20 and provider-specific adapters under the follow-up epic.

## Qualification

Issue #21 requires deterministic synthetic tests, warnings-as-errors pytest, full Ruff, Python compilation and the repository's GitHub Actions workflow on the exact tested commit. Independent review must challenge label maturity, split chronology, trial-family multiplicity, bootstrap assumptions, turnover/cost assumptions and all research-only limitations.
