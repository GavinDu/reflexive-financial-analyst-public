# EPIC #12 — Issue #21 OOS statistical qualification

## Existing qualification components

- `reflexive/research/hidden/walkforward.py` builds its factor/event pipeline from past-only observations and excludes forward outcomes that have not matured before an evaluation point.
- `reflexive/research/matched_fold_evaluation.py` requires non-overlapping 21-session matched OOS folds, explicit signal/execution lag, a strict forward-label maturity gap, candidate plus three matched baselines, turnover-aware costs, and fixed-seed paired circular block-bootstrap intervals.
- `reflexive/research/probability_calibration.py` provides chronological holdout calibration diagnostics and Brier decomposition.
- `reflexive/research/regime_experiment.py` evaluates regime-conditioned hypotheses while retaining explicit research-only limitations.

## Research split and holdout governance

`reflexive/research/research_splits.py` defines disjoint exploratory, validation
and final-holdout index ranges over one content-addressed source panel. Both
exploratory-to-validation and validation-to-holdout boundaries enforce a
21-session purge/embargo, matching the forward-label horizon.

`HoldoutAccessLedger` is a durable SQLite append-only ledger. A transactional
unique constraint permits one access record per final `holdout_id`, including
the split-manifest digest, preregistered protocol digest, access time and
purpose. Receipts are SHA-256 chained and checked after reopening the database.
Validation-fold evaluation is constrained to the validation range and cannot
consume a final-holdout receipt. Final-holdout evaluation requires the
pre-registered trial family, matching one-shot receipt, and the durable ledger
containing that exact receipt. A subsequent kill-switch-style holdout access
or a protocol mismatch fails closed.

## Trial-family registration

`reflexive/research/trial_registry.py` adds immutable Pydantic trial registrations and a content-addressed family manifest. Every declared trial binds:
- Unique trial identifier.
- Parameter/configuration SHA-256.
- Source-panel SHA-256.
- Timezone-aware registration timestamp.

The family manifest additionally binds the hypothesis family, primary metric, family freeze timestamp and first holdout access timestamp. It rejects duplicate trials, mixed source panels, registrations after family freeze, family freeze after declared holdout access and checksum tampering.

`evaluate_matched_folds(..., trial_family_manifest=...)` verifies the manifest, requires its enumerated trial count and source panel to match the experiment, includes the manifest in the evaluation hash, and applies Bonferroni correction across the three baseline comparisons and every declared candidate trial.

When no manifest is supplied, the report explicitly identifies the trial count as self-declared and emits `trial_family_manifest_missing`.

## Capacity and cost robustness

Every fold/model score carries an explicit participation-rate assumption.
The experiment binds a separate volume-source digest and a maximum permitted
participation rate; any breach is reported with fold/model identifiers and
prevents a positive capacity assessment. The report states that volume
attestation is not independent.

The evaluator reruns net fold-return calculations over a predeclared sorted
cost-multiplier grid (including base cost) and reports per-model net returns
and paired lift against every baseline at each cost level. These are
sensitivity diagnostics, not evidence of executable market capacity or
realized transaction costs.

## Important limitations

The trial manifest and SQLite holdout ledger are self-declared, integrity-checked records, not external timestamp authorities. It cannot prove that no unregistered experiment was run, that the declared holdout was never accessed early, or that the source panel is vendor-authenticated. The ledger prevents duplicate access through its official transactional API, but local filesystem/database custody is not tamper-proof against a privileged operator. Neither the ledger nor the trial manifest is a digital signature or independent holdout custodian. The matched-fold evaluator therefore keeps:
- `performance_verdict = INCONCLUSIVE`
- `trial_family_completeness_independently_attested = false`
- `holdout_ledger_independently_attested = false`
- `capacity_assessment.volume_source_independently_attested = false`
- `market_pit_provenance_attested = false`
- `fold_scores_independently_attested = false`
- `promotion_authorized = false`
- `broker_execution_allowed = false`

No synthetic positive lift, bootstrap interval, calibration score or manifest hash authorizes alpha promotion or execution. Provider-vintage authentication is governed separately under issue #20 and provider-specific adapters under the follow-up epic.

## Qualification

Issue #21 requires deterministic synthetic tests, warnings-as-errors pytest, full Ruff, Python compilation and the repository's GitHub Actions workflow on the exact tested commit. Independent review must challenge label maturity, split chronology, trial-family multiplicity, bootstrap assumptions, turnover/cost assumptions and all research-only limitations.


## Cross-universe stability

`evaluate_universe_stability` accepts only checksum-valid matched-fold
validation reports from distinct declared asset universes. It compares paired
lift against all three baselines, cost-grid robustness and capacity-limit
results across every universe. It rejects duplicate universe identities,
final-holdout reports and tampered evaluation reports. Even a positive result
is explicitly descriptive and cannot authorize promotion.
