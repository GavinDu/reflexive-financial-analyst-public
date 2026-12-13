# EPIC #2 — skeptical principal quant architect challenger P37

Date: 2026-11-13. Supported runtime is **Python 3.12 only**.
Scope: #5 forecast calibration/evidence, #3 research-to-execution isolation,
#12 explicit typed observation quality.

## P37 finding — OOS label/factor independence can be spoofed by missing IDs

The numerical calibrator's `_validated_records` previously used
`float(row["score"])`, accepted booleans as 0/1 outcome labels, and
converted arbitrary `regime`/`case_id` objects to strings. It rejected
duplicate *supplied* event IDs, but a caller could omit all `case_id` fields
and still obtain `calibration_eligible=true` with strong synthetic scores.
That confuses issuer-independent forecast samples with repeated observations
of the same event and permits coerced LLM strings to appear as measurements.

## P37 corrected research contract

- Require finite typed numeric scores (no booleans, text or arbitrary
  coercion), exact binary numeric label types (not Python bool/text), and
  explicit nonblank string regime names where supplied.
- If `case_id` is supplied, require a nonblank string and continue refusing
  duplicate event identities across all train/test folds. If omitted, retain
  the sample solely for *descriptive* exploration but add the fail-closed
  `missing_event_identity_for_independent_oos` reason and force both
  chronological and rolling `calibration_eligible=false` regardless of
  apparent Brier skill. One missing case ID contaminates the whole study;
  it cannot be selectively dropped to produce a winner.
- Update synthetic training fixtures to include deliberately distinct
  event IDs. Add independent adversarial tests for perfect synthetic
  accuracy with missing identities, single missing ID, LLM-style numeric
  text, bool and arbitrary values, malformed regimes and duplicated cases.

## Quant architect reviewer — unresolved release blockers

Even unique `case_id` fields may be caller-fabricated; local uniqueness
cannot prove different *event families*, independent outcomes, original
issuance before price movements or valid ex-ante feature availability.
These validations can only harden exploratory statistics. A future
external promotion gate must verify signed per-event original source IDs,
family/cluster keys, timestamped issuer forecast and labels, correct
21-session decision/label clocks, leakage-free nested prior folds,
regime-by-regime reliability and calibration drift, baseline prior/Brier/
log skill, trial multiplicity and realistic portfolio after-cost validation.
The current `calibration_eligible` field is a local numerical assessment,
NOT a source-attested qualification or permission to size risk.

**Disposition:** #5/#3/#12 PARTIAL; #9 BLOCKED; Epic #2 OPEN; PR #1 draft.
No broker order writes or risk-increasing paper release.

**Verified P37 exact-code CI:** [Actions 43370485992](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43370485992) SUCCEEDED on `417543a`: **712 passed, 1 skipped, 9 warnings**, Ruff, scoped mypy and CLI safety checks green. A final one-commit documentation and explicit-null test update will receive separate exact-head verification.
