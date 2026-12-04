# Epic #2 — Challenger pass 7: immutable PIT forecast evidence

**Decision: EPIC OPEN; NO PRODUCTION/PAPER RISK-ON AUTHORIZATION.**

## Confirmed design weakness (#5/#7/#12)

The legacy `reflexive.bayes.ledger.PredictionLedger.record_outcome`
uses `INSERT OR REPLACE`; outcome labels may be overwritten and there
is no ingestion or source cutoff. It is not suitable as authoritative
point-in-time calibration history. An apparently strong retrospective
Brier score could be fabricated by late-importing historical predictions,
overwriting truth or repeating the same event across multiple forecasts.

## Implemented new, research-only evidence boundary

A separate `reflexive.research.forecast_ledger.ForecastEvidenceLedger`
keeps typed immutable forecast entries and separately appended immutable
outcome labels; recorded-at comes from the process clock, not from an
untrusted import. Source/feature hashes and event/horizon/definition
binding, availability cutoffs, integrity checks, replay-idempotency and
SQLite append-only triggers are enforced. As-of export requires both
forecast issuance and truth-label ingestion to predate the evaluation
cutoff; repeated event/horizon labels fail closed instead of inflating
effective sample size. Snapshot digest preserves the evidence set.

The CLI research calibrator can consume the as-of ledger via
`rfa-calibrate --ledger-db <path>` in place of the raw JSON
`--forecasts` argument. Both remain strictly research-only.

## What remains unproven

Local hashes and trigger rules cannot attest historical original
model issuance, vendor label truth or operator key custody. This
prototype does not fully reconcile the legacy Bayesian outcome ledger,
calibrate overlapping 21-session forecast families using clustered
resampling, validate model multiplicity, or demonstrate profitable
matched real-data OOS performance. Real PIT vendor data, model
selection and signed independent review are essential before any
risk-on paper release. No broker submit path was added.


### Challenger pass 7B: bypasses found in the first design

1. A Pydantic object built with `model_copy(update=...)` can bypass
   construction-time validation. The persistence boundary now revalidates
   all fields and rejects a mutated NaN score or nonbinary outcome.
2. Counting forecasts for one event at different horizons as independent
   trials would still understate uncertainty. The as-of export now rejects
   *any* repeated event identity pending a preregistered clustered-validation
   protocol, not merely repeated event/horizon pairs.
3. The actively used legacy Bayesian prediction ledger could still
   overwrite scored outcomes via `INSERT OR REPLACE`. Existing outcomes
   now reject conflicting rewrites and have SQLite update/delete guards.
   The legacy schema still lacks trustworthy first-recorded and original
   provider availability clocks and is **not** a production calibration
   source. The new bitemporal ledger is the explicit research migration path.
4. The new as-of calibration adapter and installed CLI have direct
   integration tests proving that later-ingested labels are excluded from
   an earlier evaluation and cannot grant broker authorization.

**No issue marked complete:** immutable local semantics are fixture-tested;
external source and model validation and operational controls remain blocked.


### Additional challenger hardening (#6/#7/#12)

- An RFA backtest could model a *negative explicit CASH position*
  alongside positive implicit residual cash without a borrow/funding
  contract. It now fails closed. Explicit cash remains nonnegative and
  earns at most the configured one-source risk-free yield.
- The local audit hash chain previously reported `verified=True`
  after full truncation/replacement, because it had no independently
  supplied tip. `AuditLog.verify(expected_tip_sha256=...)` now checks
  against an externally retained tip digest, and out-of-order audit
  timestamps are rejected. Without an actual external trusted store,
  the default local check remains informational only.
- CI now has a *documented narrow* Ruff/mypy enforcement scope on the
  immutable forecast evidence boundary and its RFA adapter. Broader
  type migration and lockfile security work remain open under #12.
