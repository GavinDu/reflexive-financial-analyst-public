# Atomic #16 — typed forecast ledger and past-only calibration

## Boundaries

This is a **research-only** implementation for synthetic, labeled offline
fixtures. `ForecastEvidence` and `OutcomeEvidence` are separately validated,
versioned, immutable SQLite records with time-bound local SHA-256 receipts.
The forecast's issuance time, first local receipt time, event identity,
outcome definition, horizon, feature digest, label resolution/availability
time and label-source identity are not interchangeable.

`ForecastEvidenceLedger.calibration_records(asof)` returns only label pairs
recorded by the requested cutoff, preserving provenance and explicitly
identifying retrospective first-recorded predictions. Duplicate event IDs
cannot inflate effective forecast sample size. Source-time and receipt edits
fail closed on read; these local receipts are **not** upstream signatures.

`chronological_calibration` fits a regularized Platt transform on labels
available strictly before the first evaluation prediction. It reports
Brier/log-loss, a prior base-rate reference, per-regime descriptive metrics
and an explicit insufficient-evidence verdict. `rolling_origin_calibration`
adds multiple nonoverlapping folds and conservative paired uncertainty;
it never skips missing folds to claim positive results. Both reject
explicitly retrospective evidence.

## Principal-quant challenger conditions

- Early as-of snapshots exclude late labels and retroactive forecast imports.
- Invalid event identity, label mismatch, time-naive dates, tampered receipts,
  repeated outcomes, hindsight flags and untyped forecast labels fail closed.
- Underpowered synthetic fixtures report `insufficient_evidence` and
  `calibration_eligible = false`, not invented statistical skill.
- Even descriptive positive holdout skill does **not** authorize research
  promotion, risk-on paper execution or broker writes.

## Residual blockers

Original first-available source attestation, independent outcome custody,
asset-specific market labels, economic lift and independent human
model-risk approval remain external to #16, in #25, #5/#9 and #27.
This focused extraction intentionally does not introduce or modify a CLI
or an execution adapter. The broader workstreams remain open.
