# EPIC #2 — Skeptical Quant Architect Challenger Pass 44

Date: 2026-11-13. **Python 3.12 ONLY.** Scope issues #5/#8/#12.

## Confirmed statistical and public-API defects

The public `brier_decomposition` accepted arbitrary objects converted with
`np.asarray(...,dtype=float)`. A string "0.9" or boolean True could be
scored as an authentic prior probability/label, bypassing the typed
forecast-event contract even when a CLI had blocked it. `bins` and
calibration configuration accepted coercible/nonfinite user-controlled
parameters. Both chronological and rolling calibrators used label
availability **<=** the next forecast's issuance time; no independently
audited intra-timestamp order exists, so same-timestamp evidence cannot be
unambiguously called "previously available". A trivially small number
of bootstrap draws might also yield a spuriously significant local screen.

## P44 code and adversarial tests

- Public Brier diagnostics now demand one-dimensional numeric float/int
  vectors, exact binary numeric labels, finite range [0,1], and bounded
  strictly integer bin counts. Refuse strings, booleans, numeric objects
  with silent coercion, NaN/Inf and invalid probability mass.
- Both chronological and rolling calibration reject invalid/coercible
  numeric sample requirements and negative/nonfinite minimum Brier skill
  requirements. Rolling `n_boot` is bounded integer; fewer than 200
  draws always block `calibration_eligible` while keeping descriptive
  diagnostics and broker permissions false.
- Strictly prior label availability (`label_available_at <
  first_holdout_issued_at`) is now mandatory, rather than allowing
  identical timestamps with unknown within-instant ordering. Missed
  folds remain explicitly marked incomplete rather than optimized away.
- Adversarial controls include string and bool probabilities/outcomes,
  bad integer bins, untyped training and bootstrap configurations,
  a label timestamp exactly equal to the next issuance, small-resample
  positive synthetic skill, and good typed Brier/Murphy control.

## Principal reviewer residual

This tightens local mathematical evidence; it does NOT prove issuer first
availability, independent event families, proper 21-session price/action
truth, calibration of nonstationary markets, nested multiple-model
selection control, human model-risk approval or incremental after-cost
alpha. Even a correctly typed/high-skill synthetic forecast is research
only. Source signed original forecast/outcome provenance, event-family
cluster purging and externally reproducible after-cost walk-forward are
still non-waivable.

**Verdict:** #5/#8/#12 PARTIAL, #9 BLOCKED. Epic #2 OPEN, PR DRAFT.
No risk-increasing paper or live broker writes allowed.
**P44 exact-code verification:** [Actions 43419742392](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43419742392) **SUCCESS** on `bbb8023`: **811 passed, 1 skipped, 9 warnings**, Ruff, scoped mypy and CLI safety audit green. The combined P43–P45 [run 43420415050](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43420415050) also passed: **837 passed, 1 skipped**. A final docs-only squash will be separately verified.
