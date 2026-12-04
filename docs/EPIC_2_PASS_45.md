# EPIC #2 — Principal Quant Architect Challenger Pass 45

Date: 2026-11-13. Runtime: **Python 3.12 only**.
Scope: #8 CLI/domain boundary, #12 typed input, #3 deny-only research authority.

## Confirmed: forecast adapter laundered boolean/numeric-string weights

`rfa.forecast.apply` previously coerced JSON portfolio values through
`float(v)` before handing them to the canonical regime-mixture win/loss
research model. This converted `True` into a valid full portfolio
allocation and numeric text like "0.6" into a measured weight. Duplicate
JSON keys were silently overwritten by the last value, allowing the
effective portfolio to differ from its purported original manifest.
It also accepted loosely typed sampling controls, and copied untrusted
top-level or execution-gate broker permissions into returned documents
while the nested forecast said broker writes were forbidden.

## Implemented research boundary and adversarial tests

- Require rfa/1 document and fail closed if its broker permission fields
  are anything but explicit False or absent; invalid execution_gate
  metadata is rejected instead of propagated.
- Require strictly typed bounded integer horizon, simulation count,
  training history and RNG seed, plus an actual boolean validate flag.
- Reject duplicated JSON weight keys, missing/blank asset symbols,
  boolean and numeric-string weights, nonfinite/negative weights,
  unknown holdings and invalid fully funded [0,1]-sum allocations.
  Aggregate with `math.fsum`, not lossy arbitrary text coercion.
- Validate nonblank regime labels in addition to chronology/missingness.
- Adversarial tests cover forged executable permissions, same-name
  duplicate portfolio keys, boolean and string weights, invalid sample
  budgets, and direct Python versus installed CLI refusal parity.
  Positive control remains research-only and cannot authorize promotion.

## Picky quant architect remaining requirements

The `weights.json` and `regimes.csv` input streams still lack
original issuer provenance, explicit PIT versioned effective dates,
intra-day market-news action availability or custody/adjustment proof.
The regime mixture is not an empirically calibrated independent
21-session predictor, the asset/venue calendars and model-selection
effects are not proven, and no real after-cost NAV has been validated.
Portfolio weights are coherent numerical inputs, not a trusted broker
position or independently governed investment strategy.
Before risk-on paper or live use, require an externally signed
and revisioned original source manifest, exact economic covariate
availability, typed strategy/tick/lot/fee/FX schedule, genuine
nested event-cluster OOS and calibrated model with qualified independent
model-risk/security/operations approval.

**Verdict:** #3/#8/#12 PARTIAL; #9 BLOCKED; Epic #2 OPEN,
draft PR #1 unmerged; zero broker write or approved paper risk-on.
**P45 exact-code verification:** [Actions 43420415050](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43420415050) **SUCCESS** at `b5a0f4d`: **837 passed, 1 skipped, 9 warnings**, Ruff, scoped mypy and 34 CLI / 120-module wiring safety checks passed. Final architecture-documentation squash requires exact-head CI.
