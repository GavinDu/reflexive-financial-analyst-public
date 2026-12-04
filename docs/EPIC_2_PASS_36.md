# EPIC #2 — principal quant architecture challenger P36

Date 2026-11-13. Runtime **Python 3.12 only**.
Scope #9 matched after-cost baseline proof, #8 research API parity and #12 validation.

## Confirmed: baseline-by-baseline pointwise inference is not joint proof

The matched OOS economic screen reported separately bootstrapped Brier-like
return-delta significance against buy-hold, equal weight, inverse volatility
and volatility target. It offered no statistically coherent *joint* verdict
against the strongest practical benchmark, so a consumer could cherry-pick a
favorable pair and misdescribe it as superior economic value. Each 21-session
benchmark matched the candidate clock, but an incomplete trailing window was
quietly excluded from scoring; this could hide its worst drawdown.

## Implemented statistical safety contract

- `simultaneous_benchmark_bootstrap` takes **complete finite, equally
  indexed** paired fold return improvements, shares exactly the same moving
  block resampling indices across *all* benchmark series, and builds
  conservative one-sided 95% simultaneous lower confidence bounds using
  the bootstrap maximum centered error statistic across benchmarks.
- A numerical `BETTER_THAN_ALL_NUMERICALLY` is possible **only** when all
  the simultaneous lower bounds are positive, with at least 8 nonoverlapping
  folds and at least 200 preregistered replication draws. Invalid/mismatched
  samples and resampling policy fail closed, without silently dropping folds.
- `compare_net_cost_baselines` preserves individual descriptive diagnostics
  while returning `candidate_vs_best_practical` with a joint verdict, an
  explicit paired fold count, and `n_unscored_oos_sessions`. An incomplete
  final 21-session candidate holdout forces joint `INCONCLUSIVE`, even if
  all earlier windows looked exceptional. It cannot be disguised as a
  complete test.
- Adversarial tests cover mutually dependent duplicate benchmark series,
  one winning competitor among many losing ones, string/bool/NaN/unequal
  fold values, low-N, bad bootstrap parameters, deterministic strong
  synthetic differences, matching OOS index and a partial trailing month.
- The first CI challenger run found seven mismatch failures in the new
  invalid-argument exception wording. The stable `joint bootstrap` contract
  was restored. An empty direct screening series now reports undefined
  mean as JSON `null`, and an OOS series shorter than 21 sessions raises
  typed incomplete-baseline evidence. Underpowered existing descriptive
  per-baseline CI bounds are reported `(null, null)` instead of nonstandard
  JSON NaN values; never cast absence of a CI as significance.

## Principal quant challenger: what this cannot establish

The max-error block bootstrap controls only **multiple comparisons within
the prespecified practical benchmark family**, conditional on the one
candidate that was supplied. It does not correct model/feature search,
hyperparameter optimization, event-family dependence, overlapping candidate
labels across folds, endogenously picked start/end dates or optional
stopping. It also cannot authenticate third-party price vintages, costs,
corporate-action handling, BTC vs ETF clocks, actual tax/impact/settlement,
or original ex ante issuance. Bootstrap quantiles need large-N coverage
and sensitivity assessment; fixed 4-fold blocks can be inappropriate under
longer 21-session dependence or cross-asset clusters.

**#9 remains BLOCKED** until external source-attested PIT matched net-cost
OOS data, repeated nested blocked folds, realistic independent fills/costs,
pre-registered trial count, placebo/ablation/null controls, and a qualified
human statistical reviewer reproduce economic lift against the strongest
baseline. Engineering-internal numerical flags are *not* alpha permissions:
`economically_validated=false`, `positive_economic_edge_proven=false`,
`promotion_authorized=false`, `broker_execution_allowed=false`.
#8/#12 remain partial; Epic #2 OPEN, PR #1 draft.

**Verified P36 exact-code CI:** [Actions 43370120564](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43370120564) SUCCEEDED on `534d0ba`: **690 passed, 1 skipped, 9 warnings**, Ruff, scoped mypy and CLI safety checks passed. An intermediate P36 SHA failed seven invalid-input assertion-string tests, fixed before acceptance. P37 final combined head with a stricter nonnegative one-sided bootstrap critical value is independently re-verified before final acceptance.
