# EPIC #2 — principal quant architect challenger pass 33

Date: 2026-11-12. Supported Python runtime: **3.12 only**.
Scope #9 economic evidence and #12 research contract hardening.

## P33 finding: silently discarded practical OOS baselines

`baseline_targets` previously `dropna()`-filtered historical training
rows and `continue`-skipped windows when inverse-volatility estimation
failed or a price-derived return became invalid. If all windows failed,
the comparison could omit inverse-vol and volatility-targeted benchmarks
without declaring the benchmark ladder incomplete. Additionally,
`compare_net_cost_baselines` accepted an impossible return less than
-100% (negative gross wealth) and coercible text/bool return series.

## Engineering correction

- Validate unique chronological price sessions, numeric finite strictly
  positive prices, names and required history before *any* benchmark.
  Explicit CASH must remain a cash-equivalent (no independent price return).
- Refuse missing, infinite, or degenerate rolling vol estimation instead of
  dropping the hard benchmark from a comparison; require the entire intended
  baseline set to be constructible before matched OOS scoring.
- Require actual numeric nonboolean candidate returns, physically valid
  `r >= -1`, finite cumulative wealth and bounded valid bootstrap/cost
  inputs. Reject nonfinite matched monthly compounding.
- Fault-injection tests cover a single corrupted session, flat-vol
  competitor, an incomplete training sample, impossible -120% loss,
  coercible fake outcomes, invalid cash price return and missing costs.
- **Challenger-discovered integration regression:** baseline refusal initially
  propagated as an exception through `rfa-backtest` and broke its otherwise
  valid descriptive JSON output on deterministic price fixtures. The
  numerical comparator now raises a typed `IncompleteBaselineEvidence`;
  the RFA adapter translates ONLY that condition to
  `blocked_incomplete_baselines` with zero comparisons and
  `positive_economic_edge_proven=false`. Other invalid-input exceptions
  remain visible rather than silently being swallowed. Added CLI regression.

## Principal quant challenger and residual acceptance

These guards prevent *selective baseline omission* but do not generate
genuine original PIT market data, independently sourced 21-session
labels, nested leakage-safe matched folds, multiple-trial adjustment,
broker-priced fill/tax/impact records or calibrated alpha. This still
operates on user-provided price/return series; a missing source vintage,
calendar, false venue or survivor-only universe cannot be detected by
this numerical validator. No 'BEST' result constitutes risk approval.
A production candidate requires a signed source-to-calculation manifest,
consistent session clock across ETF/Treasury/BTC, independent source
custody, source-aware event clusters and repeated forward after-cost OOS
comparisons with matched candidate/baselines, honest CIs, multiplicity
correction, ablation/placebo and external human statistical validation.

**#9 remains BLOCKED and #12 PARTIAL; epic OPEN; PR draft, no live or
risk-increasing paper release.**

**Verified P33 CI (code tree):** [Actions run 43366932779](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43366932779) SUCCEEDED on commit `a62f49a` with **626 passed, 1 skipped, 9 warnings**, scoped Ruff, mypy and CLI safety wiring. The intermediate P33 code tree initially failed 4 synthetic `rfa-backtest` integration tests: the new correct statistical refusal interrupted the independent descriptive backtest. A typed `IncompleteBaselineEvidence` and fail-closed blocked-screen adapter fixed the issue. No empirical alpha is established.
