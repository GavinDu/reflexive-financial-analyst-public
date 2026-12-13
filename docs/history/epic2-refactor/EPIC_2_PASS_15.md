# Epic #2 — principal quantitative architect challenger pass 15

**Date:** November 12, 2026. **Release:** KEEP EPIC #2 OPEN, PR #1 DRAFT.
Reviewer is assistant-conducted skeptical source/fixture review, **not**
independent appointed human quant, market-data, model-risk or security signoff.

## P15-01 — starting capital erased from max-drawdown history (#6/#9)

**Counterexample:** Daily returns = [-50%, 0%, 0%]. Former `risk_report`
calculated cumulative equities [0.5, 0.5, 0.5], took their own
`cummax` as the high watermark, and reported **0%** drawdown. The
canonical backtest's summary similarly neglected initial NAV=1, so
a tradable first-session crash could be misread as compliant with a
30% max-loss gate.

**Implemented:** All normalized unit-NAV drawdowns retain the virtual
initial peak of 1.0 before day 1, so initial losses are observable.
Peak-to-trough session duration correctly measures from the virtual
initial point when necessary. `risk_report` fails closed on missing,
nonfinite or less-than -100% returns, rather than silently dropping
bad observations. Added direct and ledger-engine adversarial tests.

**Limitations:** This is not independent stress scenario credibility,
tail confidence, future portfolio liquidity or verified mark/fill
evidence. Past risk and model-selection outputs need reruns.

## P15-02 — rolling calibration selected valid folds after failures (#5/#9)

**Counterexample:** For 260 separately issued, strongly informative
binary predictions, the first 45 outcomes are only recorded after
the end of the study. Early chronological folds have too few known
labels, while later folds can score extremely well. Former
`rolling_origin_calibration` skipped the unsuccessful folds and
tested only later successes; if 8+ remained, it could return
`rolling_holdout_pass` despite incomplete evaluation coverage.
It also silently dropped final labeled events when fewer than one
complete `test_size` block remained.

**Implemented:** Every preregistered/scheduled fold and its status is
counted. Any skipped fold or trailing scored forecast creates an
explicit reason and **disqualifies calibration eligibility**.
Matched-valid folds retain descriptive diagnostics, but a positive
bootstrap cannot override missing coverage. Duplicate explicit
case/event IDs are rejected even when forecasts have different
issuance timestamps; event-clustered independence must be separately
validated. Tests verify apparent positive skill yet fail release.

**Boundary:** Purging still uses each label's first-known timestamp.
Strict complete-fold policy may cause a practical multi-week-horizon
study to fail at its initial warmup; choose a pre-registered training
buffer/maturity schedule rather than quietly dropping adverse folds.
These records still lack original issuance/source signatures.

## Issue disposition and architectural next steps

| Child | Challenger status | Next required verified capability |
|---|---|---|
| #3 | Partial | protected approval keys, operator separation, revocation |
| #4 | Partial | vendor-authenticated bitemporal prices/news/macro/corporate actions |
| #5 | Partial | independently issued forecast/label receipts, nested purged event-family calibration |
| #6 | Partial | external stressed risk/mark provenance, governance of limits/kill switch |
| #7 | Partial | offsite WORM audit receipts with full decision-order-fill recovery |
| #8 | Partial | full typed API invariants and migrator coverage |
| #9 | Blocked | preregistered real matched after-cost OOS baselines and corrected uncertainty |
| #10 | Partial | broker- and venue-observed fills, cash, settlement, cancellation/impact |
| #11 | Research only | controlled ablations and causal falsification for hidden/reflexive factors |
| #12 | Partial | independently operated security, full monitoring, disaster drills and human signoffs |

Prioritize original source custody and real independent OOS/operational
evidence, not additional complexity in the model family. Synthetic
falsification passes demonstrate local checks only; no live broker
execution or risk-increasing paper trading is authorized.

**Closure verdict:** EPIC OPEN. Do not merge/close on a green fixture suite.

## P15-03 — nonfinite scenario CVaR, bad risk limits, untrustworthy prior book

The skeptical challenger found a fail-open numerical risk path: all scenario
inputs may individually be finite, yet matrix multiplication / quantile
interpolation / expected excess may overflow to NaN. A NaN `cvar` makes
`cvar > es_budget` false, potentially accepting a stale claimed CVaR
without a risk denial. The canonical CVaR now rejects nonfinite intermediate
arithmetic and the public risk gate records an invalid-scenarios reason.

Independent policy `turnover_cap` and `no_trade_band` values previously
could be NaN/Infinity, disabling their checks due to false comparisons.
The gate now rejects nonfinite/out-of-range caps and bands. It also rejects
nonfinite prior book positions, instead of fabricating a synthetic full-cash
book when historical portfolio weights sum to zero; and it rejects
nonfinite reported turnover instead of accepting it as sufficient evidence.
Adversarial suites cover individually finite 1e308 scenario values,
NaN/Infinity policy fields, NaN book holdings, and NaN self-reported turnover.

**Boundary:** These are deterministic arithmetic/typed policy checks; source
scenario credibility, independent policy/key custody and human-approved live
risk gates are still unavailable. They do not authorize trading.
