# Epic #2 — principal-quant challenger pass 14

Date: November 12, 2026. Reviewer: assistant-run skeptical quantitative
architecture challenge; **not** independent appointed human model validation.

**Release verdict:** REJECT PRODUCTION, keep Epic #2 open and PR #1 draft.

## P14-01 — EOD trading-clock lookahead (#9 / #10 / #8)

**Reproduced counterexample:** Closing price of a security is 100 at signal
close t, doubles to 200 at t+1 close, then rises to 220 at t+2 close.
The old `backtest(close, weights)` shifted the signal into interval t+1
and used `backtest_from_returns` *start-of-interval* rebalance. The signal
earned the 100% t->t+1 return, despite its only modeled execution price
being the later close. At a 1% entry commission the previous first
trade-interval result was approximately +98%; a next-close fill is
approximately -1% at t+1 and +10% at t+2. The earlier assumption
cannot support a PIT research or OOS alpha claim.

**Repair:** The shared self-financing NAV engine now explicitly supports
`rebalance_at=interval_start` and `rebalance_at=interval_end`. Its
interval-end mode first marks existing positions and accrues the prior
cash/borrowing return, then executes the scheduled rebalance at the row's
close, books the fee against that close's NAV, and holds the resulting
portfolio for the next return interval. Public EOD signals are scheduled
at the first *following* observed close. An anchored walk-forward
train-end signal likewise rebalances at the first test close, so it
cannot harvest its own first test-interval market move.

**Important semantic boundaries:** An `interval_start` caller must
prove independently that its target was actionable before the bar;
that lower-level interface is retained for explicitly timed exposures.
The interval-end model assumes an observed next closing price is
executable and adequate capacity exists. It is a conservative research
approximation, not a verified market-on-close auction fill; original
venue calendars, halts, size/impact/slippage, funding, borrow and
tax/settlement still require independent evidence.

**Regression acceptance:** gap-spike, entry at next close, fee timing,
exit at next close, interval-start vs interval-end parity only where
mathematically justified, first walk-forward OOS interval, and initial
cash yield without a phantom day. Matched economic baseline screening
continues to use the same corrected canonical backtest clock.

## P14-02 — historical comparisons invalidated by definition change

Previous `rfa-backtest` and `run_promotion_protocol` reports computed
using the older entry clock must **not** be used as equivalent economic
trials after the correction. EOD backtest CLI engine labels and timing
disclosures have changed. Recompute all baseline/effectiveness screens
under one agreed execution clock and as-of source receipts; record
model and code digest, calendar and trial count before claiming lift.

## Independent issue dispositions

| Issue | Result | Still missing |
|---|---|---|
| #3 | PARTIAL | Independent protected authorizer, revocation, human custody |
| #4 | PARTIAL | Original time-stamped vendor/market/macro/ETF revisions, calendars |
| #5 | PARTIAL | Genuine prior-issued forecast/label trust and nested OOS calibration |
| #6 | PARTIAL | Independently governed stress/risk kill switch and liquidity evidence |
| #7 | PARTIAL | Externally attested full decision+order replay |
| #8 | PARTIAL | Complete runtime public API parity and typed migration |
| #9 | PARTIAL/BLOCKED | Corrected clock, but no independently reproducible real net-cost alpha |
| #10 | PARTIAL | Corrected timing approximation, but no authenticated execution fills |
| #11 | RESEARCH ONLY | No proven causal/latent-factor incremental lift |
| #12 | PARTIAL | CI, external monitoring, signoffs, incident recovery not complete |

**Next release-critical experiment:** Acquire independently auditable
PIT prices, corporate actions, event-release timestamps and venue
availability. Pre-register frozen timelines and matched candidate/
baseline folds, then compare realized after-cost returns with
uncertainty and multiple-trial correction. Separate human quant/data/
security and broker-risk approvals remain absent.

**No live broker writes or risk-increasing paper order permission.**

## Reviewer addendum — CI coverage and supported Python

The original CI lint step only included the forecast ledger and calibration
adapter, *not* the new backtest or simulated-execution modules. The pipeline
now lints the canonical backtest, risk, bar-fill and paper-ledger modules and
the public backtest adapter, and runs unit/integration tests on both declared
Python 3.11 and 3.12 environments. This does not constitute complete
domain-wide mypy coverage, multi-OS tests or independent market validation.

### Expanded-lint challenger follow-up

The first wider CI run found 13 preexisting lint findings in the newly
designated math/paper boundaries; test suites still passed on Python
3.11 and 3.12. The remediation keeps the gate enabled, removes the unused
backtest local, normalizes imports, uses explicit `TypeError` for malformed
numeric types, and uses the Python 3.11+ standard UTC ISO parsing/alias.
This is **not** a reason to weaken policy or reinterpret passing unit tests
as external market-data accuracy. Regenerate the full matrix on the final
squashed commit before relying on the CI verdict.
