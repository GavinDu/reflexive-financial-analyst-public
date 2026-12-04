# Epic #2 — principal quant challenger pass 13

**Date:** November 12, 2026

**Decision:** KEEP EPIC #2 OPEN. Draft PR #1 remains research-only and
unmerged. No risk-increasing paper orders or live broker writes are authorized.

This is an assistant-run adversarial code review, **not** an independent human
quant/security auditor, verified exchange-feed supplier or custodian.

## P13-01 — incorrect one-use economic idempotency (#3, #7, #10, #12)

The offline `PaperLedger` previously considered an already-used order/fill ID
an exact retry if price, quantity and commission differed by less than
`1e-10`. That is not an identity rule; multiplication by large notionals can
turn a small unit-price difference into material exposure or cashflow. Such a
mutated request was silently acknowledged as a successful prior operation
without any discrepancy report.

**Repair:** replay is idempotent **only for exactly equal stored economic
numeric values**, order/fill IDs, timestamps and settlement attributes.
The SQLite ledger stores IEEE-754 floats: retry equality compares the same
rounded machine-representable stored values, not fuzzy business equality.
Conflicting retries now raise and preserve existing account state.

**Adversarial acceptance:** a near-identical reused order limit or fill price
is rejected; genuine byte-equivalent normalized numeric replay remains
idempotent; cash, reservations, fills and event clock remain unchanged.

## P13-02 — absent exchange halt evidence was treated as tradable (#10, #12)

A quote bar omitting `halted`, or supplying a string, number or null, entered
the simulator's filling path because only the literal Boolean `True` was
considered a halt. The simulator cannot assume an unknown venue state means
open. It also silently coerced string/Boolean quote/order numbers.

**Repair:** require explicit Boolean `halted` for bar-level simulation.
Unknown/malformed halt evidence blocks the fill with an explicit reason.
Reject string/Boolean fields rather than silently coercing quantities, prices,
market liquidity or lot size. Quote-age configuration is bounded at one day
(software validation ceiling, **not** evidence of adequate operational feed
latency).

## P13-03 — nonfinite quote economics could be reported as a fill (#10, #12)

Large but finite price × quantity can overflow to an infinite gross notional
or commission. The previous simulator could report a paper-simulated fill with
nonfinite modeled cashflow.

**Repair:** require finite impact, execution price, gross and fee before a
simulated fill is reported. Numeric overflow blocks with a stable reason.
Fault-injection covers finite 1e308 quotes and 10 units.

## Validation / remaining risk

The tests added to `tests/test_paper_ledger.py` and
`tests/test_paper_fills.py` assert fault-injection invariants.
CI on the exact squashed commit must be independently checked after upload.
These improvements only strengthen an **offline approximation**, not market
microstructure calibration, venue-observed fills, broker cash/settlement,
corporate actions, external approval custody, or production telemetry.

### Issue disposition

| Issue | Challenger verdict |
|---|---|
| #3 | PARTIAL — protected, revocable human approval remains outside this repository |
| #4 | PARTIAL — original licensed PIT receipts and corporate action vintages missing |
| #5 | PARTIAL — independently issued genuine forecast/outcome evidence and nested calibration missing |
| #6 | PARTIAL — externally observed and governed portfolio/circuit-breaker controls missing |
| #7 | PARTIAL — external immutable custody and fully verified decision-order replay missing |
| #8 | PARTIAL — domain-wide canonical public semantics/runtime parity incomplete |
| #9 | BLOCKED — no independently validated matched net-cost OOS economic edge |
| #10 | PARTIAL/BLOCKED — stricter simulator, no broker-observed partial-fill execution proof |
| #11 | RESEARCH ONLY — no verified incremental causal/latent-factor economic merit |
| #12 | PARTIAL — external key/clock governance, incident drills, signoff and CI coverage gaps |

**Highest-priority next evidence:** licensed as-of data/source custody and
real execution clock (#4/#7), trusted operator boundaries (#3/#6), then
preregistered nested calibration and matched after-cost OOS comparisons
(#5/#9/#10/#11). No assertion of profitability or live-capital permission.
