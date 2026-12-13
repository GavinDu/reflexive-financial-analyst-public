# EPIC #2 — principal quant architect challenger pass 28

Date: 2026-11-12. Python **3.12 only**. Issue scope: #6/#10/#12.

## Defect: transactional paper ledger still allowed tiny deficits

Earlier fixes tightened standalone paper replay helpers and the order
screen, but the actual SQLite `PaperLedger` retained multiple
`1e-8`/`1e-10`/`1e-9` additive tolerances and one-cent signed-book
reconciliation slack. That could admit positive unfunded BUY obligations,
oversold SELLs, tiny overfills, negative balances and premature
`FILLED` status; a cash reservation drift below `1e-6` was accepted.

## Changes and skeptical numerical review

- Enforce exact nonnegative settled cash, reserved cash and position
  constraints; never add an absolute deficit margin to an account.
- On BUY and SELL stage, validate global pending BUY cash and SELL
  inventory using finite per-order arithmetic and `math.fsum`.
- On every cash reconciliation, ensure all unrelated OPEN SELLs also
  fit their actual long holdings (and detect overflow).
- Fill quantity cannot exceed remaining by any positive amount;
  mark FILLED only when the last requested quantity is entirely filled.
- Compare materialized reservation to recomputed expected reserve with
  no absolute tolerance (small nonzero float error is only permitted
  *relative to nonzero magnitude*).
- Validate post-write invariants inside the same SQLite transaction
  on order staging, fill, cancellation and settlement.
- Tighten signed sell-only book/position/account reconciliation to
  refuse differences below the old cent/subshare tolerance, without
  bypassing original Ed25519 signed permit.

## Adversarial verification and remaining design

New P28 fixtures attempt tiny unfunded buys, oversells, overfills,
premature FILLED, slight negative cash, silent reservation tampering,
unrelated overcommitted orders and ordinary sell+settle reconciliation.
Existing signed sell-only and transaction tests must pass unchanged.
The implementation is a *conservative float-based offline simulator*;
it is not a venue-aware Decimal/lot/currency accounting engine.
Protected vendor/broker clocks, cost/fee/FX reserves, independent signer,
settlement attestations, event replay, incident restore and real
model-net-OOS evidence remain outside this scope. Strict checks may deny
genuine sub-lot execution until official venue quantization rules exist.

**Picky reviewer verdict: #6/#10/#12 PARTIAL. #9 remains BLOCKED.
EPIC #2 OPEN / PR #1 DRAFT, no broker writes or risk-on paper orders.**

## CI-discovered numerical reconciliation correction

The initial P28 exact-head Python 3.12 run had **1 failed, 557 passed,
1 skipped**: cancelling a legitimate partially filled BUY (5 shares
at $100, 2 filled at $99) left `500.1 - 200.04 - 300.06` as a tiny
negative IEEE float reservation, triggering the new correct zero-floor
guard. We did **not** reintroduce the additive `1e-8` tolerance.
Instead, after a prechecked stage/fill/cancel action, rebuild
`reserved_cash` from the outstanding validated OPEN BUY commitments
inside the same SQL transaction and verify the result. A portfolio with
no OPEN BUYs now receives **exact zero** because it has no obligation,
not because a negative balance was rounded away. New regression cases
exercise final-fill and partial-fill cancellation. Exact-commit CI
verification on the corrected SHA is required before acceptance.
