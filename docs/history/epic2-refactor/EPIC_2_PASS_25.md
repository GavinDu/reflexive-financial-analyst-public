# EPIC #2 — Principal quant architect challenger pass 25

Date: November 12, 2026. Scope #6/#10/#12 and Python 3.12-only CI.

## P25-01: Paper order gate accepted tiny unfunded or oversold requests

The independent paper-order validation retained `cash + 0.011` and
`quantity + 1e-8` absolute tolerances, even after earlier tightening of
the standalone offline ledgers. An adversarial input could report a valid
`paper_plan_valid=True` for a fractional BUY with zero uncommitted cash
or a fractional SELL beyond the actual available shares. This is not
correct merely because it is smaller than one conventional US share or cent.

The order gate now checks funds and available inventory without those
absolute overdraw tolerances. Numeric BUY/SELL notional that underflows to
zero is invalid, as is any pending BUY with nonzero size and zero notional.
An already-oversubscribed pending BUY or pending SELL inventory blocks a
candidate on an unrelated symbol. Reconciliation rejects a cash balance
even slightly greater than total book value. All reason codes are
fail-closed and `broker_execution_allowed` remains `False`.

New adversarial fixtures cover tiny BUY/SELL excess, zero-notional
underflow, unrelated pending-book overdrafts, nonfinite tickets and
deterministic source immutability; previously signed risk-reduction paper
permit, risk gate and atomic stage compatibility must all pass again.

## Python support policy

Only Python 3.12.x (`>=3.12,<3.13`) is supported. One exact-head CI job
tests the project's complete engineering suite; no 3.11/3.13 matrix is
expected or supported. See pass 24 for the runtime change.

## Skeptical verdict / missing design

#6/#10/#12 remain PARTIAL. Exact float comparisons are a conservative
research-only fail-closed screen, not a complete venue-aware Decimal cash
book, evidence of broker-origin quantities, or a signed independent risk
authorization. True reserve accounting must use currency minor units,
official lot/tick increments and pessimistic fee/impact/FX reserves,
protected source receipts and an atomic reconciliation with the existing
Ed25519 signed permit without replacing its state machine. Operator kill
switch, original PIT custody, all-path negative tests, incident recovery
and independent quant/risk/security approval still gate production.

The 3.12 CI suite can prove deterministic engineering invariants only;
it cannot prove economic edge, live-fill realism or licensed source truth.

**Epic #2 OPEN, PR #1 DRAFT. No risk-increasing paper or live broker writes.**
