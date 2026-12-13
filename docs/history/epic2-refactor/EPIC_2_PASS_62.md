# EPIC #2 — P62 paper event fee-reservation boundary (Python 3.12 only)

## Principal-quant challenger finding
Issue #10's deterministic paper order state machine previously reserved
only `remaining × limit_price`, even for a buy order whose eventual
commission was a modeled expense. A $100 account could submit an order
for $100 notional without reserving another $1 of declared fees; a
subsequent $1 fee made the full fill impossible, even though the ticket
had passed the initial cash reservation screen.

This is a **pending-order funding** gap, not an observed broker cash
violation: the simulated FILL handler already refused unfunded fills.
It nevertheless falsely marked cash as available when costs were not
budgeted, especially across concurrent open buy orders and in-flight
CANCEL_REQUEST/REPLACE_REQUEST.

## Implemented: explicit opt-in fee-budget mode

- `PaperEvent.max_fee_bps` may be supplied ONLY on `SUBMIT` as a
  modeled 0–1000 bps bound. `require_fee_budget=True` requires one for
  every order. Explicit 0 bps is an assumption, **not** a source-verified
  zero-commission venue.
- Each open buy's reservation becomes
  `remaining_qty × limit_px × (1 + max_fee_bps / 10000)`.
  The sum must never exceed actual modeled cash. Each FILL commission
  must be `<= filled_qty × filled_px × cap / 10000`; excess fees
  fail closed, never silently borrowing, editing a fee, or dropping fill.
- Partial fills reduce remaining quantity; in-flight cancellation and
  replacement requests retain the original fee-inclusive reservation
  until a matching ACK. The existing acknowledgment and overfill/short
  guards remain mandatory.
- Replay returns explicit `reserved_buy_cash`, `uncommitted_cash`,
  `declared_fee_budgets_enforced`, and
  `all_open_orders_have_declared_fee_budgets` without adding any
  promotion, risk-on paper, or broker authority.
- Legacy opt-out scripts remain **non-authorizing** and report fee budgets
  as unenforced, rather than claiming fee-inclusive funding evidence.
  New adversarial core regression tests cover multi-order overcommit,
  fee cap overshoot, partial fills, replace/ACK and cancel races,
  untyped fees and forged event metadata.

## Review limitations / next design
This is a deterministic local simulation; the cap is not a cryptographically
bound venue tariff. Real fees can vary across maker/taker legs, min fees,
currencies, tax, FX, borrow, and exchange rebates; no signed actual
receipt or calibrated liquidity/impact is available. The current event
replay is not wired to a broker and cannot license PAPER risk-on.
Production candidate should require versioned per-instrument fee and
funding policy, timestamped original venue cost receipts, signed approval
and cash reservation atomicity, independent custody/settlement
reconciliation, adverse gap stress and human model-risk signoff.

**Verdict:** P62 partially satisfies #10/#6/#12 modeled cash control,
but does not resolve #2; keep PR draft, no live broker writes and no
risk-increasing paper orders.
