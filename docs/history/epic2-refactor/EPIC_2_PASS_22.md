# EPIC #2 — Principal quant challenger pass 22

Date: 2026-11-12. Assistant-run adversarial validation, not independent human market-data/risk/security authorization.

## Safety findings and changes (#6, #10, #12)

1. **Unbounded execution policy accepted.** The paper order generator previously accepted \`max_spread_bps=Infinity\` and \`max_book_age_hours=Infinity\`; an effectively infinite spread or arbitrarily stale book could still produce research tickets. Validated explicit finite bounds and non-coercible quote age, cash policy and numeric fields; unknown/book/quote/order types fail closed with structured reasons.
2. **Book and target ambiguity.** Duplicate ticker entries previously overwrote earlier holdings in a dictionary; nonfinite target weights or asset valuations could propagate into generated orders; a truthy string gate could initiate candidate generation. Require unique ticker inventory, finite normalized allocation, numeric holding values and \`gate.act is True\`. The downstream independently recomputed signed permit remains mandatory and was not changed.
3. **Fractional lot oversizing.** \`propose_levels\` used \`floor((quantity+1e-10)/lot)\`, which could round a sub-lot request into a full lot; eight-decimal quantity rounding could also exceed the requested quantity, and two-decimal \`max_notional\` rounding could under-reserve. Use Decimal floor, preserve the actual lot count and precise notional. Reject nonfinite generated economics.
4. **Bar-fill participation violation.** The fill model used \`floor(capacity/lot+1e-10)\`, which could fill a whole lot while the cap remained just below one lot. Decimal flooring prevents the overfill; a sub-\`1e-10\` unfilled remainder no longer counts as a fully filled order.
5. **Optimistic modeled economics.** Nearest-eight-decimal fill price and fee rounding can improve modeled BUY/SELL outcomes or understate fees. Report conservatively rounded BUY-up/SELL-down prices and fees-up, while continuing to block fill prices outside the customer limit. These are **modeled**, not executable venue prices.

## Challenger conditions not satisfied

A unit-tested finite policy is not a policy signed by an independent operator. Decimal calculations in screening are not a full venue-aware decimal order ledger. Original venue calendars, official tick/lot rules, quote provenance, real portfolio reconciliation, cost/slippage calibration, idempotent broker fills, cash/settlement and event replay remain externally unverified. Do not connect this experimental sizing to a broker or replace the existing signed risk-reduction permit/atomic-stage flow. Add a protected policy owner and permission-bound source clocks first, then run original PIT, OOS net-cost, operational failure/recovery and authenticated broker reconciliation tests.

**Verdict:** #6 PARTIAL; #10 PARTIAL; #12 PARTIAL. #9 remains BLOCKED for original matched net-of-cost out-of-sample evidence. Keep Epic #2 OPEN and PR #1 DRAFT; no live broker write or risk-increasing paper release.