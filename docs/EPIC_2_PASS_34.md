# EPIC #2 — principal quant architecture challenger pass 34

Date: November 12, 2026. **Python 3.12 only**. Scope #6, #8, #10 and #12.

## Confirmed issue: independent gate trusted only cash, not the whole book

`rfa.execution_gate.apply` accepted paper BUY/SELL candidates using
`total_market_value` and the CASH sleeve without reconciling that stated NAV
to *all* reported positions. An unrelated asset could have forged positive,
negative, missing or nonfinite valuation/quantity while a new candidate still
passed the independent numeric execution screen. The final signed paper
release has additional checks, but its intermediate gate should never assert
`paper_plan_valid=true` for an internally unreconciled book.

Separately, both `rfa.orders.apply` and `rfa.execution_gate.apply` used
`doc.get("open_orders") or []`. Explicit malformed falsy values such as
`0`, `False`, `None` or `{}` could silently become an empty order list,
inventing unreserved cash/inventory. Missing optional inventory remains [] for
legacy research fixtures; **explicitly present invalid inventory fails closed**.

## P34 engineering correction

- The independent gate validates nonnegative finite market values and
  long-only numeric quantities for *every* non-CASH holding, even if the
  ticket targets a different asset. It recomputes total NAV from every
  holding and rejects disparities exceeding a few accumulated binary64 ULPs.
  This tight tolerance is a **research evidence contract**, not a broker NAV
  accuracy promise; independently sourced booked cashflow and Decimal lot
  accounting are still required.
- Both order adapter and gate preserve the distinction between omitted
  `open_orders` and explicitly malformed inventories, and refuse the latter.
  The planner's count reflects the validated list, not a coercive default.
- Adversarial regression challenges unrelated invalid/negative/NaN/infinite
  positions, altered NAV/cash/phantom holdings, falsy malformed pending-order
  inventories, deterministic non-mutating calls, and a balanced legitimate
  book. The results remain `broker_execution_allowed=false`.

## Skeptical principal quant architect: remaining release blockers

The supplied `book` is caller-controlled. Reconciliation within one document
cannot confirm a broker position or source quote and has no protection from
colluding simultaneous edits. There is no issuer-attested price × quantity
mark-to-market by timestamp, no independently signed custody NAV, no verified
unsettled-cash/funding, no standard asset currency/FX and lot convention, and
no protected final atomic risk guard. Follow-up: signed broker read-only
position/order/settlement snapshots with as-of/seqno and currency + venue;
cross-source valuation from source-stamped PIT executable bid/ask; exact
currency-unit Decimal reconciliation with explicit rounding/trade eligibility,
fee/FX/tax and outstanding multi-venue reservations. Block all mismatches
and independently log incident artifacts; require human model-risk/security
review and original-source matched economic OOS proof.

**Verdict:** #6/#8/#10/#12 PARTIAL. #9 BLOCKED. Epic #2 remains OPEN and
PR #1 DRAFT. No broker writes or approved risk-increasing paper trades.

**P34 exact-head engineering CI:** [GitHub Actions run 43367998060](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43367998060) SUCCESS on P34 SHA `6aca2ca`:
**648 passed, 1 skipped, 9 warnings**, Ruff, scoped mypy and 34 CLI
entry-point audit passed. The synthetic numerical screen remains locally
reconciled, not custodian-attested or approved for live/risk-increasing paper.
