# EPIC #2 — principal quant architect challenger pass 31

Date: November 12, 2026. Supported Python runtime: **3.12 only**.
Scope #6 portfolio/execution risk, #8 CLI/API parity, #10 paper execution.

## Confirmed: research paper-plan buy funding ignored commissions

Before this patch both the order planner and its independent paper gate
reserved gross LIMIT notional but omitted modeled commissions. A candidate
BUY could appear affordable to both, then be rejected by the transactional
`PaperLedger` that correctly reserves `quantity * limit_price *
(1 + commission_bps / 10_000)`. The independent gates disagreed.

## Engineering correction

- Require explicit bounded `policy.execution.commission_bps` (0..1000)
  for research order plans; missing input is NOT an implicit zero-cost fill.
  Propagate the assumed fee into every candidate order.
- Reduce pre-ladder BUY sizing for modeled fee burden, preserve exact
  unrounded all-in buy commitment through order-plan and independent-gate
  computation. Existing pending BUY records also require explicit fee
  assumptions or fail closed.
- Separately report gross notional and cash including fees. The input
  fee is a modeled policy assumption, not exchange, broker or tax evidence.
- Adversarial tests include gross-affordable/all-in-overdrawn BUYs,
  missing/bad fee inputs, outstanding BUY commission consumption, high-fee
  paper ladders and explicit source labels. Preserve broker denial.
- **Intentional compatibility change:** callers must populate
  `policy.execution.commission_bps` for new ladder proposals. Pending
  BUY records lacking `commission_bps` are not silently migrated; they
  must be reconciled to their original economics.

## Quant challenger verdict and outstanding scope

This is local cash arithmetic, not market realism or execution evidence.
The fee policy itself is caller-controlled. Unobserved brokerage schedules,
spread, exchange fees, impact, taxes, financing, FX, fractional lots, venues
and authentic broker debit/credit reconciliation are not proved. An actual
approved paper boundary must recompute fee obligations from independently
held policy and timestamped order records. Complete issue #6/#10 only after
the original PIT data, execution-cost and reconciliation evidence gates
and qualified human independent review.

**#6/#8/#10 PARTIAL, #9 BLOCKED, Epic #2 OPEN, PR #1 DRAFT.**
No live broker write or risk-increasing paper release is permitted.

**CI:** Pending exact-head Python 3.12 Actions run. Do not report
P31 as accepted until the full suite, Ruff, mypy and routing checks pass.
