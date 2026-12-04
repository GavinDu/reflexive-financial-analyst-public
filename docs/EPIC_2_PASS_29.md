# EPIC #2 — principal quant architect challenger pass 29

Date: 2026-11-12. Python **3.12 only**. Issue scope #7/#10/#12.

## P29-01: paper fill and settlement histories could diverge silently

The transactional PaperLedger now enforces global pending cash/share
reservations, but it still has no local read-time check that each order's
\`filled_quantity\` agrees with all persisted fills, that each recorded fee
matches the signed order's fee model, and that SELL receivables match
their fill proceeds. A corrupted fill row could otherwise be omitted
from replay or changed without invalidating an ordinary snapshot.

## Engineering correction

- Validate every order's identity, quantities, limit, fee policy,
  submitted UTC instant and OPEN/FILLED/CANCELLED state.
- Check each recorded fill is attached to a known order, does not precede
  submission, respects the order's price limit, and has the same finite
  commission as the original paper order economics.
- Recompute all per-order filled quantities with \`math.fsum\` and a tight
  relative-only IEEE float allowance; do not accept missing fills or a
  mismatched total through an absolute epsilon.
- For every SELL fill require one corresponding settlement receivable,
  with exact computed amount, well-formed UTC settlement date and
  binary settled flag. Do not accept orphan settlements or BUY
  settlements. Validate the entire history on ordinary accounting reads.
- Adversarial tests delete a fill, forge price/quantity/fee/time,
  change an order's filled count, lose/tamper a settlement, orphan a
  fill, and preserve valid partial cancellation, settlement and restart.

## Quant challenger verdict and design still missing

This is local corruption detection, **not proof of real broker-origin
transactions**. The cash balance and initial custody source cannot be
reconstructed and authenticated solely from local fill rows. A privileged
actor can rewrite all records and construct consistent totals. An
independently anchored append-only event ledger with source signatures,
venue lot/currency Decimal policy, timestamped cancel/replace events,
settlement reconciliation and broker-confirmation receipts is still
necessary. Whole-ledger scans on every action are correctness-first,
not production-scale audited latency.

**#7/#10/#12 PARTIAL. #9 BLOCKED pending true PIT, matched net-of-cost
OOS performance. EPIC #2 OPEN, PR #1 DRAFT. No broker writes or
risk-increasing paper approval.**
