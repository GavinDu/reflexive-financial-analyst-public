# EPIC #2 — principal quant architect challenger pass 30

Date: 2026-11-12. Supported runtime: **Python 3.12 only**. Scope #7, #10, #12.

## P30-01: lifecycle receipts missing from offline paper accounting

**Challenged failure:** An otherwise validated local order could be marked
CANCELLED without any persisted cancellation timestamp. A finalized SELL
receivable stored only its promised `settles_at`, not when cash was actually
credited. Local fill checks therefore could not reject a history where a fill
was rewritten after an order cancellation, nor prove the observed completion
of settlement occurred on/after its due instant. The watermark could also be
lowered below retained events, allowing chronological assertions to be evaded.

**Engineering correction in this draft:**
- Persist `paper_orders.cancelled_at` with an explicit canonical UTC event
  timestamp; prohibit cancellation timestamps on OPEN/FILLED orders; no fill
  may postdate the cancellation of its order.
- Persist `paper_settlements.settled_at` on actual simulated settlement;
  only SETTLED=1 may carry it and the event must not predate the receivable
  due time. Do **not** infer settlement from due date.
- On every ledger read and state mutation, cross-check the local event-clock
  watermark against retained submissions, fills, cancellations, simulated
  settlement completions and signed-stage timestamps.
- An old terminal record without an original event timestamp is **quarantined**
  rather than silently backdated. Empty and nonterminal old schemas can add
  nullable columns, but existing completed/cancelled histories require
  original-source re-ingestion.
- On every account read, validate ALL materialized long holdings (not just
  symbols used by the order). Initial holdings reject coerced strings/bools
  and nonfinite/negative quantities.
- Adversarial tests cover missing/future/backdated terminal events, temporal
  changes to historical fills, clock rewinding, unrelated invalid inventory,
  deliberate migration refusal and valid restart.

## Principal quant challenger: limits and residual defects

This closes **local self-consistency gaps** but still does not provide genuine
source attestation: a privileged DB writer could rewrite event times and
watermarks together. The no-op settle event has only the current watermark,
not a separate append-only signed receipt. Existing terminal databases missing
the columns are intentionally nonmigratable without source replay. Real-time
broker cancel acknowledgements, partial cancel/replace, exchange calendars,
Decimal lots/currency, true vendor PIT timestamps, signed custody and WORM
audit logs are not implemented. The whole-history verifier is correctness-first
and must be profiled on realistically large books before operating use.

**Review verdict:** #7/#10/#12 PARTIAL, #9 BLOCKED pending original-source,
matched real 21-session net-cost OOS evidence. Keep Epic #2 OPEN, PR #1 DRAFT;
no broker orders, live capital, or risk-increasing paper release.

**P30 engineering verification:** [Actions run 43359477092](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43359477092)
SUCCEEDED on P30 commit `1c89f5d`: **589 passed, 1 skipped, 9 warnings**;
Ruff, scoped mypy and CLI wiring checks passed. A failing intermediate SHA
was corrected for the historical position-validation error contract.
This is engineering integrity evidence, not attested original-source proof.
