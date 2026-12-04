# EPIC #2 — principal quant architect challenger pass 32

Date 2026-11-12; Python **3.12 only**. Issue scope #7/#10/#12.

## P32: unearned local paper cash or inventory could pass checks

Until this pass `PaperLedger` confirmed each order against its fills,
receivables and open-order reservation counts, but it did not retain the
original opening cash and holdings. A finite corruption to `paper_account.cash`
or an unrelated position could pass its local checks and fund a new
unapproved sandbox order without reflecting any observed cashflow.

## Implemented software-level correction

- Persist the original `paper_genesis` cash and per-symbol opening holdings
  transactionally at initialization; canonical float-hex payload and SHA-256
  independently cross-check isolated mutations of the genesis rows.
- Reconstruct all inventory balances from the genesis and every retained
  modeled BUY/SELL fill, including symbols not appearing in new tickets.
- Reconstruct settled cash from original cash, debits for all BUY fills and
  amounts of only actually settled SELL receivables; enforce explicit
  ULP-bounded binary64 reconciliation. Unearned or deleted settled cash fails
  closed rather than becoming spendable.
- An existing populated legacy account without an original genesis cannot
  be silently migrated by treating the current balance as the opening book.
- Test finite forged cash, unrelated forged position, missing/tampered genesis,
  populated legacy quarantine and valid mixed BUY/SELL/settle/restart.

## Principal quant challenger: production blockers

A local SHA-256 is not an external authenticated signature or independently
anchored WORM record. A privileged DB writer can reconstruct all rows plus
genesis and recompute the digest. A `float`/ULP accounting allowance is not
an acceptable currency/lot unit policy for financial custody; replace with
Decimal or integer minor-unit ledger and documented FX/fee/tax rounding.
A future venue-backed system must have signed opening cash/positions with
external reference, append-only idempotent cash journals, settlement/FX/tax
lots/corporate actions and an independent reconciliation engine with
rebuildable exact order-fills and protected operational kill switch. Local
cash reconstruction does not establish actual broker fill or payment origin.

**Verdict:** #7/#10/#12 PARTIAL, #9 BLOCKED. Epic #2 OPEN, PR #1 DRAFT.
No live broker writes or risk-increasing paper authorization.

**P32 exact-head CI:** [run 43366092006](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43366092006) **SUCCEEDED** on commit `a90c137`: 610 passed, 1 skipped, 9 warnings; Ruff, scoped mypy and CLI routing passed. An earlier P32 SHA failed 2 legacy error-order assertions and was superseded before acceptance.
