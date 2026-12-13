# Epic 2 review-pass history (from the quant-integrity refactor branch)

These documents were written on the `refactor/quant-integrity-and-rfa-research`
branch while its Epic 2 challenger review passes ran. They are kept here as a
historical record of that review, ported under epic #72.

They describe the refactor branch at the time each pass was written, not the
current code on `main`. Where they differ, `main` is authoritative. In particular:

- The RFA gate on `main` is advisory only and never authorizes trading. The
  refactor's authorizing gate was not ported.
- The signed paper release (Ed25519 paper authority, paper release and approved
  paper stage) was not ported. `main` keeps its own paper event ledger; the
  offline paper ledger and paper fill replay were ported in #97.
- The ported integrity rules (hard bounds inside the CVaR allocator,
  verify-only constraints, research-alpha refusal, declared scenario coverage,
  initial-peak drawdown) are in #96, and the offline research tools in #98.

Pass numbers follow the original files; passes 57 and 58 were never written on
that branch.
