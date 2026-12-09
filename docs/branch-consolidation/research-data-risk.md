# Research, data provenance, and risk consolidation

## Current staged state

- Base: `main` at `6f6bb4898a51a2c885cb361f247a14398b5ad975`.
- Qualification source: `reconcile/qualification-767-core-20261209` at `14d0d2835acd819a2e76abdfe4470a88c2714f7f`.
- The source snapshot contributed 163 new paths absent from main. These were ported as tree entries, not by merging the source branch history.
- Added the missing UTC source-session guard from `fix/epic2-joint-h5-integer-precision-417` into `reflexive/research/hidden/event_car.py`.
- Added the frozen fold/model identity audit helper from `feat/epic2-fold-audit-source-seal-354` into `reflexive/research/hidden/walkforward.py`, retaining the current main implementation and adding only the missing helper plus its imports.
- Included four shared paper/VectorBT contract modules from the engine staging branch so the research qualification snapshot can be exercised as an integrated set:
  - `reflexive/research/paper_cash_settlement.py`
  - `reflexive/research/paper_order_ledger.py`
  - `reflexive/research/paper_session_replay.py`
  - `reflexive/research/vectorbt_order_records.py`

## Qualification status

The source PR #64 had 15 import-time errors when tested against main. The missing event-session and frozen-fold helpers are now staged. The four paper/VectorBT modules are also present on this staging branch. This addresses the identified missing-module/import layer, but no new GitHub Actions qualification has yet been run against this exact staging SHA.

Do not treat this category as qualified or merge it into main until the full offline simulated-data test suite and relevant E2E workflows pass on the final staging SHA. Re-run the complete tests after all cross-category ports are settled; previous source snapshot results are not transferable.

## Safety and merge policy

- No source feature branch was merged wholesale.
- No main ref was changed.
- No source branch was deleted.
- This log records a staged content port only; branch retirement remains blocked until qualification and a supported deletion action are available.

## Latest qualification attempt

- Qualification PR #66: https://github.com/GavinDu/reflexive-financial-analyst-public/pull/66 (open; not approved for merge).
- Initial run identified five Ruff I001 import-order findings: one in `walkforward.py` and four in newly ported paper tests. All five were corrected.
- Latest run for head `8b5a9c4aecb726388087e5373edb1e8a15ed6a15` has passed Ruff, Python compilation, and package build/isolated installation.
- Full pytest, offline E2E, native engine comparisons, accounting, and dependency audit were still running at the time of this update. This category remains unqualified until all required jobs finish successfully.

## Typed frozen walk-forward reconciliation

The first full pytest run on `b3b8967` completed with 690 failures, 3,349 passes, 10 skips, and 75 errors. A large failure cluster (including typed fold replay, fold audit, frozen news ingress, and OOS replay tests) shared one root cause: the staged `walk_forward_event_score` API did not yet accept `factor_basis` and the typed response-family contract. The source of that contract was identified as `feat/epic2-typed-frozen-local-replay-358`.

Ported the branch's complete `reflexive/research/hidden/walkforward.py` implementation and the missing `reflexive/research/local_replay.py` module into this staging branch, preserving the other current main files. This is a targeted API/implementation port; the full source branch was not merged. New exact-head qualification run is queued/running for commit `1a81cf47363284ad51f4b7849358e4f0c31844ce`. No merge approval until this rerun completes and remaining failures are triaged.

## Final Ruff cleanup after initial lint run

- Sorted standard-library imports in `local_replay.py` and normalized import-section spacing in the final-target regression test.
- Corrected the latent-PCA test's intentionally unused loading binding while preserving the finite-loading assertion in the separate test.
- Bound the per-iteration audit record in the nested walk-forward callback to avoid late-binding closure behavior.
- Combined the nested cumulative-gain validation conditional and normalized local import ordering.

A fresh exact-head qualification is required for these changes; previous Ruff results are not transferable.
