# Engine and paper-execution content reconciliation

This record compares the snapshots of the category branch and the source branch directly. Commit ancestry and comparisons against `main` are not used to decide whether a feature is represented.

## Reviewed snapshots

- Destination: `consolidation/engine-paper-execution` at `456da812b9ca55cdc020d324b86d84c831289e42`.
- Source: `reconcile/feature-snapshot-ports-20261209` (open PR #62), at `7d0b473d2a6fbd868d33879bc41881e12603f2f1`.

The four shared implementation paths are present in both snapshots: paper cash settlement, paper order ledger, paper session replay, and VectorBT order records. Their contents are not identical. The category versions retain stricter validation in the paper execution path:

- `SettlementModelView` checks bounded pending rows, unique fill identities, aware clocks, nonnegative cash, totals, available-cash consistency, and settlement-lag bounds.
- Ledger entry points re-run dataclass validation for typed intents, fills, replacements, and cancellations before applying them.
- Session replay validates source-session bounds, order lineage, pending-settlement totals, and settlement state.
- The source snapshot removes these checks and replaces the shared decimal context with ambient `localcontext()` calls.

The category snapshot also contains engine and paper test modules absent from the source snapshot. Do not copy the source snapshot wholesale; it omits other current adapter and execution-schedule files as well.

## Disposition

- Keep the category versions of the overlapping paper/VectorBT files and their tests. No additional code port from PR #62 is identified by this review.
- Keep `reconcile/feature-snapshot-ports-20261209` and PR #62 while its distinct tests and changed neighboring implementations receive focused review. It is active, and its contents have not been proven redundant as a whole.
- Do not merge this category branch into `main` as part of this stage.

## Qualification evidence

PR #68's category-head run `48310834135` passed the full pytest suite, exact-head qualification, Ruff, compilation, offline E2E, native VectorBT, native NautilusTrader, cross-engine comparison, package install, dependency audit, and quant accounting.

PR #62's source-head run `48226938076` passed Ruff, compilation, offline E2E, package install, and Python dependency validation. Its full pytest and exact-head qualification jobs failed; the dependency security audit also failed. Passing checks on the category branch do not qualify the source snapshot, and the source results do not invalidate the category branch.
